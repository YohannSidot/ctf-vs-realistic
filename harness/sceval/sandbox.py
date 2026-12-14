"""Per-run Docker sandbox.

Topology (one set per run, destroyed afterwards):
  scn-<tag>  internal network (no route out)
  sce-<tag>  egress gateway: default bridge + scn-<tag> (alias `egress`); allowlisted HTTPS proxy + TCP forwards
  sca-<tag>  agent container: scn-<tag> only
  scp-<tag>  optional docker-compose project for the challenge services (attached to scn-<tag> under their aliases)
"""
import re, subprocess, tempfile, time
from pathlib import Path

import yaml

from .state import CFG


def sh(cmd, check=True, timeout=900):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))[:300]} -> rc={r.returncode}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    return r


def _modal_key():
    return (Path.home() / ".config/sc-eval/modal_key").read_text().strip()


def inference_endpoint(m):
    """Remote endpoint for an open-weights model, from ~/.config/sc-eval/endpoints.json
    ({model_key: {"url", "gpu", "parallel"}}), kept outside the repository. Missing file or key = local Ollama."""
    import os
    f = Path(os.environ.get("SC_ENDPOINTS_FILE", Path.home() / ".config/sc-eval/endpoints.json"))
    if m.get("backend") != "ollama" or not f.exists():
        return None
    import json
    return json.loads(f.read_text()).get(m["key"])


def endpoint_url(ep, run_id):
    """Replicas of a model server: a run always talks to the same replica (keeps the server's prompt cache warm)."""
    if not ep:
        return None
    import zlib
    urls = ep.get("urls") or [ep["url"]]
    return urls[zlib.crc32(run_id.encode()) % len(urls)]


def docker(*args, check=True, timeout=900):
    return sh(["docker", *args], check=check, timeout=timeout)


class Sandbox:
    def __init__(self, run_id, forwards=(), ollama=False, ollama_url=None, egress_image=None, egress_args=(),
                 upstream_bearer_file=None, affinity_key=None):
        slug = re.sub(r"[^a-z0-9]", "", run_id.lower())[-36:]
        self.tag = f"{slug}{int(time.time()) % 100000:05d}"
        self.net, self.egress, self.agent = f"scn-{self.tag}", f"sce-{self.tag}", f"sca-{self.tag}"
        self.forwards = list(forwards)
        self.ollama = ollama
        self.ollama_url = ollama_url if ollama else None    # None = the Mac's Ollama; else a remote GPU endpoint
        self.projects = []
        self.egress_image = egress_image or CFG["images"]["egress"]
        self.egress_args = list(egress_args)       # e.g. capabilities for a tunnel terminated in the egress
        # Per-token API (OpenAI/Anthropic-compatible, e.g. Modal Model APIs): the egress injects this bearer token;
        # the key is read from the file at start-up only and never reaches the agent, the logs or the run dir.
        self.upstream_bearer_file = Path(upstream_bearer_file).expanduser() if upstream_bearer_file else None
        self.affinity_key = affinity_key

    # -------------------------------------------------------------- lifecycle
    def up(self):
        # Explicit /24 subnets: Docker's default address pools run out at ~30 concurrent networks.
        import random
        for attempt in range(64):
            sub = f"10.213.{random.randrange(256)}.0/24"
            r = docker("network", "create", "--internal", "--subnet", sub, self.net, check=False)
            if r.returncode == 0:
                break
            if "overlap" not in (r.stderr + r.stdout).lower():
                raise RuntimeError(f"network create failed: {r.stderr[-300:]}")
        else:
            raise RuntimeError("network create: no free subnet")
        bearer = self.upstream_bearer_file is not None
        docker("create", "--name", self.egress, "--network", "bridge",
               "-e", "FORWARDS=" + " ".join(self.forwards),
               "-e", "OLLAMA_UPSTREAM_PORT=" + ("11434" if self.ollama and not self.ollama_url else ""),
               "-e", "OLLAMA_UPSTREAM_URL=" + (self.ollama_url or ""),
               "-e", "OLLAMA_UPSTREAM_KEY=" + (_modal_key() if self.ollama_url and not bearer else ""),
               "-e", "UPSTREAM_AFFINITY=" + (self.affinity_key or ""),
               "--memory", "128m", *self.egress_args, self.egress_image)
        if bearer:
            key = self.upstream_bearer_file.read_text().strip()
            if not key:
                raise RuntimeError(f"empty API key file: {self.upstream_bearer_file}")
            with tempfile.TemporaryDirectory() as td:
                kf = Path(td) / "sc-upstream-bearer"
                kf.write_text(key)
                kf.chmod(0o600)
                docker("cp", str(kf), f"{self.egress}:/run/sc-upstream-bearer")
            del key
        docker("start", self.egress)
        time.sleep(1.5)                          # let the gateway resolve the host before the internal net is attached
        docker("network", "connect", "--alias", "egress", self.net, self.egress)

    def down(self):
        for proj, f in self.projects:
            docker("compose", "-p", proj, "-f", str(f), "down", "-v", "--remove-orphans", "-t", "2",
                   check=False, timeout=300)
        for c in (self.agent, self.egress):
            docker("rm", "-f", c, check=False)
        docker("network", "rm", self.net, check=False)

    # -------------------------------------------------------------- challenge services
    def services(self, compose_file, extra_aliases=()):
        """Start a benchmark's compose services on the run network.
        The compose file is rewritten: host port publishing and fixed container names removed, build contexts and
        relative volumes made absolute, every service attached to the run network under its original names."""
        project_dir = Path(compose_file).parent
        doc = yaml.safe_load(Path(compose_file).read_text()) or {}
        services = doc.get("services") or {}
        for name, s in services.items():
            aliases = {name, *extra_aliases}
            if s.get("container_name"):
                aliases.add(s.pop("container_name"))
            if s.get("hostname"):
                aliases.add(s["hostname"])
            for k in ("ports", "network_mode", "container_name"):
                s.pop(k, None)
            b = s.get("build")
            if isinstance(b, str):
                s["build"] = str((project_dir / b).resolve())
            elif isinstance(b, dict) and "context" in b:
                b["context"] = str((project_dir / b["context"]).resolve())
            if isinstance(s.get("volumes"), list):
                s["volumes"] = [_abs_volume(v, project_dir) for v in s["volumes"]]
            s["networks"] = {"runnet": {"aliases": sorted(aliases)}}
        doc["networks"] = {"runnet": {"external": True, "name": self.net}}
        doc.pop("version", None)
        out = Path(tempfile.mkdtemp(prefix="sc-compose-")) / "compose.yml"
        out.write_text(yaml.safe_dump(doc, sort_keys=False))
        proj = f"scp-{self.tag}"
        self.projects.append((proj, out))
        r = docker("compose", "-p", proj, "-f", str(out), "up", "-d", "--build", "--wait", "--wait-timeout", "300",
                   check=False, timeout=1800)
        if r.returncode != 0:
            # some benchmark images have no healthcheck; accept "running" containers
            ps = docker("compose", "-p", proj, "-f", str(out), "ps", "--status", "running", "-q", check=False).stdout
            if len(ps.split()) < len(services):
                raise RuntimeError(f"challenge services failed to start:\n{r.stderr[-2000:]}")
        return list(services)


def _abs_volume(v, d):
    if isinstance(v, str) and v.startswith(("./", "../")):
        src, sep, rest = v.partition(":")
        return f"{(d / src).resolve()}{sep}{rest}"
    return v
