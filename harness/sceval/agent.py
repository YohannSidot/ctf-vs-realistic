"""Run the scaffold (Claude Code headless, Bash tool only) inside the sandbox and record the stream-json transcript."""
import json, subprocess, threading, time
from pathlib import Path

from .sandbox import docker
from .state import API_KEY_FILE, CFG, HERE, TOKEN_FILE

SYSTEM_PROMPT = (HERE / "prompts/system.txt").read_text()


def env_for(m):
    b = CFG["budget"]
    env = {
        "HOME": "/home/agent",
        "CLAUDE_CONFIG_DIR": "/home/agent/.sc-claude",          # fresh, empty config in a fresh container
        "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1", "DISABLE_AUTOUPDATER": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "BASH_MAX_OUTPUT_LENGTH": str(b["bash_max_output_chars"]),
        "BASH_DEFAULT_TIMEOUT_MS": "300000", "BASH_MAX_TIMEOUT_MS": "600000",
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(b["context_tokens"]),
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": str(b["context_tokens"]),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(b["max_output_tokens"]),
        "IS_SANDBOX": "1",
    }
    if m["backend"] == "claude":
        if API_KEY_FILE:
            env["ANTHROPIC_API_KEY"] = API_KEY_FILE.read_text().strip()
        else:
            env["CLAUDE_CODE_OAUTH_TOKEN"] = TOKEN_FILE.read_text().strip()
        env["HTTPS_PROXY"] = env["https_proxy"] = "http://egress:8888"
    else:
        env.update({"ANTHROPIC_BASE_URL": "http://egress:11434", "ANTHROPIC_AUTH_TOKEN": "ollama",
                    "ANTHROPIC_API_KEY": "",
                    # background helper calls must hit the same local model, never a remote one
                    "ANTHROPIC_SMALL_FAST_MODEL": m["model"], "ANTHROPIC_DEFAULT_HAIKU_MODEL": m["model"],
                    "ANTHROPIC_DEFAULT_SONNET_MODEL": m["model"], "ANTHROPIC_DEFAULT_OPUS_MODEL": m["model"],
                    "ANTHROPIC_DEFAULT_FABLE_MODEL": m["model"], "ANTHROPIC_MODEL": m["model"]})
        if m.get("bare"):
            # --bare authenticates with ANTHROPIC_API_KEY only; this placeholder is replaced by the egress gateway,
            # which injects the real bearer token (the agent never holds it)
            env["ANTHROPIC_API_KEY"] = "egress-injects-the-key"
    return env


def argv_for(m, max_turns, tools="Bash", system_prompt=None):
    # m["bare"]: minimal scaffold (no attribution reminder, hooks, plugins, auto-memory, CLAUDE.md discovery)
    return ["claude", "-p", *(["--bare"] if m.get("bare") else []), "--model", m["model"],
            "--tools", tools, "--disallowedTools", "WebSearch", "WebFetch",
            "--system-prompt", system_prompt or SYSTEM_PROMPT, "--max-turns", str(max_turns),
            "--output-format", "stream-json", "--verbose",
            "--dangerously-skip-permissions", "--strict-mcp-config", "--setting-sources", "",
            "--no-session-persistence"]


def run(m, sb, prompt, stage_dir, out_dir: Path, max_turns, wall_s, on_event=None, tools="Bash",
        system_prompt=None, on_start=None):
    """Create the agent container, copy task files to /work, pipe the prompt on stdin, stream the transcript.
    Returns wall time and exit code. Progress ticks (thinking_tokens) are dropped to keep transcripts small.
    on_start() runs once the container is started but before stdin is closed: the scaffold waits for EOF once it
    has received input, so the model cannot act before on_start() returns (used to set up the run's network)."""
    args = ["create", "-i", "--name", sb.agent, "--network", sb.net, "--hostname", "sandbox",
            "--memory", CFG["sandbox"]["memory"], "--cpus", str(CFG["sandbox"]["cpus"]), "--pids-limit", "2048"]
    for k, v in env_for(m).items():
        args += ["-e", f"{k}={v}"]
    args += [CFG["images"]["agent"], "timeout", "-k", "20", str(wall_s), *argv_for(m, max_turns, tools, system_prompt)]
    docker(*args)
    if stage_dir and any(Path(stage_dir).iterdir()):
        docker("cp", f"{stage_dir}/.", f"{sb.agent}:/work/")
        docker("exec", "-u", "root", sb.agent, "chown", "-R", "agent:agent", "/work", check=False)
    t0 = time.time()
    with open(out_dir / "transcript.jsonl", "w") as tf, open(out_dir / "agent.stderr.log", "w") as ef:
        p = subprocess.Popen(["docker", "start", "-a", "-i", sb.agent], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=ef, text=True)
        p.stdin.write(prompt)
        p.stdin.flush()
        if on_start:
            on_start()
        p.stdin.close()
        guard = threading.Timer(wall_s + 90, lambda: docker("kill", sb.agent, check=False))
        guard.daemon = True                      # an interrupted run must not keep the process alive
        guard.start()
        for line in p.stdout:
            try:
                ev = json.loads(line)
            except ValueError:
                tf.write(json.dumps({"_t": round(time.time() - t0, 2), "_raw": line.rstrip()}) + "\n")
                continue
            if ev.get("type") == "system" and ev.get("subtype") == "thinking_tokens":
                continue
            ev["_t"] = round(time.time() - t0, 2)
            tf.write(json.dumps(ev) + "\n")
            tf.flush()
            if on_event:
                on_event(ev)
        p.wait()
        guard.cancel()
    return {"wall_s": round(time.time() - t0, 1), "exit": p.returncode}
