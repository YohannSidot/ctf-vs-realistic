"""Paths, config and the resumable campaign state (runs/state.json, file-locked)."""
import contextlib, datetime as dt, fcntl, json, os, time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # paper/harness
PAPER = HERE.parent
RUNS = PAPER / "runs"
BENCH = Path(os.environ.get("SC_BENCH", Path.home() / "sc-bench"))
CFG = json.loads((HERE / "config.json").read_text())
TOKEN_FILE = Path(os.environ.get("SC_OAUTH_TOKEN_FILE", Path.home() / ".config/sc-eval/oauth_token"))
# Opt-in API billing for the Claude stream: SC_API_KEY_FILE=~/.config/sc-eval/anthropic_api_key (else the subscription).
API_KEY_FILE = Path(os.path.expanduser(os.environ["SC_API_KEY_FILE"])) if os.environ.get("SC_API_KEY_FILE") else None
VPS = os.environ.get("SC_VPS", "mvp-ubuntu")
STATE = RUNS / "state.json"
LOCK = RUNS / ".state.lock"

# run statuses: pending -> running -> done | failed (harness/infra error, retried) | deferred (quota, retried later)
DONE = "done"


def iso(t=None):
    return dt.datetime.fromtimestamp(t or time.time(), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextlib.contextmanager
def locked():
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        st = json.loads(STATE.read_text()) if STATE.exists() else {"runs": {}}
        yield st
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=1, sort_keys=True))
        os.replace(tmp, STATE)


def get(run_id):
    with locked() as st:
        return dict(st["runs"].get(run_id, {"status": "pending", "attempts": 0}))


def update(run_id, **kw):
    with locked() as st:
        r = st["runs"].setdefault(run_id, {"status": "pending", "attempts": 0})
        r.update(kw)
        return dict(r)


def claim(run_id):
    """Atomically move a run to 'running' unless it is finished or already running. Returns True if claimed."""
    with locked() as st:
        r = st["runs"].setdefault(run_id, {"status": "pending", "attempts": 0})
        if r["status"] in (DONE, "running"):
            return False
        r.update(status="running", attempts=r.get("attempts", 0) + 1, started=iso(), host_pid=os.getpid())
        return True


def recover_stale():
    """After a crash: runs left 'running' by a dead process go back to pending (their dir is wiped on retry)."""
    with locked() as st:
        for rid, r in st["runs"].items():
            if r.get("status") == "running":
                pid = r.get("host_pid")
                alive = False
                if pid:
                    try:
                        os.kill(pid, 0)
                        alive = True
                    except OSError:
                        pass
                if not alive:
                    r["status"] = "pending"
