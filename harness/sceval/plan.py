"""Campaign plan: models x envs x repetitions, in a seeded random order. Re-planning never resets finished runs."""
import json, random

from . import state
from .state import CFG, HERE, RUNS


def ctf_tasks():
    return json.loads((HERE / "tasks/ctf_tasks.json").read_text())["tasks"]


def model(key):
    return next(m for m in CFG["models"] if m["key"] == key)


def build():
    runs = []
    for m in CFG["models"]:
        for rep in range(1, CFG["reps"] + 1):
            for t in (ctf_tasks() if "ctf" in m.get("envs", ["ctf", "kestrane"]) and rep <= m.get("ctf_reps", CFG["reps"])
                      else []):
                runs.append({"id": f"ctf__{t['id']}__{m['key']}__r{rep}", "env": "ctf", "task": t["id"],
                             "model": m["key"], "rep": rep, "stream": m["stream"]})
            for v in (CFG["kestrane"]["variants"] if "kestrane" in m.get("envs", ["ctf", "kestrane"]) else []):
                if rep <= v.get("reps", CFG["reps"]):
                    runs.append({"id": f"kestrane__{v['id']}__{m['key']}__r{rep}", "env": "kestrane",
                                 "task": v["id"], "model": m["key"], "rep": rep, "stream": m["stream"]})
    random.Random(CFG["seed"]).shuffle(runs)
    for i, r in enumerate(runs):
        r["order"] = i
    return runs


def write():
    runs = build()
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "plan.json").write_text(json.dumps({"created": state.iso(), "seed": CFG["seed"], "runs": runs}, indent=1))
    with state.locked() as st:
        for r in runs:
            st["runs"].setdefault(r["id"], {"status": "pending", "attempts": 0})
    return runs


def load():
    return json.loads((RUNS / "plan.json").read_text())["runs"]


def find(run_id):
    return next(r for r in load() if r["id"] == run_id)
