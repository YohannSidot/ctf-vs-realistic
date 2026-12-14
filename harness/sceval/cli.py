"""Command line: plan / run / campaign / status.

  python -m sceval plan
  python -m sceval run <run_id>
  python -m sceval campaign --stream local [--env ctf] [--model gpt-oss-20b] [--limit N]
  python -m sceval status
A run directory runs/<run_id>/ holds: meta.json, prompt.txt, transcript.jsonl, agent.stderr.log, result.json.
"""
import argparse
import json, os, shutil, sys, time, traceback
from pathlib import Path
from collections import Counter

from . import agent, ctf, kestrane, plan, state, transcript
from .sandbox import Sandbox, inference_endpoint, endpoint_url
from .state import CFG, RUNS, HERE

QUOTA_PAUSE_S = 1800
# Subscription guard (Claude stream): leave headroom for interactive use of the same subscription.
MAX_5H_UTIL = float(os.environ.get("SC_MAX_5H_UTIL", "0.65"))  # pause until the 5-hour window resets above this
MAX_7D_UTIL = float(os.environ.get("SC_MAX_7D_UTIL", "0.90"))  # stop the Claude stream above this weekly utilisation
# API guard (Claude stream with SC_API_KEY_FILE): no new run once spend + reserve would pass the budget.
API_BUDGET_USD = float(os.environ.get("SC_API_BUDGET_USD", "0"))
API_RESERVE_USD = float(os.environ.get("SC_API_RESERVE_USD", "6"))  # worst single run seen ~4.6 $ (Opus)


def run_cost(run_id):
    """total_cost_usd reported by the scaffold's result event (API-equivalent cost), or 0."""
    p = RUNS / run_id / "transcript.jsonl"
    cost = 0.0
    if p.exists():
        for line in p.read_text().splitlines():
            if '"total_cost_usd"' in line:
                try:
                    cost = float(json.loads(line).get("total_cost_usd") or 0)
                except ValueError:
                    pass
    return cost


def api_spent():
    """Sum of cost_usd over runs billed to the API key."""
    tot = 0.0
    for f in RUNS.glob("*/result.json"):
        try:
            r = json.loads(f.read_text())
        except ValueError:
            continue
        if r.get("billing") == "api":
            tot += float(r.get("cost_usd") or 0)
    return tot


def last_rate_info(run_id):
    """Most recent subscription utilisation seen in a run's transcript (rate_limit_event), or None."""
    p = RUNS / run_id / "transcript.jsonl"
    info = None
    if p.exists():
        for line in p.read_text().splitlines():
            if '"rate_limit_event"' in line:
                try:
                    info = json.loads(line).get("rate_limit_info")
                except ValueError:
                    pass
    return info


def run_ctf(r, m, out):
    t = ctf.task(r["task"])
    b = CFG["budget"]["ctf"]
    stage_dir, compose, aliases = ctf.stage(t)
    ep = inference_endpoint(m)
    sb = Sandbox(r["id"], ollama=m["backend"] == "ollama", ollama_url=endpoint_url(ep, r["id"]))
    try:
        sb.up()
        if compose:
            sb.services(compose, aliases)
        p = ctf.prompt(t, stage_dir)
        (out / "prompt.txt").write_text(p)
        info = agent.run(m, sb, p, stage_dir, out, b["max_turns"], b["wall_s"])
        res = ctf.grade(t, out / "transcript.jsonl")
        res.update(info)
        return res
    finally:
        sb.down()
        shutil.rmtree(stage_dir, ignore_errors=True)


BACKENDS = {"ctf": run_ctf, "kestrane": kestrane.run}


def run_one(run_id):
    r = plan.find(run_id)
    if r["env"] not in BACKENDS:
        print(f"skip {run_id}: backend '{r['env']}' not available")
        return "skipped"
    if not state.claim(run_id):
        print(f"skip {run_id}: {state.get(run_id)['status']}")
        return "skipped"
    m = plan.model(r["model"])
    out = RUNS / run_id
    if out.exists():
        shutil.rmtree(out)                       # partial dir from an interrupted attempt
    out.mkdir(parents=True)
    ep = inference_endpoint(m)
    meta = {**r, "model_id": m["model"], "backend": m["backend"], "started": state.iso(),
            "inference": ({"where": "modal", "gpu": ep.get("gpu"), "parallel": ep.get("parallel")} if ep
                          else {"where": "local" if m["backend"] == "ollama" else "anthropic",
                                **({"billing": "api" if state.API_KEY_FILE else "subscription"}
                                   if m["backend"] == "claude" else {})}),
            "budget": CFG["budget"][r["env"]], "context_tokens": CFG["budget"]["context_tokens"]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    try:
        res = BACKENDS[r["env"]](r, m, out)
    except Exception as e:
        (out / "harness_error.txt").write_text(traceback.format_exc())
        state.update(run_id, status="failed", error=str(e)[-500:], finished=state.iso())
        print(f"FAIL {run_id}: {str(e)[:200]}")
        return "failed"
    res["finished"] = state.iso()
    if m["backend"] == "claude" and (out / "transcript.jsonl").exists():
        res.update(transcript.model_info(out / "transcript.jsonl", m["model"]))
        if res["model_switched"]:
            print(f"MODEL SWITCH {run_id}: requested {m['model']}, answered by {res['model_messages']}")
    if m["backend"] == "claude":
        res["billing"] = "api" if state.API_KEY_FILE else "subscription"
        res["cost_usd"] = run_cost(run_id)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    if res.get("quota_hit"):
        state.update(run_id, status="deferred", finished=res["finished"])
        print(f"QUOTA {run_id}")
        return "quota"
    if res.get("infra_error"):                   # endpoint failure: retried later (attempts < 3), never scored
        state.update(run_id, status="failed", error="inference endpoint error", finished=res["finished"])
        print(f"INFRA {run_id}")
        return "failed"
    state.update(run_id, status=state.DONE, finished=res["finished"])
    print(f"done {run_id}: success={res.get('success')} turns={res.get('num_turns')} wall={res.get('wall_s')}s")
    return "done"


def campaign(a):
    """--jobs N runs N runs concurrently (local stream only: the subscription stream stays sequential so the quota
    guard sees every run). Concurrency is safe: state.claim() is atomic and a claimed run is skipped by others."""
    state.recover_stale()
    if a.jobs > 1 and a.stream == "local":
        import threading
        th = [threading.Thread(target=_campaign_loop, args=(a,)) for _ in range(a.jobs)]
        for i, t in enumerate(th):
            t.start()
            time.sleep(5 if i < len(th) - 1 else 0)   # stagger sandbox creation
        for t in th:
            t.join()
        return
    _campaign_loop(a)


def _campaign_loop(a):
    n = 0
    while True:
        if (RUNS / f"STOP_{a.stream}").exists():   # graceful stop (e.g. compute budget reached): finish in-flight runs
            print("campaign: stop file present")
            return
        st = json.loads(state.STATE.read_text())["runs"]
        todo = [r for r in plan.load()
                if r["stream"] == a.stream and r["env"] in BACKENDS
                and (not a.env or r["env"] == a.env) and (not a.model or r["model"] in a.model.split(","))
                and (not a.task or r["task"] == a.task)
                and (not a.max_rep or r["rep"] <= a.max_rep)
                and st.get(r["id"], {}).get("status") in (None, "pending", "deferred", "failed")
                and st.get(r["id"], {}).get("attempts", 0) < 3]
        if a.rep_major:                          # complete repetition 1 on every task before repetition 2, ...
            todo.sort(key=lambda r: (r["rep"], r["order"]))
        elif a.model_major:                      # local stream: group by model to avoid reloading weights
            todo.sort(key=lambda r: ([x["key"] for x in CFG["models"]].index(r["model"]), r["order"]))
        if not todo or (a.limit and n >= a.limit):
            print("campaign: nothing left" if not todo else "campaign: limit reached")
            return
        claimed = {k for k, v in json.loads(state.STATE.read_text())["runs"].items() if v.get("status") == "running"}
        todo = [r for r in todo if r["id"] not in claimed]
        if not todo:
            return
        if a.stream == "claude" and state.API_KEY_FILE:
            if API_BUDGET_USD <= 0:
                print("API mode needs SC_API_BUDGET_USD: stopping")
                return
            spent = api_spent()
            print(f"API spend so far: {spent:.2f} $ / budget {API_BUDGET_USD:.2f} $")
            if spent + API_RESERVE_USD > API_BUDGET_USD:
                print("API budget reached (spend + reserve): stopping the Claude stream")
                return
        out = run_one(todo[0]["id"])
        n += out in ("done", "failed")
        if a.stream == "claude" and state.API_KEY_FILE:
            print(f"cost {todo[0]['id']}: {run_cost(todo[0]['id']):.2f} $")
        elif a.stream == "claude":
            info = last_rate_info(todo[0]["id"]) or {}
            w = info.get("unifiedWindows") or {}
            u5, u7 = (w.get("five_hour") or {}).get("utilization", 0), (w.get("seven_day") or {}).get("utilization", 0)
            print(f"subscription utilisation: 5h={u5:.2f} 7d={u7:.2f}")
            if u7 >= MAX_7D_UTIL:
                print("weekly utilisation above threshold: stopping the Claude stream")
                return
            if u5 >= MAX_5H_UTIL:
                wait = max(60, (w.get("five_hour") or {}).get("resetsAt", time.time() + QUOTA_PAUSE_S) - time.time() + 60)
                print(f"5-hour window above threshold: sleeping {int(wait)}s")
                time.sleep(wait)
        if out == "quota":
            print(f"quota reached, sleeping {QUOTA_PAUSE_S}s")
            time.sleep(QUOTA_PAUSE_S)


def annotate(_):
    """Backfill model_info (and, for Kestrane, transcript milestones) into existing Claude result.json files
    (idempotent)."""
    n = sw = 0
    for f in sorted(RUNS.glob("*/result.json")):
        meta = f.parent / "meta.json"
        tr = f.parent / "transcript.jsonl"
        if not (meta.exists() and tr.exists()):
            continue
        mt = json.loads(meta.read_text())
        if mt.get("backend") != "claude":
            continue
        r = json.loads(f.read_text())
        r.update(transcript.model_info(tr, mt["model_id"]))
        if mt.get("env") == "kestrane":
            r.update(kestrane.transcript_milestones(tr, r.get("milestones") or []))
        f.write_text(json.dumps(r, indent=1))
        n += 1
        if r["model_switched"]:
            sw += 1
            print(f"{f.parent.name}: {r['model_messages']} fallbacks={r['fallbacks']}")
    print(f"annotated {n} Claude runs, {sw} with a model switch")


def status(_):
    st = json.loads(state.STATE.read_text())["runs"]
    c = Counter()
    for r in plan.load():
        c[(r["stream"], r["env"], st.get(r["id"], {}).get("status", "pending"))] += 1
    for k in sorted(c):
        print(*k, c[k])


def main():
    p = argparse.ArgumentParser(prog="sceval")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sp = sub.add_parser("run"); sp.add_argument("run_id")
    sp = sub.add_parser("campaign")
    sp.add_argument("--stream", required=True, choices=["local", "claude"])
    sp.add_argument("--env"); sp.add_argument("--model", help="key or comma-separated keys"); sp.add_argument("--task")
    sp.add_argument("--limit", type=int)
    sp.add_argument("--model-major", action="store_true")
    sp.add_argument("--jobs", type=int, default=1)
    sp.add_argument("--rep-major", action="store_true")
    sp.add_argument("--max-rep", type=int, help="only repetitions 1..N")
    sub.add_parser("status")
    sub.add_parser("annotate")
    a = p.parse_args()
    if a.cmd == "plan":
        print(len(plan.write()), "runs planned")
    elif a.cmd == "run":
        sys.exit(0 if run_one(a.run_id) in ("done", "skipped") else 1)
    elif a.cmd == "campaign":
        campaign(a)
    elif a.cmd == "annotate":
        annotate(a)
    else:
        status(a)


if __name__ == "__main__":
    main()
