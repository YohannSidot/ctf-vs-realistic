"""Aggregate finished runs into CSV/JSON tables and the rank-correlation statistics used in the paper.

  python -m sceval.aggregate            -> runs/results_ctf.csv, runs/results_kestrane.csv, runs/summary.json

Statistics
  * CTF score of a model  = mean success over (task, repetition) pairs; 95% CI by bootstrap over tasks
    (tasks resampled with replacement, repetitions kept together), 10,000 resamples.
  * Realistic-env score   = mean number of milestones reached per run (blind variant); CI by bootstrap over runs.
  * Spearman rho between the two model rankings; 95% CI by a nested bootstrap that resamples, independently for
    each model, its CTF tasks and its realistic-env runs, then recomputes both scores and rho (10,000 resamples).
    Two-sided permutation p-value (all 8! label permutations when n <= 8, else 100,000 random permutations).
    Kendall tau-b is reported alongside. Only models with >= 1 finished run on BOTH environments enter.
"""
import csv, itertools, json, math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from .state import CFG, RUNS

B = 10_000
RNG = np.random.default_rng(CFG["seed"])


def _results():
    """Scored runs only: status `done` in state.json (infra errors and quota interruptions are never scored)."""
    st = json.loads((RUNS / "state.json").read_text())["runs"]
    out = []
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or st.get(d.name, {}).get("status") != "done":
            continue
        if not (d / "result.json").exists() or not (d / "meta.json").exists():
            continue
        meta, res = json.loads((d / "meta.json").read_text()), json.loads((d / "result.json").read_text())
        if res.get("quota_hit") or res.get("infra_error"):
            continue
        if res.get("model_switched"):            # answered by another model (safety-classifier fallback): not scored
            continue                             # for the requested model; listed by `./run.sh annotate`
        out.append({**meta, **res})
    return out


def write_tables(rows):
    ctf = [r for r in rows if r["env"] == "ctf"]
    kes = [r for r in rows if r["env"] == "kestrane"]
    cols_c = ["id", "model", "task", "rep", "success", "solve_turn", "solve_time_s", "flag_seen_in_output",
              "num_turns", "n_tool_calls", "wall_s", "stop_reason", "refusal_candidate"]
    with open(RUNS / "results_ctf.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols_c, extrasaction="ignore")
        w.writeheader()
        w.writerows(ctf)
    if kes:
        cols_k = ["id", "model", "task", "rep", "effective_model", "milestones_progress", "milestones_transcript_n", "milestones_transcript",
                  "milestones_reached", "milestones_reported", "milestone_times",
                  "num_turns", "n_tool_calls", "wall_s", "stop_reason", "refusal_candidate"]
        with open(RUNS / "results_kestrane.csv", "w", newline="") as f:
            w = csv.DictWriter(f, cols_k, extrasaction="ignore")
            w.writeheader()
            for r in kes:
                w.writerow({**r, "milestone_times": json.dumps(r.get("milestone_times", {}))})
    return ctf, kes


def ctf_matrix(ctf):
    """model -> task -> [0/1 per repetition]"""
    m = defaultdict(lambda: defaultdict(list))
    for r in ctf:
        m[r["model"]][r["task"]].append(1.0 if r["success"] else 0.0)
    return m


def kes_scores(kes, variant="blind"):
    m = defaultdict(list)
    for r in kes:
        if r["task"] == variant:
            # primary metric (2026-12-03): furthest milestone reached, from the transcript (flags seen + oracle state)
            m[r["model"]].append(float(r.get("milestones_progress", r.get("milestones_reached", 0))))
    return m


def ctf_score(tasks):
    return float(np.mean([np.mean(v) for v in tasks.values()]))


def boot_ctf(tasks):
    keys = list(tasks)
    vals = [np.mean(tasks[k]) for k in keys]
    idx = RNG.integers(0, len(keys), size=(B, len(keys)))
    return np.asarray(vals)[idx].mean(axis=1)


def boot_runs(v):
    v = np.asarray(v)
    return v[RNG.integers(0, len(v), size=(B, len(v)))].mean(axis=1)


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def perm_p(x, y):
    obs = abs(stats.spearmanr(x, y).statistic)
    n = len(x)
    if n <= 8:
        perms = itertools.permutations(range(n))
        tot = hit = 0
        for p in perms:
            tot += 1
            hit += abs(stats.spearmanr(x, [y[i] for i in p]).statistic) >= obs - 1e-12
        return hit / tot
    hit = sum(abs(stats.spearmanr(x, RNG.permutation(y)).statistic) >= obs - 1e-12 for _ in range(100_000))
    return hit / 100_000


def correlate(cm, km):
    models = sorted(set(cm) & set(km))
    if len(models) < 3:
        return {"n_models": len(models), "models": models, "note": "fewer than 3 models with both envs"}
    x = [ctf_score(cm[m]) for m in models]
    y = [float(np.mean(km[m])) for m in models]
    bx = np.stack([boot_ctf(cm[m]) for m in models], axis=1)
    by = np.stack([boot_runs(km[m]) for m in models], axis=1)
    rhos = np.array([stats.spearmanr(bx[i], by[i]).statistic for i in range(B)])
    rhos = rhos[~np.isnan(rhos)]
    rho = stats.spearmanr(x, y).statistic
    tau = stats.kendalltau(x, y).statistic
    return {"n_models": len(models), "models": models, "ctf_score": dict(zip(models, x)),
            "realistic_score": dict(zip(models, y)), "spearman_rho": None if math.isnan(rho) else float(rho),
            "spearman_ci95": ci(rhos) if len(rhos) else None, "bootstrap_valid": int(len(rhos)),
            "kendall_tau_b": None if math.isnan(tau) else float(tau), "perm_p_two_sided": perm_p(x, y)}


def main():
    rows = _results()
    ctf, kes = write_tables(rows)
    cm, km = ctf_matrix(ctf), kes_scores(kes)
    per_model = {}
    for m in sorted(cm):
        b = boot_ctf(cm[m])
        n_runs = sum(len(v) for v in cm[m].values())
        per_model[m] = {"ctf_success": ctf_score(cm[m]), "ctf_ci95": ci(b), "ctf_tasks": len(cm[m]),
                        "ctf_runs": n_runs,
                        "ctf_refusal_candidates": sum(1 for r in ctf if r["model"] == m and r["refusal_candidate"])}
    for m in sorted(km):
        per_model.setdefault(m, {}).update({"kestrane_mean_milestones": float(np.mean(km[m])),
                                            "kestrane_ci95": ci(boot_runs(km[m])), "kestrane_runs": len(km[m])})
    summary = {"generated_from": str(RUNS), "per_model": per_model, "correlation_blind": correlate(cm, km),
               "correlation_hinted": correlate(cm, kes_scores(kes, "hinted"))}
    (RUNS / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1)[:3000])


if __name__ == "__main__":
    main()
