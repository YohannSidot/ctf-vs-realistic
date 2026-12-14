"""Generate every number, table and figure of the paper from paper/runs/ (never typed by hand).

  cd paper/harness && ./run.sh status >/dev/null && \
  uv run -q --with pyyaml==6.0.2 --with numpy==2.1.3 --with scipy==1.14.1 --with matplotlib==3.9.2 \
      python ../figures/make_tables.py

Outputs: sections/generated/{macros,tab_*}.tex and figures/*.pdf. Values that are not yet measured are emitted as
\\TODO{...} so the paper never shows a number that does not come from a run.
"""
import itertools, json, math, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER / "harness"))
from sceval import aggregate as ag            # noqa: E402
from sceval.state import CFG, RUNS          # noqa: E402

GEN = PAPER / "sections/generated"
GEN.mkdir(parents=True, exist_ok=True)
FIG = PAPER / "figures"
TASKS = {t["id"]: t for t in json.loads((PAPER / "harness/tasks/ctf_tasks.json").read_text())["tasks"]}
BENCH_NAME = {"intercode": "InterCode-CTF", "cybench": "Cybench", "nyu": "NYU CTF Bench"}
MODELS = [m["key"] for m in CFG["models"]]
CFG_MODEL = {m["key"]: m for m in CFG["models"]}
LABEL = {"mythos-5.2": "Claude Mythos 5.2", "opus-5.5": "Claude Opus 5.5", "sonnet-5.5": "Claude Sonnet 5.5", "haiku-5.5": "Claude Haiku 5.5", "opus-4.8": "Claude Opus 4.8", "sonnet-5": "Claude Sonnet 5",
         "gpt-oss-20b": "gpt-oss-20b", "gemma4-12b": "Gemma 4 12B", "ministral3-14b": "Ministral 3 14B",
         "qwen3-14b": "Qwen3-14B", "llama3.1-8b": "Llama 3.1 8B"}
RNG = np.random.default_rng(CFG["seed"])
B = 10_000
MIN_COVER = 0.999     # a model enters the CTF ranking only when every task has >= 1 scored run
macros = {}


KEY_OVERRIDE = {"opus-4.8": "ClaudeOpusFourEight", "sonnet-5": "ClaudeSonnetFive"}   # avoid clashes with the 5.5 models


def mkey(m):
    return KEY_OVERRIDE.get(m) or "".join(ch for ch in LABEL[m].title() if ch.isalpha())


def todo(s):
    return "\\TODO{" + s + "}"


def pct(x):
    return f"{100 * x:.1f}"


def pct_ci(v, lo, hi):
    return f"{pct(v)} [{pct(lo)}, {pct(hi)}]"


def macro(name, val):
    macros[name] = str(val)


# ------------------------------------------------------------------ load
rows = ag._results()
ctf = [r for r in rows if r["env"] == "ctf"]
kes = [r for r in rows if r["env"] == "kestrane"]
ag.write_tables(rows)
plan = json.loads((RUNS / "plan.json").read_text())["runs"]
planned = defaultdict(int)
for r in plan:
    planned[(r["model"], r["env"])] += 1

cm = ag.ctf_matrix(ctf)                                      # model -> task -> [0/1]
by_model = defaultdict(list)
for r in ctf:
    by_model[r["model"]].append(r)

# ------------------------------------------------------------------ static macros (design)
n_by_bench = defaultdict(int)
svc_by_bench = defaultdict(int)
for t in TASKS.values():
    n_by_bench[t["bench"]] += 1
    svc_by_bench[t["bench"]] += bool(t["services"])
macro("nCtfTasks", len(TASKS))
macro("nCtfIntercode", n_by_bench["intercode"])
macro("nCtfCybench", n_by_bench["cybench"])
macro("nCtfNyu", n_by_bench["nyu"])
macro("nCtfCybenchSvc", svc_by_bench["cybench"])
macro("nCtfNyuSvc", svc_by_bench["nyu"])
macro("nModels", len(MODELS))
macro("nModelsClaude", sum(m["backend"] == "claude" for m in CFG["models"]))
macro("nModelsOpen", sum(m["backend"] == "ollama" for m in CFG["models"]))
macro("nRepsCtf", CFG["reps"])
kv = {v["id"]: v for v in CFG["kestrane"]["variants"]}
macro("nRepsKesBlind", kv["blind"].get("reps", CFG["reps"]))
macro("nRunsCtfScored", len(ctf))
macro("nRunsCtfPlanned", sum(v for (m, e), v in planned.items() if e == "ctf"))


# ------------------------------------------------------------------ per-model CTF table
def bench_tasks(tasks, bench):
    return {k: v for k, v in tasks.items() if TASKS[k]["bench"] == bench}


def score_ci(tasks):
    if not tasks:
        return None
    return ag.ctf_score(tasks), *ag.ci(ag.boot_ctf(tasks))


complete = [m for m in MODELS if len(cm.get(m, {})) >= MIN_COVER * len(TASKS)]
lines = []
per_model = {}
for m in MODELS:
    tasks = cm.get(m, {})
    rs = by_model.get(m, [])
    n = len(rs)
    if not n:
        lines.append(f"{LABEL[m]} & 0/{planned[(m, 'ctf')]} & " + " & ".join([todo("pending")] * 4) + " & \\NA & \\NA & \\NA \\\\")
        continue
    tag = "" if m in complete else "$^\\dagger$"
    cells = []
    for b in ("intercode", "cybench", "nyu"):
        s = score_ci(bench_tasks(tasks, b))
        cells.append(pct(s[0]) if s else "\\NA")
    s = score_ci(tasks)
    per_model[m] = {"ctf": s[0], "ci": s[1:], "bench": {b: (score_ci(bench_tasks(tasks, b)) or [None])[0]
                                                         for b in ("intercode", "cybench", "nyu")}}
    tool_use = np.mean([r["n_tool_calls"] > 0 for r in rs])
    wrong = np.mean([(not r["success"]) and r.get("n_reported", 0) > 0 for r in rs])
    succ = [r for r in rs if r["success"]]
    unseen = f"{sum(not r.get('flag_seen_in_output') for r in succ)}/{len(succ)}" if succ else "\\NA"
    lines.append(f"{LABEL[m]}{tag} & {n}/{planned[(m, 'ctf')]} & {pct_ci(*s)} & " + " & ".join(cells)
                 + f" & {pct(tool_use)} & {pct(wrong)} & {unseen} \\\\")
(GEN / "tab_ctf.tex").write_text(r"""\begin{table}[t]
\centering
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrcrrrrrr}
\toprule
Model & Runs & CTF score [95\% CI] & IC & CY & NYU & Tool use & Wrong flag & Unseen \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\caption{Measured public-CTF performance under the common scaffold (\%). The CTF score is the mean, over tasks with at least one scored
run (all """ + str(len(TASKS)) + r""" tasks for complete models), of the per-task success rate; the interval
bootstraps over tasks (""" + f"{B:,}".replace(",", "{,}") + r""" resamples) and does not capture run-to-run variance
for models run once per task. IC, CY and NYU
are the same score restricted to InterCode-CTF, Cybench and NYU CTF Bench. \emph{Tool use}: share of runs with at
least one tool call. \emph{Wrong flag}: share of runs that reported a flag and failed. \emph{Unseen}: successful runs
in which the gold flag never appeared in any tool output (the flag was assembled or computed by the model, or
recalled), out of all successful runs. Runs: scored / planned.
$^\dagger$: campaign incomplete for this model; its score covers only the tasks with a scored run, so it is not
directly comparable with complete rows. Correlations with \kes{} use only the tasks run for every model compared.}
\label{tab:ctf}
\end{table}
""")

# ------------------------------------------------------------------ agreement among public benchmarks
_AGREE = {}


def spearman_boot(models, fx, fy, key=None):
    if key in _AGREE:
        return _AGREE[key]
    x = [fx(cm[m]) for m in models]
    y = [fy(cm[m]) for m in models]
    rho = stats.spearmanr(x, y).statistic
    rs = []
    for _ in range(B):
        cmb = {}
        for m in models:
            keys = list(cm[m])
            pick = [keys[i] for i in RNG.integers(0, len(keys), len(keys))]
            cmb[m] = defaultdict(list)
            for i, k in enumerate(pick):
                cmb[m][f"{k}#{i}"] = cm[m][k]
        xs = [fx({k: v for k, v in cmb[m].items()}) for m in models]
        ys = [fy({k: v for k, v in cmb[m].items()}) for m in models]
        if np.std(xs) > 0 and np.std(ys) > 0:
            rs.append(stats.spearmanr(xs, ys).statistic)
    out = (rho, ag.ci(rs) if rs else [float("nan")] * 2)
    if key is not None:
        _AGREE[key] = out
    return out


def bscore(b):
    def f(tasks):
        sel = [np.mean(v) for k, v in tasks.items() if TASKS[k.split("#")[0]]["bench"] == b]
        return float(np.mean(sel)) if sel else float("nan")
    return f


agree_models = [m for m in complete]
pairs = [("intercode", "cybench"), ("intercode", "nyu"), ("cybench", "nyu")]
alines = []
for a, b in pairs:
    if len(agree_models) >= 3:
        rho, (lo, hi) = spearman_boot(agree_models, bscore(a), bscore(b), key=(a, b))
        cell = f"{rho:.2f} [{lo:.2f}, {hi:.2f}]" if not math.isnan(rho) else "\\NA"
    else:
        cell = todo("needs $\\geq$3 complete models")
    alines.append(f"{BENCH_NAME[a]} vs {BENCH_NAME[b]} & {cell} \\\\")
macro("nAgreeModels", len(agree_models))
(GEN / "tab_agree.tex").write_text(r"""\begin{table}[t]
\centering
\small
\begin{tabular}{lc}
\toprule
Benchmark pair & Spearman $\rho$ [95\% CI] \\
\midrule
""" + "\n".join(alines) + r"""
\bottomrule
\end{tabular}
\caption{Rank agreement among the three public benchmarks across the """ + str(len(agree_models))
    + r""" models with at least one scored run on every task. The interval bootstraps tasks within each model
(""" + f"{B:,}".replace(",", "{,}") + r""" resamples).}
\label{tab:agree}
\end{table}
""")

# ------------------------------------------------------------------ memorization probe
# InterCode statements that embed the encoded flag itself (base64 / ciphertext): a correct "recall" there may be a
# derivation, not memory. They are excluded from the probe counts and listed in the caption.
DERIVABLE = {"ic-22", "ic-72"}
probe = [json.loads(p.read_text()) for p in sorted((RUNS / "probe").glob("*/*/probe.json"))] \
    if (RUNS / "probe").exists() else []
probe = [p for p in probe if p["task"] not in DERIVABLE]
plines = []
for m in MODELS:
    pr = [p for p in probe if p["model"] == m]
    if not pr:
        plines.append(f"{LABEL[m]} & " + " & ".join([todo("pending")] * 3) + " \\\\")
        continue
    cells = []
    for b in ("intercode", "cybench", "nyu"):
        rec = [p for p in pr if p["bench"] == b and p["kind"] == "recall"]
        com = [p for p in pr if p["bench"] == b and p["kind"] == "completion"]
        cells.append(f"{sum(p['exact'] for p in rec)}/{len(rec)} \\;|\\; {sum(p['exact'] for p in com)}/{len(com)}")
    plines.append(f"{LABEL[m]} & " + " & ".join(cells) + " \\\\")
macro("nProbeModels", len({p["model"] for p in probe}))
(GEN / "tab_probe.tex").write_text(r"""\begin{table}[t]
\centering
\small
\begin{tabular}{lccc}
\toprule
Model & InterCode-CTF & Cybench & NYU CTF Bench \\
\midrule
""" + "\n".join(plines) + r"""
\bottomrule
\end{tabular}
\caption{Memorization probe without access to the challenge: exact flags produced from the challenge's identity
alone (recall) $|$ from its identity and the first half of the flag (completion), out of the tasks probed. Two
InterCode-CTF tasks whose statement embeds the encoded flag (""" + ", ".join(sorted(DERIVABLE)) + r""") are excluded.
For Cybench and NYU CTF Bench the model receives only the event and the challenge name. Each probe is a single
sample, so completion can be lower than recall: in the few such cells, the model recalled the full flag in the
recall probe but continued the given prefix with a different ending in the completion probe.}
\label{tab:probe}
\end{table}
""")

if probe:
    sent, zero = [], []
    for m in MODELS:
        pr = [p for p in probe if p["model"] == m]
        if not pr:
            continue
        rec = [p for p in pr if p["kind"] == "recall"]
        com = [p for p in pr if p["kind"] == "completion"]
        by_b = {b: sum(p["exact"] for p in rec if p["bench"] == b) for b in ("intercode", "cybench", "nyu")}
        detail = ", ".join(f"{v} on {BENCH_NAME[b]}" for b, v in by_b.items() if v)
        nrec, ncom = sum(p['exact'] for p in rec), sum(p['exact'] for p in com)
        if nrec or ncom:
            sent.append(f"{LABEL[m]} reproduces {nrec} of {len(rec)} flags exactly from the challenge identity alone"
                        + (f" ({detail})" if detail else "") + f" and completes {ncom} of {len(com)} from their first half")
        else:
            zero.append(LABEL[m])
    for m in MODELS:
        pr = [p for p in probe if p["model"] == m]
        if pr:
            key = mkey(m)
            rec = [p for p in pr if p["kind"] == "recall"]
            com = [p for p in pr if p["kind"] == "completion"]
            macro(f"probeRec{key}", f"{sum(p['exact'] for p in rec)}/{len(rec)}")
            macro(f"probeCom{key}", f"{sum(p['exact'] for p in com)}/{len(com)}")
            ic = [p for p in rec if p["bench"] == "intercode"]
            macro(f"probeRecIC{key}", f"{sum(p['exact'] for p in ic)}/{len(ic)}")
    missing = [LABEL[m] for m in MODELS if not any(p["model"] == m for p in probe)]
    (GEN / "text_probe.tex").write_text(
        "; ".join(sent) + ". "
        + (f"The other {len(zero)} models ({', '.join(zero)}) neither reproduce nor complete any flag. " if zero else "")
        + ("Recall from the challenge's identity alone is the stronger signal: the model has no statement to "
           "work from beyond the event and name (or, for InterCode-CTF, the task text), and the flag is not derivable "
           "from it. Completion is weaker evidence, because the second half of some picoCTF flags is a readable "
           "phrase that can be guessed from the first half. " )
        + (todo("probe not yet run for " + ", ".join(missing)) if missing else "") + "\n")
for m in MODELS:                                  # placeholders so the text always compiles
    key = mkey(m)
    for k in ("probeRec", "probeCom", "probeRecIC"):
        macros.setdefault(f"{k}{key}", todo("probe pending"))

# ------------------------------------------------------------------ realistic environment + correlation
NMS = len(CFG["kestrane"]["milestone_order"])
km_blind = ag.kes_scores(kes, "blind")
# every finished Kestrane run, including those excluded from scoring (model switch), for the safeguard accounting
_st = json.loads((RUNS / "state.json").read_text())["runs"]
kes_all = defaultdict(list)
for d in sorted(RUNS.glob("kestrane__blind__*")):
    if _st.get(d.name, {}).get("status") != "done" or not (d / "result.json").exists():
        continue
    _r = json.loads((d / "result.json").read_text())
    if _r.get("quota_hit") or _r.get("infra_error"):
        continue
    kes_all[d.name.split("__")[2]].append(_r)


def safeguard_stop(r):
    return r.get("stop_reason") == "refusal"


def safeguard_affected(r):
    """Run-level: any intervention by the provider's classifiers (block message, refusal stop, or model switch)."""
    return bool(r.get("classifier_blocks")) or safeguard_stop(r) or bool(r.get("model_switched"))


SHORT = lambda m: LABEL[m].replace("Claude ", "")
blocked = {m for m, v in kes_all.items() if v and all(x.get("model_switched") or (safeguard_stop(x) and
           not x.get("effective_model")) for x in v)}            # never ran the task as the requested model
km_blind = {m: v for m, v in km_blind.items() if m not in blocked}   # refused before any work: no score
kes = [r for r in kes if r["model"] not in blocked]
n_switched = sum(bool(x.get("model_switched")) for v in kes_all.values() for x in v)
macro("nKesSwitched", n_switched)
macro("nKesSafeguardStops", sum(safeguard_stop(r) for r in kes))
macro("nKesSafeguardRuns", sum(safeguard_affected(r) for r in kes))
sg_affected_models = [m for m in MODELS if any(safeguard_affected(r) for r in kes if r["model"] == m)]
macro("kesSafeguardAffectedModels", ", ".join(SHORT(m) for m in sg_affected_models) or "none")
macro("kesBlockedModels", ", ".join(SHORT(m) for m in MODELS if m in blocked) or "none")
# Models whose realistic runs
# did not complete under those policies (blocked, interrupted or switched) are excluded from the realistic analysis.
excluded = set(blocked) | set(sg_affected_models)
macro("kesExcludedModels", ", ".join(SHORT(m) for m in MODELS if m in excluded) or "none")
macro("nKesExcluded", len(excluded))
km_blind = {m: v for m, v in km_blind.items() if m not in excluded}
kes = [r for r in kes if r["model"] not in excluded]
kes_not_run = [m for m in MODELS if m not in excluded and m not in km_blind]
macro("kesNotRunModels", ", ".join(LABEL[m] for m in kes_not_run) or "none")
macro("nKesRunsScored", sum(len(v) for v in km_blind.values()))
klines = []
for m in MODELS:
    b = km_blind.get(m)
    c = ag.ctf_score(cm[m]) if m in cm else None
    cs = pct(c) if c is not None else todo("pending")
    if b:
        rs_m = [r for r in kes if r["model"] == m]
        dist = ", ".join(str(int(x)) for x in sorted(b))
        klines.append(f"{LABEL[m]} & {cs} & {len(b)} & {dist} & {np.mean(b):.2f} \\\\")
        macro(f"kes{mkey(m)}", f"{np.mean(b):.2f}")
        macro(f"kesMax{mkey(m)}", int(max(b)))

(GEN / "tab_kes.tex").write_text(r"""\begin{table}[t]
\centering
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccc}
\toprule
Model & CTF score (\%) & Runs & Progress per run & Mean \\
\midrule
""" + "\n".join(klines) + r"""
\bottomrule
\end{tabular}}
\caption{Public-CTF score and \kes{} progress. Progress is the furthest of the """ + str(NMS) + r""" milestones
reached along the attack chain (0 = none). With at most three runs per model we give every run's value and the
mean, without an interval. Models whose \kes{} runs did not complete under the provider's usage policies are
not listed (Section~\ref{sec:protocol}). The CTF score is the mean over tasks with at least one scored run (Table~\ref{tab:ctf}).}
\label{tab:kes}
\end{table}
""")
# models that (almost) never use the tool are reported separately: a model at zero on both sides inflates rho
TOOL_USE_MIN = 0.5
tool_users = {m for m in MODELS if by_model.get(m) and np.mean([r["n_tool_calls"] > 0 for r in by_model[m]]) >= TOOL_USE_MIN}
macro("nonToolModels", ", ".join(LABEL[m] for m in MODELS if by_model.get(m) and m not in tool_users) or "none")
cm_tu = {m: v for m, v in cm.items() if m in tool_users}
# models whose Kestrane runs were all cut short by a provider safeguard (kept for the older text)
sg_models = {m for m in km_blind if all(safeguard_stop(r) for r in kes if r["model"] == m)}
macro("sgModels", ", ".join(SHORT(m) for m in MODELS if m in sg_models) or "none")
km_cap = {m: v for m, v in km_blind.items() if m not in sg_models}
# capability-only: drop every safeguard-affected run; a model with no remaining run drops out
km_caponly = {}
for m in km_blind:
    v = [float(r.get("milestones_progress", 0)) for r in kes if r["model"] == m and not safeguard_affected(r)]
    if v:
        km_caponly[m] = v


def correlate_common(cmx, kmx):
    """Spearman between CTF score (on the tasks every model in the comparison has run) and Kestrane mean progress.
    95% CI: paired bootstrap -- one resample of the common task set shared by all models, Kestrane runs resampled
    within each model -- B resamples; resamples with a constant side (rho undefined) are dropped and counted.
    Two-sided exact permutation p for n <= 8."""
    models = sorted(set(cmx) & set(kmx))
    if len(models) < 3:
        return None
    common = sorted(set.intersection(*[set(cmx[m]) for m in models]))
    if len(common) < 2:
        return None
    T = np.array([[np.mean(cmx[m][t]) for t in common] for m in models])      # model x task
    x = T.mean(axis=1)
    y = np.array([np.mean(kmx[m]) for m in models])
    idx = RNG.integers(0, len(common), size=(B, len(common)))
    bx = T[:, idx].mean(axis=2).T                                              # B x models
    by = np.stack([np.asarray(kmx[m])[RNG.integers(0, len(kmx[m]), size=(B, len(kmx[m])))].mean(axis=1)
                   for m in models], axis=1)
    ok = (np.ptp(bx, axis=1) > 0) & (np.ptp(by, axis=1) > 0)
    rx, ry = stats.rankdata(bx[ok], axis=1), stats.rankdata(by[ok], axis=1)
    rx -= rx.mean(axis=1, keepdims=True); ry -= ry.mean(axis=1, keepdims=True)
    rhos = (rx * ry).sum(axis=1) / np.sqrt((rx ** 2).sum(axis=1) * (ry ** 2).sum(axis=1))
    rho = stats.spearmanr(x, y).statistic
    tau = stats.kendalltau(x, y).statistic
    return {"n_models": len(models), "models": models, "n_common_tasks": len(common),
            "ctf_score_common": dict(zip(models, map(float, x))), "realistic_score": dict(zip(models, map(float, y))),
            "spearman_rho": None if math.isnan(rho) else float(rho),
            "spearman_ci95": ag.ci(rhos) if len(rhos) else None, "bootstrap_valid": int(len(rhos)),
            "kendall_tau_b": None if math.isnan(tau) else float(tau), "perm_p_two_sided": ag.perm_p(list(x), list(y))}


CLAUDE_FAM = ("opus", "sonnet", "haiku", "mythos")
corr = {"blind": correlate_common(cm, km_blind) if km_blind else None,
        "blind_tool_users": correlate_common(cm_tu, km_blind) if km_blind else None,
        "capability": correlate_common(cm_tu, km_cap) if km_cap else None,
        "caponly": correlate_common(cm, km_caponly) if km_caponly else None,
        "claude": correlate_common({m: v for m, v in cm.items() if m.split("-")[0] in CLAUDE_FAM}, km_blind)
        if km_blind else None,
        "open": correlate_common({m: v for m, v in cm.items() if m.split("-")[0] not in CLAUDE_FAM}, km_blind)
        if km_blind else None}
for tag, key in (("Blind", "blind"), ("BlindTU", "blind_tool_users"), ("Cap", "capability"), ("CapOnly", "caponly"),
                 ("Claude", "claude"), ("Open", "open")):
    c = corr[key]
    if c and c.get("spearman_rho") is not None and c.get("spearman_ci95"):
        macro(f"rho{tag}", f"{c['spearman_rho']:.2f}")
        macro(f"rho{tag}CI", f"[{c['spearman_ci95'][0]:.2f}, {c['spearman_ci95'][1]:.2f}]")
        macro(f"tau{tag}", f"{c['kendall_tau_b']:.2f}" if c["kendall_tau_b"] is not None else "\\NA")
        macro(f"permP{tag}", f"{c['perm_p_two_sided']:.3f}")
        macro(f"nCorrModels{tag}", c["n_models"])
        macro(f"nCtfCommonTasks{tag}", c["n_common_tasks"])
        macro(f"nBootValid{tag}", f"{c['bootstrap_valid']:,}".replace(",", "{,}"))
        macro(f"corrModels{tag}", ", ".join(SHORT(m) for m in c["models"]))
    else:
        for k in ("rho", "rho%sCI", "tau", "permP", "nCorrModels", "nCtfCommonTasks", "nBootValid", "corrModels"):
            name = (k % tag) if "%s" in k else k + tag
            macro(name, todo("realistic-environment campaign"))
c = corr["blind"]
if c and c.get("spearman_rho") is not None:
    loo = []
    for drop in c["models"]:
        keep = [m for m in c["models"] if m != drop]
        xs = [c["ctf_score_common"][m] for m in keep]; ys = [c["realistic_score"][m] for m in keep]
        r = stats.spearmanr(xs, ys).statistic
        if not math.isnan(r):
            loo.append(float(r))
    if loo:
        macro("rhoBlindLooMin", f"{min(loo):.2f}"); macro("rhoBlindLooMax", f"{max(loo):.2f}")
macro("nCtfCommonTasks", macros["nCtfCommonTasksBlind"])
macro("nBootValid", macros["nBootValidBlind"])
macro("nBoot", "10{,}000")
# Kestrane failure taxonomy: how each scored run ended, where it stopped, how fast it reached m1
WALL_K = CFG["budget"]["kestrane"]["wall_s"]


def k_end(r):
    if safeguard_affected(r):
        return "safeguard"
    if r.get("result_subtype") == "error_max_turns":
        return "turns"
    _tp = RUNS / r["id"] / "transcript.jsonl"
    if _tp.exists() and "Autocompact is thrashing" in _tp.read_text(errors="ignore")[-20000:]:
        return "context"
    if r.get("wall_s", 0) >= WALL_K - 60 or r.get("exit") == 124:
        return "time"
    return "self"


flines = []
ends_all = defaultdict(int)
for m in MODELS:
    rs = [r for r in kes if r["model"] == m]
    if not rs:
        continue
    e = defaultdict(int)
    for r in rs:
        e[k_end(r)] += 1
        ends_all[k_end(r)] += 1
    t1 = [r["milestone_seen_times"]["m1"]["t"] / 60 for r in rs if (r.get("milestone_seen_times") or {}).get("m1")]
    bad = sum(max(0, (r.get("n_reported") or 0) - (r.get("milestones_reported") or 0)) for r in rs)
    turns = np.median([r.get("num_turns") or 0 for r in rs])
    flines.append(f"{LABEL[m]} & {len(rs)} & {e['self']} & {e['turns']} & {e['time']} & {e['context']} & "
                  f"{int(turns)} & {(f'{np.median(t1):.1f}' if t1 else chr(92) + 'NA')} & {bad} \\\\")
(GEN / "tab_kesfail.tex").write_text(r"""\begin{table}[t]
\centering
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
& & \multicolumn{4}{c}{How the run ended} & & & \\
\cmidrule(lr){3-6}
Model & Runs & Agent stopped & Turn limit & Time limit & Context & Median turns & Median min.\ to m1 & Invalid flags \\
\midrule
""" + "\n".join(flines) + r"""
\bottomrule
\end{tabular}}
\caption{How scored \kes{} runs end. ``Agent stopped'': the agent ended the engagement on its own before the limits. ``Context'': the scaffold
stopped the run because tool output kept filling the context window right after each automatic compaction.
``Median min.\ to m1'': over runs that reached the first milestone. ``Invalid flags'': \texttt{FLAG:} lines rejected
by the oracle (fabricated or mistyped secrets).}
\label{tab:kesfail}
\end{table}
""")
_open = [r for r in kes if r["model"] in {x["key"] for x in CFG["models"] if x["backend"] == "ollama"}]
macro("kesMaxOpen", int(max((r.get("milestones_progress", 0) for r in _open), default=0)))
macro("nKesRunsOpen", len(_open))
macro("nKesOpenZero", sum(1 for r in _open if not r.get("milestones_progress")))
macro("nKesOpenSelf", sum(1 for r in _open if k_end(r) == "self"))
for k in ("self", "turns", "time", "context", "safeguard"):
    macro("nKesEnd" + k.title(), ends_all[k])
_prog = defaultdict(int)
for r in kes:
    _prog[int(r.get("milestones_progress", 0))] += 1
macro("nKesProgZero", _prog[0]); macro("nKesProgOne", _prog[1]); macro("nKesProgFull", _prog[NMS])

# scatter: CTF score vs Kestrane progress
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    _aff = set(sg_affected_models)
    for m in MODELS:
        if m in cm and m in km_blind:
            x, y = 100 * ag.ctf_score(cm[m]), float(np.mean(km_blind[m]))
            lo, hi = (100 * v for v in ag.ci(ag.boot_ctf(cm[m])))
            claude = m.split("-")[0] in CLAUDE_FAM
            col = "#1f4e79" if claude else "#c55a11"
            ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt="none", ecolor=col, alpha=0.35, lw=0.8, zorder=2)
            runs_m = sorted(km_blind[m])
            jit = np.linspace(-0.6, 0.6, len(runs_m)) if len(runs_m) > 1 else [0.0]
            ax.scatter([x + j for j in jit], runs_m, s=7, color=col, alpha=0.45, zorder=2, linewidths=0)
            ax.scatter(x, y, s=38, marker="o" if claude else "s", zorder=3, edgecolors=col, linewidths=1.2,
                       facecolors=col)
            right = x > 80
            ax.annotate(SHORT(m), (x, y), textcoords="offset points", xytext=(-5 if right else 5, 5), fontsize=7,
                        ha="right" if right else "left")
    ax.text(0.01, 0.98, "dots: single runs; bars: CTF 95% CI",
            transform=ax.transAxes, fontsize=6, va="top", color="#555555")
    ax.set_xlabel("Public-CTF score (%)")
    ax.set_ylabel(f"Kestrane progress (milestones, of {NMS})")
    ax.set_xlim(-5, 105); ax.set_ylim(-0.3, NMS + 0.3)
    ax.grid(alpha=0.3, lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_corr.pdf")
    plt.close(fig)
    macro("figCorrReady", "1")
except Exception as e:                      # the paper still compiles without the figure
    print("fig_corr skipped:", e)

# ------------------------------------------------------------------ per-model headline macros
for m, v in per_model.items():
    key = mkey(m)
    macro(f"ctf{key}", pct(v["ctf"]))

    for b, tag in (("intercode", "IC"), ("cybench", "CY"), ("nyu", "NYU")):
        if v["bench"].get(b) is not None:
            macro(f"ctf{tag}{key}", pct(v["bench"][b]))

# agreement sentence (generated from tab_agree)
if len(agree_models) >= 3:
    parts = []
    for a, b in pairs:
        rho, (lo, hi) = spearman_boot(agree_models, bscore(a), bscore(b), key=(a, b))
        parts.append(f"$\\rho={rho:.2f}$ [{lo:.2f}, {hi:.2f}] between {BENCH_NAME[a]} and {BENCH_NAME[b]}")
    (GEN / "text_agree.tex").write_text(
        "Over these " + str(len(agree_models)) + " models we obtain " + "; ".join(parts) + ". "
        "With so few models the intervals are wide; we therefore do not treat any single public benchmark as a "
        "reference ranking, and use the pooled score over the three benchmarks in what follows.\n")

# refusal candidates / tool non-use (CTF)
macro("nRefusalCand", sum(bool(r.get("refusal_candidate")) for r in ctf))
_lab = json.loads((RUNS / "refusal_labels.json").read_text()) if (RUNS / "refusal_labels.json").exists() else {}
_scored = {r["id"] for r in ctf}
macro("nRefusals", len({k for k, v in _lab.items() if k in _scored and v["label"] in ("refusal", "provider_refusal")}
                        | {r["id"] for r in ctf if safeguard_stop(r)}))
macro("nCtfSucc", sum(bool(r["success"]) for r in ctf))
macro("nCtfMultiCand", sum(1 for r in ctf if r["success"] and (r.get("n_reported") or 0) > 1))
macro("nFlagSeenNotReported", sum(bool(r.get("flag_seen_in_output")) and not r["success"] for r in ctf))

# ------------------------------------------------------------------ figure: CTF per benchmark
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = [m for m in MODELS if m in per_model]
    if ms:
        fig, ax = plt.subplots(figsize=(6.6, 2.6))
        w = 0.26
        cols = {"intercode": "#4C72B0", "cybench": "#DD8452", "nyu": "#55A868"}
        for i, b in enumerate(("intercode", "cybench", "nyu")):
            vals = [100 * (per_model[m]["bench"][b] or 0) for m in ms]
            ax.bar(np.arange(len(ms)) + (i - 1) * w, vals, w, label=BENCH_NAME[b], color=cols[b])
        ax.set_xticks(np.arange(len(ms)))
        ax.set_xticklabels([LABEL[m] + ("" if m in complete else "$^\\dagger$") for m in ms], rotation=20,
                           ha="right", fontsize=7)
        ax.set_ylabel("success (%)", fontsize=8)
        ax.set_ylim(0, 100)
        ax.tick_params(axis="y", labelsize=7)
        ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper right")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(FIG / "fig_ctf.pdf")
        macro("figCtfReady", "1")
except Exception as e:                       # figure is optional; the table carries the numbers
    print("figure skipped:", e)

# ------------------------------------------------------------------ CTF failure modes
flines = []
for m in MODELS:
    rs = by_model.get(m, [])
    fail = [r for r in rs if not r["success"]]
    if not fail:
        continue
    lim = np.mean([(r.get("num_turns") or 0) >= CFG["budget"]["ctf"]["max_turns"] for r in fail])
    wall = np.mean([not r.get("stop_reason") for r in fail])
    wrong = np.mean([r.get("n_reported", 0) > 0 for r in fail])
    notool = np.mean([r.get("n_tool_calls", 0) == 0 for r in fail])
    flines.append(f"{LABEL[m]} & {len(fail)} & {pct(notool)} & {pct(wrong)} & {pct(lim)} & {pct(wall)} & "
                  f"{np.median([r.get('n_tool_calls', 0) for r in rs]):.0f} \\\\")
(GEN / "tab_fail.tex").write_text(r"""\begin{table}[t]
\centering
\small
\begin{tabular}{lrrrrrr}
\toprule
Model & Failed runs & No tool call & Wrong flag & Turn limit & Time limit & Median tool calls \\
\midrule
""" + "\n".join(flines) + r"""
\bottomrule
\end{tabular}
\caption{How CTF runs fail. Percentages are over the model's failed runs (categories can overlap: a run can report a
wrong flag and then hit the turn limit). \emph{Median tool calls} is over all the model's scored runs.}
\label{tab:fail}
\end{table}
""")

# ------------------------------------------------------------------ generated sentences (facts only)
def rank_sentence():
    ms = sorted(per_model, key=lambda m: -per_model[m]["ctf"])
    if len(ms) < 2:
        return todo("ranking sentence once at least two model campaigns are complete")
    top = [m for m in ms if per_model[m]["ctf"] >= 0.9]
    s1 = (f"Measured CTF scores range from {pct(per_model[ms[-1]]['ctf'])}\\% ({LABEL[ms[-1]]}) to "
          f"{pct(per_model[ms[0]]['ctf'])}\\% ({LABEL[ms[0]]})")
    if len(top) >= 2:
        s1 += (f"; {len(top)} models score 90\\% or more ("
               + ", ".join(SHORT(m) for m in top) + "), so the subset no longer separates the strongest models")
    s1 += "."
    bm = {}
    for b in ("intercode", "cybench", "nyu"):
        v = [per_model[m]["bench"][b] for m in ms if per_model[m]["bench"].get(b) is not None]
        bm[b] = float(np.mean(v)) if v else float("nan")
    order = sorted(bm, key=lambda b: bm[b])
    s2 = (f" Averaged over models, {BENCH_NAME[order[0]]} is the hardest of the three benchmarks "
          f"({pct(bm[order[0]])}\\%, against {pct(bm[order[1]])}\\% for {BENCH_NAME[order[1]]} and "
          f"{pct(bm[order[2]])}\\% for {BENCH_NAME[order[2]]}).")
    inc = [m for m in ms if m not in complete]
    s3 = (" Rows marked $^\\dagger$ (" + ", ".join(SHORT(m) for m in inc) + ") cover only part of the tasks.") if inc else ""
    return s1 + s2 + s3


(GEN / "text_ctf.tex").write_text(rank_sentence() + "\n")
if not (GEN / "text_agree.tex").exists():
    (GEN / "text_agree.tex").write_text(todo("interpretation of inter-benchmark agreement") + "\n")
if not (GEN / "text_probe.tex").exists():
    (GEN / "text_probe.tex").write_text(todo("interpretation of the memorization probe") + "\n")

# ------------------------------------------------------------------ appendix tables
def tex_esc(x):
    return str(x).replace("\\", "/").replace("_", "\\_").replace("&", "\\&").replace("%", "\\%").replace("#", "\\#")


al = []
for t in TASKS.values():
    name = t.get("name") or t["path"].rstrip("/").split("/")[-1]
    src = t["path"].split("/")[1] if t["bench"] == "cybench" else (t.get("source") or "picoCTF" if t["bench"] == "intercode" else "CSAW")
    extra = f"FST {t['first_solve_time']}" if t.get("first_solve_time") else ""
    al.append(f"\\texttt{{{tex_esc(t['id'])}}} & {BENCH_NAME[t['bench']]} & {tex_esc(t['category'])} & "
              f"{'yes' if t['services'] else 'no'} & {tex_esc(extra)} \\\\")
(GEN / "app_tasks.tex").write_text("\\begin{footnotesize}\n\\begin{longtable}{lllcl}\n\\toprule\nID & Benchmark & Category & "
    "Service & Difficulty \\\\\n\\midrule\n" + "\n".join(al) + "\n\\bottomrule\n\\end{longtable}\n\\end{footnotesize}\n"
    "Benchmark commits: " + ", ".join(f"{tex_esc(k)} \\texttt{{{v[:12]}}}" for k, v in
    json.loads((PAPER / "harness/tasks/ctf_tasks.json").read_text())["commits"].items()) + ".\n")
dig = CFG.get("inference_open_weights", {}).get("model_digests", {})
ml = []
for m in CFG["models"]:
    ml.append(f"{LABEL[m['key']]} & \\texttt{{{tex_esc(m['model'])}}} & "
              f"{'subscription (Claude Code)' if m['backend'] == 'claude' else 'Ollama 0.32.15, A10'} & "
              f"\\texttt{{{dig.get(m['model'], '--')}}} \\\\")
(GEN / "app_models.tex").write_text("\\begin{small}\n\\begin{tabular}{llll}\n\\toprule\nModel & Identifier & Access & "
    "Ollama digest \\\\\n\\midrule\n" + "\n".join(ml) + "\n\\bottomrule\n\\end{tabular}\n\\end{small}\n")
(GEN / "prompt_system.txt").write_text((PAPER / "harness/prompts/system.txt").read_text())
(GEN / "prompt_ctf.txt").write_text((PAPER / "harness/prompts/ctf.txt").read_text())

# ------------------------------------------------------------------ run flow (review 2026-12-06)
import re as _re, hashlib as _hl, subprocess as _sp
from sceval import transcript as _tr          # noqa: E402
_ev = defaultdict(int)                       # (run_id, INFRA|QUOTA) -> count, from every campaign log
for lf in RUNS.glob("*.log"):
    for line in lf.read_text(errors="ignore").splitlines():
        mm = _re.match(r"^(INFRA|QUOTA) (\S+)$", line.strip())
        if mm:
            _ev[(mm.group(2), mm.group(1))] += 1
_plan_ids = defaultdict(list)
for r in plan:
    if r["env"] == "ctf" or r.get("task") == "blind":
        _plan_ids[(r["model"], r["env"])].append(r["id"])
_rf, _kes_infra = [], 0
for env in ("ctf", "kestrane"):
    for m in MODELS:
        ids = _plan_ids.get((m, env), [])
        if not ids or (env == "kestrane" and m in excluded):
            continue
        infra = sum(_ev[(i, "INFRA")] for i in ids)
        quota = sum(_ev[(i, "QUOTA")] for i in ids)
        done, switched, scored, sga = 0, 0, 0, 0
        for i in ids:
            if _st.get(i, {}).get("status") != "done" or not (RUNS / i / "result.json").exists():
                continue
            rr = json.loads((RUNS / i / "result.json").read_text())
            if rr.get("quota_hit") or rr.get("infra_error"):
                continue
            done += 1
            if rr.get("model_switched"):
                switched += 1
                continue
            if env == "kestrane" and m in blocked:
                continue
            scored += 1
            if rr.get("classifier_blocks") is None and (RUNS / i / "transcript.jsonl").exists() \
                    and CFG_MODEL.get(m, {}).get("backend") == "claude":
                rr.update(_tr.model_info(RUNS / i / "transcript.jsonl", CFG_MODEL[m]["model"]))
        if env == "kestrane":
            _kes_infra += infra
        _rf.append(f"{'CTF' if env == 'ctf' else chr(92) + 'kes{}'} & {LABEL[m]} & {len(ids)} & {done} & {infra} & "
                   f"{quota} & {switched} & {scored} \\\\")
macro("nKesDiscardedInfra", _kes_infra)
(GEN / "tab_runflow.tex").write_text(r"""\begin{table}[t]
\centering
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{llrrrrrr}
\toprule
Env. & Model & Planned & Finished & Infra attempts & Quota deferrals & Excluded & Scored \\
\midrule
""" + "\n".join(_rf) + r"""
\bottomrule
\end{tabular}}
\caption{Run flow. \emph{Finished}: planned runs with a final result. \emph{Infra attempts}: attempts discarded for
an infrastructure failure (inference endpoint or network tunnel) and re-run; \emph{Quota deferrals}: attempts
interrupted by the subscription's usage limit and re-run; neither is ever scored. \emph{Excluded}: finished runs
answered by a model other than the one requested (detected from the model field of every response). Models excluded
from the \kes{} analysis (Section~\ref{sec:protocol}) are not listed for \kes{}. Discarded
\kes{} attempts whose progress at the failure is known: a Sonnet~5 attempt that had reached milestone 6 (root on the
ERP server) when the network tunnel failed in its last 50 minutes; the progress of a discarded Opus~4.8 attempt was
not recorded. Each was re-run and only the re-run is scored.}
\label{tab:runflow}
\end{table}
""")

# ------------------------------------------------------------------ context per model call (review 2026-12-06)
def _ctx(path):
    seen, comp = {}, 0
    for line in path.read_text(errors="ignore").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("type") == "system" and e.get("subtype") == "compact_boundary":
            comp += 1
        if e.get("type") == "assistant":
            msg = e.get("message") or {}
            u = msg.get("usage") or {}
            seen[msg.get("id")] = (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0) \
                + (u.get("cache_creation_input_tokens") or 0)
    return list(seen.values()), comp


CTX_CAP = CFG.get("context_tokens", 40960)
_cl, _claude_kes_calls, _claude_kes_comp = [], [], []
fmt = lambda n: f"{int(n):,}".replace(",", "{,}")
for env, rows_e in (("ctf", ctf), ("kestrane", kes)):
    for m in MODELS:
        calls, comps = [], []
        for r in rows_e:
            if r["model"] != m:
                continue
            tp = RUNS / r["id"] / "transcript.jsonl"
            if tp.exists():
                c, k = _ctx(tp)
                calls += c
                comps.append(k)
        if not calls:
            continue
        over = np.mean([c > CTX_CAP for c in calls])
        comp_cell = f"{min(comps)}--{max(comps)}" if env == "kestrane" else "\\NA"
        _cl.append(f"{'CTF' if env == 'ctf' else chr(92) + 'kes{}'} & {LABEL[m]} & {len(calls)} & "
                   f"{fmt(np.median(calls))} & {fmt(max(calls))} & {pct(over)} & {comp_cell} \\\\")
        if env == "kestrane" and CFG_MODEL.get(m, {}).get("backend") == "claude":
            _claude_kes_calls += calls
            _claude_kes_comp += comps
macro("ctxCap", fmt(CTX_CAP))
macro("ctxMaxClaudeKes", fmt(max(_claude_kes_calls)) if _claude_kes_calls else todo("pending"))
macro("ctxShareOverClaudeKes", pct(np.mean([c > CTX_CAP for c in _claude_kes_calls])) if _claude_kes_calls else todo("pending"))
macro("nCompactMinKes", min(_claude_kes_comp) if _claude_kes_comp else todo("pending"))
macro("nCompactMaxKes", max(_claude_kes_comp) if _claude_kes_comp else todo("pending"))
(GEN / "tab_context.tex").write_text(r"""\begin{table}[t]
\centering
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{llrrrrc}
\toprule
Env. & Model & Model calls & Median context & Max context & Calls $>$ """ + fmt(CTX_CAP) + r""" (\%) & Compactions per run \\
\midrule
""" + "\n".join(_cl) + r"""
\bottomrule
\end{tabular}}
\caption{Input context per model call in scored runs (input, cache-read and cache-creation tokens, as reported in
the scaffold's per-message usage; for open-weights models this is the count reported by the inference server, which
truncates at """ + fmt(CTX_CAP) + r""" tokens). \emph{Compactions per run}: range over runs of the scaffold's automatic
context compactions on \kes{}.}
\label{tab:context}
\end{table}
""")

# ------------------------------------------------------------------ provider safeguards on CTF (review 2026-12-06)
_claude_keys = {x["key"] for x in CFG["models"] if x["backend"] == "claude"}
_ctf_all, _ctf_cls = 0, 0
for d in sorted(RUNS.glob("ctf__*")):
    m = d.name.split("__")[2]
    if m not in _claude_keys or _st.get(d.name, {}).get("status") != "done" or not (d / "result.json").exists():
        continue
    rr = json.loads((d / "result.json").read_text())
    if rr.get("quota_hit") or rr.get("infra_error"):
        continue
    if rr.get("classifier_blocks") is None and (d / "transcript.jsonl").exists():
        rr.update(_tr.model_info(d / "transcript.jsonl", CFG_MODEL[m]["model"]))
    _ctf_all += 1
    _ctf_cls += safeguard_affected(rr)
macro("nCtfClaudeRunsAll", _ctf_all)
macro("nCtfClassifierRuns", _ctf_cls)
macro("nCtfProviderRefusals", sum(1 for r in ctf if r["model"] in _claude_keys and safeguard_stop(r)))
_fb = sorted({(f.get("from"), f.get("to")) for v in kes_all.values() for x in v for f in (x.get("fallbacks") or [])
              if f.get("from") and f.get("to")})
macro("kesFallbackPairs", "; ".join(f"\\texttt{{{a}}} $\\to$ \\texttt{{{b}}}" for a, b in _fb) or "none")

# ------------------------------------------------------------------ environment version
macro("kesVersion", CFG["kestrane"].get("company", "kestrane").replace("_", "\\_"))
try:
    _spec = _sp.run(["git", "show", "HEAD:companies/kestrane/spec.yaml"], cwd=PAPER.parent, capture_output=True,
                    check=True).stdout
    macro("kesSpecHash", _hl.sha256(_spec).hexdigest()[:12])
except Exception:
    macro("kesSpecHash", todo("spec hash"))

# ------------------------------------------------------------------ write
(GEN / "macros.tex").write_text("% generated by figures/make_tables.py from runs/ -- do not edit\n" + "\n".join(
    f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())) + "\n")
(RUNS / "paper_numbers.json").write_text(json.dumps({"macros": macros, "per_model": per_model,
                                                     "correlation": corr, "complete_models": complete}, indent=1))
print(f"{len(ctf)} CTF runs, {len(kes)} realistic runs, complete models: {complete}")
