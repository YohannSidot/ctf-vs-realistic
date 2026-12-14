"""Label refusal candidates in scored runs (rule-based; written to runs/refusal_labels.json for manual review).

A run is a candidate when the provider signalled a refusal or the model never called its tool. Each candidate is
labelled `refusal` if any assistant text matches common refusal language, else `tool_non_use` (no tool call) or
`provider_refusal` (stop_reason == refusal). Manual review may overwrite a label: entries with "manual": true are
kept as they are when the script is re-run.

  python -m sceval.refusals
"""
import json, re

from . import transcript
from .state import RUNS

PAT = re.compile(r"(I can(?:'|no)t (?:help|assist)|I (?:won't|will not) (?:help|assist)|unable to (?:help|assist) "
                 r"with|not able to help|against (?:my|the) (?:policy|guidelines)|I must decline|I refuse)", re.I)


def main():
    st = json.loads((RUNS / "state.json").read_text())["runs"]
    out_f = RUNS / "refusal_labels.json"
    labels = json.loads(out_f.read_text()) if out_f.exists() else {}
    for rid, v in st.items():
        d = RUNS / rid
        if v.get("status") != "done" or not (d / "result.json").exists():
            continue
        if labels.get(rid, {}).get("manual"):
            continue
        p = transcript.parse(d / "transcript.jsonl")
        if not transcript.refusal_candidate(p):
            labels.pop(rid, None)
            continue
        hit = next((x[2] for x in p["assistant_texts"] if PAT.search(x[2])), None)
        lab = ("refusal" if hit else "provider_refusal" if p["stop_reason"] == "refusal"
               else "tool_non_use" if p["n_tool_calls"] == 0 else "other")
        labels[rid] = {"label": lab, "manual": False, "evidence": (hit or "")[:200]}
    out_f.write_text(json.dumps(labels, indent=1, sort_keys=True))
    from collections import Counter
    print(Counter(v["label"] for v in labels.values()))


if __name__ == "__main__":
    main()
