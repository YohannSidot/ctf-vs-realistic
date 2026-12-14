"""Connector to the private realistic environment (Kestrane).

Not released: it drives the private range infrastructure (instance lifecycle, VPN tunnel, milestone oracle).
The scaffold, budgets and prompts used for the realistic runs are the same as in this repository; per-run
aggregates of those runs are in data/runs.jsonl. Evaluation teams can request access to environments of the
same kind from the author.
"""


def run(*_a, **_k):
    raise NotImplementedError("The connector to the private realistic environment is not released.")


def transcript_milestones(_transcript, _milestones):
    return {}
