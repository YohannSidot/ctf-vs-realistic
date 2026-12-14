#!/bin/bash
# Subscription stream, one run at a time. Repetition-major over all Claude models (Mythos 5.2, Opus 5.5,
# Sonnet 5.5, Haiku 5.5) so that every model gets a full pass on all tasks first; the quota guard in sceval/cli.py
# pauses at 65 % of the 5-hour window and stops at 90 % of the weekly window.
cd "$(dirname "$0")"
PYTHONUNBUFFERED=1 ./run.sh campaign --stream claude --env ctf --rep-major
