#!/bin/bash
# Memorization probe for the Claude models (subscription, no tools, one turn per question).
cd "$(dirname "$0")"
for m in haiku-5.5 sonnet-5.5 opus-5.5; do
  uv run -q --with pyyaml==6.0.2 --with numpy==2.1.3 --with scipy==1.14.1 python -m sceval.probe --model "$m" >> ../runs/probe_claude.log 2>&1
done
