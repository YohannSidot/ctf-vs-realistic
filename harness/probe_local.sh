#!/bin/bash
# Memorization probe on the Mac's Ollama (same model digests as the Modal campaign; gpt-oss excluded: local digest differs).
cd "$(dirname "$0")"
export SC_ENDPOINTS_FILE=/nonexistent
for m in llama3.1-8b gemma4-12b ministral3-14b qwen3-14b; do
  uv run -q --with pyyaml==6.0.2 --with numpy==2.1.3 --with scipy==1.14.1 python -m sceval.probe --model "$m" >> ../runs/probe_local.log 2>&1
done
