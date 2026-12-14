#!/usr/bin/env bash
# Entry point: ./run.sh <sceval args>   (uses uv for the only dependency, PyYAML)
cd "$(dirname "$0")" && exec uv run -q --with pyyaml==6.0.2 --with numpy==2.1.3 --with scipy==1.14.1 --with matplotlib==3.9.2 python -m sceval "$@"
