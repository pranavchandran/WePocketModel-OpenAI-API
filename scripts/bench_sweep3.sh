#!/usr/bin/env bash
# Repeat points around the apparent optimum to check reproducibility.
set -euo pipefail
cd "$HOME/WePocketModel"
for threads in 3 4 5 4; do
  tag="$threads-$(date +%H%M%S)"
  echo "=== threads ${threads} (${tag}) ==="
  .venv/bin/python -m serve.benchmark \
    --model-dir checkpoints/WePocketModel1.0-2B-GGUF-q4 \
    --threads "$threads" \
    --context-size 4096 \
    --tokens 32 \
    > "results/bench/t${tag}.json" 2> "results/bench/t${tag}.err"
  grep -E 'tokens_per_second|decode_seconds|prefill_seconds' "results/bench/t${tag}.json"
done
echo ALL_DONE
