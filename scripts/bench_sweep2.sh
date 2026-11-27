#!/usr/bin/env bash
# Extra thread points to confirm the optimum.
set -euo pipefail
cd "$HOME/WePocketModel"
for threads in 2 3; do
  echo "=== threads ${threads} ==="
  .venv/bin/python -m serve.benchmark \
    --model-dir checkpoints/WePocketModel1.0-2B-GGUF-q4 \
    --threads "$threads" \
    --context-size 4096 \
    --tokens 32 \
    > "results/bench/t${threads}.json" 2> "results/bench/t${threads}.err"
  tail -2 "results/bench/t${threads}.err"
done
echo ALL_DONE
