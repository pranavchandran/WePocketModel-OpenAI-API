#!/usr/bin/env bash
# Benchmark several CPU thread counts sequentially, one process per config.
set -euo pipefail
cd "$HOME/WePocketModel"
mkdir -p results/bench
for threads in 4 6 8; do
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
