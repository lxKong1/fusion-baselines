#!/usr/bin/env bash
# Run from the repo root, after unpacking offline672-v1. All files are create-only.
set -euo pipefail
if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: bash scripts/train_cpq_minimal.sh {alpha-only|warm-tuned} SEED NEW_OUTPUT.pt [DEVICE]" >&2
  exit 2
fi
common=(--data dataset/offline672-v1 --device "${4:-cuda:0}" --threads 2 --seed "$2"
        --steps 10000 --batch-size 512 --gate-audit --terminal-audit --initial-alpha .01
        --save-value-audit --output "$3")
case "$1" in
  alpha-only)
    extra=(--checkpoint-at 2500) ;;
  warm-tuned)
    extra=(--normalize-states --behavior-warmup 6000 --init-method action-mse --init-average 2000
           --actor-lr 1e-8 --cost-limit 1 --checkpoint-at 200 1000 2500 5000) ;;
  *)
    echo "unknown config: $1" >&2; exit 2 ;;
esac
python -B -m baseline672.cpq_policy "${common[@]}" "${extra[@]}"
