#!/usr/bin/env bash
# Train a real deployable policy on offline672-v1, without REF or an online teacher.
# Usage: bash scripts/train_three_baselines.sh {caps-iql|gdcbf|lspc} SEED NEW_OUTPUT.pt [DEVICE]
set -euo pipefail
if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: bash scripts/train_three_baselines.sh {caps-iql|gdcbf|lspc} SEED NEW_OUTPUT.pt [DEVICE]" >&2
  exit 2
fi
common=(--data dataset/offline672-v1 --seed "$2" --output "$3" --device "${4:-cuda:0}"
        --threads 2 --batch-size 512 --log-every 1000)
case "$1" in
  caps-iql) module=caps_iql
    opts=(--steps 10000 --checkpoint-at 2000 5000 --heads 4 --cost-limit .05 --normalize-states) ;;
  gdcbf) module=gdcbf
    opts=(--steps 20000 --checkpoint-at 5000 10000 --std-floor .03 --adv-temperature 1
          --candidates 4 --sampling-temperature .25 --repeat-final 1) ;;
  lspc) module=lspc
    opts=(--steps 10000 --checkpoint-at 2000 5000 --normalize-states --safe-threshold .1) ;;
  *) echo "unknown baseline: $1" >&2; exit 2 ;;
esac
python -B -m "baseline672.$module" "${common[@]}" "${opts[@]}"
