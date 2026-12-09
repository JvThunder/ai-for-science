#!/bin/bash
# Evaluate trained runs. Usage: scripts/evaluate_runs.sh <split: val|test> <run> [<run> ...]
# Local metrics on the whole split; global (reconstruction) metrics on up to $GLOBAL_LIMIT molecules.
SPLIT=$1; shift
GLOBAL_LIMIT=${GLOBAL_LIMIT:-300}
UV=${UV:-uv}
for RUN in "$@"; do
  CK=runs/$RUN/checkpoints/best_model.pt
  [ -f "$CK" ] || { echo "missing $CK"; continue; }
  $UV run python -m src.evaluation.local_metrics --checkpoint $CK --split $SPLIT \
      --out results/local/$SPLIT/$RUN > results/logs_${SPLIT}_${RUN}_local.txt 2>&1 || echo "local FAILED: $RUN"
  $UV run python -m src.evaluation.global_eval --checkpoint $CK --split $SPLIT --limit $GLOBAL_LIMIT \
      --methods graphchem3d graphchem3d_placement etkdg etkdg_mmff \
      --out results/global/$SPLIT/$RUN > results/logs_${SPLIT}_${RUN}_global.txt 2>&1 || echo "global FAILED: $RUN"
  echo "evaluated $RUN on $SPLIT"
done
