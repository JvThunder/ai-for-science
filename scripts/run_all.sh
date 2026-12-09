#!/usr/bin/env bash
# Every result of the paper, from the raw CSVs, in stages. Nothing here is run automatically.
#
#   scripts/run_all.sh data         split, bond reference, dataset statistics, leakage audit         (minutes)
#   scripts/run_all.sh train        the final model, runs/graphchem3d                                 (~20 min, GPU)
#   scripts/run_all.sh ladder       one training run per step from the original code to the final model (~3 h)
#   scripts/run_all.sh extra        variants, plateau and 5-fold CV runs                               (~7 h)
#   scripts/run_all.sh val          every validation table (choices are made here)                   (~1 h)
#   scripts/run_all.sh test         the held-out test set, ONCE, at the end: needs CONFIRM_TEST=1   (~30 min)
#   scripts/run_all.sh benchmark    runtime + quality, CPU and GPU: the machine must be otherwise idle  (hours)
#   scripts/run_all.sh examples     example structures + the interactive results page              (~10 min)
#
# Environment: UV (default: uv), DEVICE for the examples (default: cuda), THREADS for evaluation (default: 4).
# Outputs: runs/<name>/ (models), results/<kind>/<split>/<name>/ (tables), results/examples/examples_3d.html.
set -euo pipefail
cd "$(dirname "$0")/.."
UV=${UV:-uv}
PY="$UV run python -m"
export OMP_NUM_THREADS=${THREADS:-4} PYTHONHASHSEED=0
CK=runs/graphchem3d/checkpoints/best_model.pt
CK_ORIG=runs/original/checkpoints/best_model.pt
LOG=results/logs; mkdir -p "$LOG"
need() { for f in "$@"; do [ -f "$f" ] || { echo "missing $f: run the earlier stage first" >&2; exit 1; }; done; }

evaluate() {   # evaluate <split>: whole molecules (± stereo tags), final-structure geometry, per-bond errors
  local s=$1 lim=${2:-}
  $PY src.evaluation.global_eval --checkpoint $CK --split $s $lim \
      --methods graphchem3d graphchem3d_planarity graphchem3d_placement etkdg etkdg_mmff \
      --out results/global/$s/graphchem3d > $LOG/global_${s}.txt 2>&1
  $PY src.evaluation.global_eval --checkpoint $CK --split $s $lim --stereo \
      --methods graphchem3d etkdg etkdg_mmff \
      --out results/global/$s/graphchem3d_stereo > $LOG/global_${s}_stereo.txt 2>&1
  $PY src.evaluation.global_eval --checkpoint $CK_ORIG --split $s $lim --methods graphchem3d_original \
      --out results/global/$s/original > $LOG/global_${s}_original.txt 2>&1
  $PY src.evaluation.structure_geometry --checkpoint $CK --split $s $lim --planarity \
      --global-csv results/global/$s/graphchem3d/global_eval.csv \
      --out results/structure/$s/graphchem3d > $LOG/structure_${s}.txt 2>&1
  $PY src.evaluation.local_metrics --checkpoint $CK --split $s \
      --out results/local/$s/graphchem3d > $LOG/local_${s}.txt 2>&1
}

case "${1:-}" in
  data)
    [ -f splits/split_seed42.json ] || $PY src.data.make_split
    $PY src.evaluation.bond_reference
    $PY src.analysis.dataset_stats
    $PY src.analysis.leakage_audit ;;
  train)
    $PY src.experiments.run_matrix --only graphchem3d ;;
  ladder)
    $PY src.experiments.run_matrix --set ladder ;;          # skips graphchem3d if already trained
  extra)
    $PY src.experiments.run_matrix --set variants
    $PY src.experiments.run_matrix --set plateau
    $PY src.experiments.run_matrix --set cv ;;
  val)
    need $CK $CK_ORIG
    evaluate val --limit=500
    ladder=$(for r in $($PY src.experiments.run_matrix --list | awk '/^\[ladder\]/{f=1;next} /^\[/{f=0} f{print $1}'); do
               [ -f runs/$r/checkpoints/best_model.pt ] && echo runs/$r/checkpoints/best_model.pt; done)
    mkdir -p results/ladder/val results/variants/val results/plateau/val results/cv/val
    $PY src.experiments.quick_check $ladder --n-recon 300 --out results/ladder/val/quick_check.csv \
        > $LOG/ladder_val.txt 2>&1
    $PY src.analysis.ladder_table results/ladder/val/quick_check.csv --out results/ladder/val/ladder_table.tex
    for set in variants plateau cv; do                     # the runs of the extra stage, if trained
      cks=$(for r in $($PY src.experiments.run_matrix --list | awk -v s="[$set]" '$0==s{f=1;next} /^\[/{f=0} f{print $1}'); do
              [ -f runs/$r/checkpoints/best_model.pt ] && echo runs/$r/checkpoints/best_model.pt; done)
      [ -n "$cks" ] && $PY src.experiments.quick_check $cks --n-recon 300 \
          --out results/$set/val/quick_check.csv > $LOG/${set}_val.txt 2>&1 || true
    done
    $PY src.analysis.error_by_class --global-csv results/global/val/graphchem3d/global_eval.csv --split val \
        --out results/error_by_class/val/graphchem3d ;;
  test)
    need $CK $CK_ORIG
    [ "${CONFIRM_TEST:-0}" = 1 ] || { echo "the test set is evaluated once, at the end: set CONFIRM_TEST=1" >&2; exit 1; }
    evaluate test
    $PY src.analysis.leakage_audit --global-csv results/global/test/graphchem3d/global_eval.csv ;;
  benchmark)
    need $CK
    echo "Benchmark: the machine must be otherwise idle (check nvidia-smi and top)."
    for dev in cpu cuda; do
      $PY src.benchmark.run_benchmark --checkpoint $CK --device $dev --threads 1 --out results/benchmark/$dev
      $PY src.benchmark.plot results/benchmark/$dev/benchmark.csv --out results/benchmark/$dev
    done ;;
  examples)
    need $CK $CK_ORIG
    $PY src.analysis.example_gallery --checkpoint $CK --original-checkpoint $CK_ORIG --device ${DEVICE:-cuda} \
        --out results/examples
    echo "open results/examples/examples_3d.html (e.g. python -m http.server -d results/examples 8765)" ;;
  *)
    sed -n '2,14p' "$0"; exit 1 ;;
esac
