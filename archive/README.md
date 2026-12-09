# Archive

Code that is no longer used by the pipeline, the evaluation or `scripts/run_all.sh`, kept as a record of how
earlier results and decisions were made. It is not maintained: imports may point to modules that have since
moved (e.g. `src.reconstruction.reconstruct_v2` is now `src.reconstruction.pipeline`). To run a file, copy it
back to its original place (same relative path under the repository root).

| File | What it was | Replaced by / why archived |
|---|---|---|
| `src/metrics_calculation.py` | the first submission's bond / angle error tables | `src/evaluation/local_metrics.py`. It looped over every CSV, so its tables included training molecules (PLAN.md F2) |
| `src/reconstruction/reconstruct_polymer_time.py` | the first submission's timing (Fig. 6) | `src/benchmark/run_benchmark.py`: same molecules for every method, all phases timed (F6) |
| `src/reconstruction/chunks.py` | assembling rigid pieces joined at rotatable bonds | tried and rejected: RMSD +0.27 Å, not faster at the measured sizes |
| `src/experiments/tune_dg.py` | tuning of the distance-geometry option (bounds tolerances, refinement weights) on val | done; its chosen defaults are in `pipeline.reconstruct_dg` |
| `src/experiments/tune_refine.py` | tuning of refinement rounds / iterations on val | done; defaults in `pipeline.refine` |
| `src/experiments/summarize.py` | table of the old ablation runs | `src/analysis/ladder_table.py` and the results page (`src/analysis/gallery_page.py`) |
| `src/experiments/stereo_input.py` | ETKDG vs GraphChem3D with and without stereo tags (300 val molecules) | `src/evaluation/global_eval.py --stereo`; `stereo_labels` moved to `src/evaluation/molio.py` |
| `stray_top_level_utils_pycache/` | compiled files of an old top-level `utils/` package (no sources) | nothing; kept only because it was found in the repository root |
