# TODO — code fixes for revision rerun

Decisions for a person to check and sign off (methodology, training pipeline): see `HUMAN_TODO.md`.

**Constraint (user, 2026-12-09):** the dataset is fixed as it is — no HPC, no DFT pilot, no recomputed or new reference data.


See PLAN.md for the reasoning behind each item. Tags: `[R1.x]` = Reviewer 1, `[R2.x]` = Reviewer 2, `[Fx]` = finding in PLAN.md §1.
Status is updated as work proceeds; see PLAN.md §1b for changes to the plan.

## WS0 — Repo + reproducibility
- [ ] ~~Normalise CRLF~~ deferred: no commits requested; edits preserve CRLF [F12]
- [x] `config/config.yaml`: `train_folder: Database_final` [F12]
- [x] Delete duplicate `src/train_model.py` (identical to `src/train/train_model.py`) [F12]
- [x] Replace `hash(file)` with stable hash in `src/utils/dataset.py:550`, `src/train/train_loop.py:304`, `src/train/train_model.py:312` [F1]
- [x] `src/data/make_split.py`: CID-level train/val/test split → `splits/split_seed42.json` [R1.8, F1]
- [x] Dataset reads the split file; test split never touched during training [F2] (metrics side: WS4)
- [x] Save git SHA, config, split hash in checkpoints (`src/utils/checkpoint.py`)

## WS1 — Dataset accounting
- [ ] Explain 9,691 (paper) vs 9,566 (CSV) molecules [F15]
- [x] `src/analysis/dataset_stats.py`: per-file / per-split counts, sizes, bond orders, elements [R1.8]
- [ ] BLOCKED (input): selection criteria + PubChemQC→submitted→converged funnel needs the authors' job lists/QE outputs [R1.6]
- [ ] BLOCKED (input): `cpu_budget.py` needs the QE `.out` files from the original HPC campaign [R1.6] — only if the authors still have them; no new HPC runs
- [x] Organic vs metal-containing counts: 9,442 organic / 26 metal / 98 metalloid-noble [R2.4, F27]
- [ ] BLOCKED: atom-correspondence script not in repo → need it from authors for timing [R1.7]
- [ ] BLOCKED (input): `src/analysis/pbe_vs_b3lyp.py` needs PubChemQC B3LYP geometries (not in CSVs) [R1.6, R2.3]

## WS2 — Model / loss (retrain)
- [x] Periodic Δφ loss option (`wrapped` / `cosine`) in `src/utils/loss.py:177`; wrapped Δφ metrics [R2.6, F3]
- [x] Canonical neighbour ordering via WL refinement `canonical_ranks` (training side) [R1.12, R2.8, F8] — centre atom + inference side in WS3
- [x] Chirality: no stereo tags in data → disabled (`use_chirality: false`) [F9, R2.8]
- [x] Pass `subgraph_depth` from config; ablate 1/2/3 [R2.5, F10]
- [x] Rich edge features `data.edge_features: rich` (order × conjugated × ring = 16 types), train + v2 inference [R2.5]
- [ ] Run ablation `h_rich_edges` (after ladder)
- [x] Torsion target + head + cosine loss [R1.3, F4]
- [x] Per-type error tables via `local_metrics.py` (val/test); data-size + capacity sweeps defined (`--set plateau`) [R1.14]
- [x] Self-describing checkpoints (vocab + arch stored; loader uses them) [F14]
- [x] Fix validation θ/Δφ metric (wrong index, wrong denominator) [F13]
- [x] Final model saved to run dir, not `models/` [F17]; stale val-ID exporter disabled with split file [F18]
- [x] `train_fraction` option for learning curves [R1.14]
- [x] `src/experiments/run_matrix.py` (ablation / plateau / cv sets)
- [x] Random A/B orientation augmentation `data.random_orientation` [F20]
- [x] `a_v1_like` trained (v1-faithful baseline on fixed split)
- [x] ~~Run ablation ladder a2→g on fold 1~~ superseded by the rebuilt ladder (old runs in runs_5ep/)
- [x] Run plateau set (capacity / data size) [R1.14] on f_prior → flat local errors (PLAN §1b)
- [x] 5-fold CV of chosen config (cv_f_prior_fold0–4) → RMSD 1.36 ± 0.05, valid 0.83 ± 0.02 (PLAN §1b)
- [x] Fix global_eval val fold (was hard-coded to fold 1 → leakage for CV folds ≠ 1)

## WS3 — Reconstruction
- [x] Anchored azimuth (placed atoms → predicted torsion → anti default) in `reconstruct_v2.place_atoms` [R1.3, F4]
- [x] `molecules.run` uses v2 full by default (`--pipeline v1|v2_p1|v2`), writes validity JSON per figure [F5]
- [x] Fix wrapper import crash [F22]; PTFE CF3 caps [F23]; loader config merge [F24]
- [ ] Regenerate Fig. 4/5 structures with final model (v1 vs v2 panels)
- [x] Phase-3 `reconstruct_v2.refine`: bonds + angles + torsions + soft clash, exact grads via autograd [R1.3, R2.7]
- [x] `reconstruct_v2.py`: graph built once, all bonds predicted in one batched pass (O(B)) [F7, R1.17]
- [x] `tests/test_permutation_invariance.py` written (v2 assertion + v1 report) [R1.12]
- [ ] Run it with the final checkpoint

## WS4 — Evaluation
- [x] `src/evaluation/local_metrics.py`: test split only, all types to CSV, wrapped Δφ, torsion errors [R1.15, F2, F16]
- [x] `src/evaluation/global_eval.py`: heavy/all-atom RMSD to DFT (symmetry-aware), v1/v2/ETKDG/MMFF [R2.7]
- [x] Data-driven bond reference table `splits/bond_reference.json`
- [x] `src/evaluation/validity.py`: connectivity, bond outliers, clashes, fragments, aromatic planarity [R1.3, R2.7]
- [x] Calibrate clash (0.55·vdW sum) and planarity (0.40 Å) thresholds on fold-0 DFT references
- [x] Δφ azimuth restraints in `refine()` (fix out-of-plane aromatic substituents)
- [x] `tune_refine.py`: tune refinement weights on val (a_v1_like done, first grid)
- [x] Re-tune with `w_bond` → defaults w_bond 10, w_angle 1.0, w_azimuth 0.1 (a_v1_like)
- [x] Diagnose poor d_torsion refinement → model under-fit (F28) caused by per-file LR scheduling (F29); val MAE metric bug (F30)
- [x] `training.validation_mode: epoch` + explicit file positioning + num_epochs 60 / early stop 8; MAE broadcast fix
- [x] Archive 5-epoch runs → `runs_5ep/`, `results/5ep/`
- [x] Verification run `runs/d_torsion` (epoch+plateau): early-stopped at epoch 10, no improvement at LR 1e-3
- [x] Short regime tests (`--set short`): per_file10 / plateau10 / cosine10 → torsion term trades off θ/distance (F31)
- [x] Symmetry-aware torsion loss (`loss.torsion_symmetric`), equivalent-atom dihedral targets in dataset [F31]
- [x] `src/experiments/quick_check.py` (val metrics, rare-bond train/val MAE, reconstruction validity)
- [x] Short runs round 1: s_cos_notors, s_cos_tors01, s_cos_symtors (torsion w=1 hurts; F32 found)
- [x] `model.distance_prior` (learnable covalent radii + correction) [F33]
- [x] `data.tie_order: azimuth`, `loss.phi_mirror`, mirror-aware torsion loss + mirror-invariant refine restraints [F32]
- [x] `train_model.py` exit code on failure [F34]
- [x] Short runs round 2 (s2_*): mirror loss works (Δφ 6.3° mirror-inv); C–Cl not fixed → F35 found
- [x] `training.optimizer: adamw` with no decay on embeddings/radii/biases/norms [F35]
- [x] Short runs round 3 (s3_*): AdamW fixes C–Cl (0.010 Å); all local metrics 2–7× better
- [x] Guard degenerate (<0.5 Å) bond predictions in v2 (`n_fallback_bonds`)
- [x] Re-tune refinement on s3 models → w_angle 1.0, w_azimuth 0.1, w_torsion 0 (new `refine()` default)
- [x] New defaults in config.yaml; ablation ladder rebuilt (v1_exact, a_train … g_torsion, variants)
- [x] Run ladder rungs v1_exact … g_torsion (≈2 h; all 8 exit 0, 2026-12-05)
- [x] Evaluate ladder on val (evaluate_runs.sh + quick_check → results/quick_check/ladder_val.csv) → BASE_RUN = f_prior (PLAN §1b)
- [x] Explain e_mirror validity drop → aromatic planarity failures (also p_hidden256)
- [x] Decide: aromatic planarity restraint in refine() → user chose to run test with the current pipeline (2026-12-06); restraint not added
- [x] Test evaluation (once): f_prior + v1_exact, all 957 test molecules → results/{local,global}/test/ (PLAN §1b)
- [x] Planarity restraint tried on val (w_planar) → no validity gain; default off (PLAN §1b)
- [x] Add mirror-invariant Δφ to local_metrics.py (`dphi_*_mirror_inv`); re-run on test f_prior
- [x] Local accuracy of final structures vs DFT, all methods (`src/evaluation/structure_geometry.py` → results/structure/test/f_prior)
- [x] Rigid vs flexible breakdown of reconstruction RMSD (rotatable-bond count) [R2.5] — rmsd_by_flexibility.csv
- [x] Rigid-fragment RMSD, dRMSD, TFD for all methods on test (shape_metrics.csv)
- [x] GC3D + MMFF relaxation (`gc3d_v2_mmff`) on test → valid 0.96, RMSD 1.23 (PLAN §1b); additional method
- [x] Option 1 code: `reconstruct_dg` + `gc3d_bounds_matrix` (reconstruct_v2), `src/experiments/tune_dg.py`
- [x] Option 1: tune tol12 / tol13 / refine_after on val fold 1 → tol12 0.005, tol13 0.1, refine on (PLAN §1b)
- [x] Option 1: sweep w_planar × w_azimuth after DG → valid 0.923, planar 0.94; failures = Kekulé-written aromatic rings
- [x] Planarity term uses RDKit-perceived aromaticity of the input graph
- [x] Re-sweep w_planar × w_azimuth with perceived aromaticity → valid 0.98, planar 0.997, RMSD 1.245 (val)
- [x] Option 2 code: binned torsion head + set-valued loss (model/loss), probs in predict_all_bonds, `w_tdist` in refine
- [x] Option 2: train `k_torsion_bins` (72 × 5°, soft CE) and `k_torsion_bins_cos` → head accuracy 0.75 vs 0.31 (PLAN §1b)
- [x] Option 2: tune_dg with w_tdist on val → hurts at every weight (negative result; PLAN §1b)
- [x] `gc3d_dg` method (reconstruct_dg defaults = val-selected settings) in global_eval + structure_geometry
- [x] Pick final reconstruction on val → gc3d_dg (f_prior)
- [x] ONE more test evaluation of gc3d_dg → valid 0.969, RMSD 1.237, bond MAE 0.0066 Å (PLAN §1b); stated as post-first-test revision
- [x] NumPy backend for refine() (analytic gradients; matches torch to 1e-10 on 25 val molecules)
- [x] Speed/quality of numpy vs torch refine on val → identical results, 2.6× faster (PLAN §1b)
- [x] Refine rounds / maxiter sweep on val (DG starts): 2 rounds × 50 iterations = same quality, ~½ refine time (gc3d_dg defaults unchanged: already test-evaluated)
- [x] ETKDG start + NN refine vs gc3d_dg vs ETKDG(+MMFF) on val → same quality as gc3d_dg, 34 vs 62 ms (PLAN §1b)
- [x] Chunk assembly code (`src/reconstruction/chunks.py`)
- [x] Chunk assembly vs gc3d_dg vs ETKDG on val → RMSD +0.27 Å worse (clash-chosen rotations), not faster; not adopted
- [x] Item 3 code: `src/evaluation/ensemble_eval.py`
- [x] Item 3: run on val (150 molecules, k=10, floor k=50) → best-of-10 equal for all methods (0.65–0.68 Å), gc3d_dg highest valid fraction (0.98 vs ETKDG 0.93); no conformer-search gain (PLAN §1b)
- [x] Item 2 code: Laplace uncertainty heads on detached features (`model.uncertainty`, `loss.uncertainty_nll`; unit-tested: no gradient reaches the encoder), σ stored in `BondPrediction`, σ-scaled DG bounds (`unc_k12`/`unc_k13` in `gc3d_bounds_matrix` / `reconstruct_dg` / `tune_dg`), σ columns in local_metrics, `src/evaluation/uncertainty_eval.py`
- [x] Item 2: train `m_uncertainty` → local val metrics → calibration/selective (PLAN §1b)
- [x] Item 2: per-molecule σ vs RMSD / invalid-structure AUROC (0.94)
- [ ] Item 2: tune unc_k12/unc_k13 on val (with m_dist_linear, which also has σ heads)
- [x] F36 found (saturated tanh distance correction) → `model.distance_correction: linear`
- [x] Train `m_dist_linear` → failed (exploding distances) → F37 (BatchNorm dead channels)
- [x] Train `n_layernorm` + `n_layernorm_linear` → n_layernorm_linear chosen on val (F38: n_layernorm Δφ collapsed); full-val paired + calibration done
- [x] unc_k12/unc_k13 tuning on val → no gain, not adopted (PLAN §1b)
- [x] Invalid-structure AUROC of σ for n_layernorm_linear → 0.77 (oracle 0.84)
- [ ] CV (5 folds) of n_layernorm_linear: robustness incl. F38 frequency — needs user OK (5 retrains)
- [x] Test evaluation of the final model/pipeline = 3rd test use (user OK 2026-12-08): x_stereo_ln + linear v2, with and without stereo tags → `results/{global,structure,local}/test/x_stereo_ln*` (PLAN §1b)
- [ ] CV error bars for the final pipeline (gc3d_dg on each cv_f_prior_fold model's own val fold)
- [ ] Scaffold split (Bemis–Murcko) + size-extrapolation split (train small → test largest): one retrain each, val/test reporting
- [ ] Uncertainty calibration + selective prediction (accuracy vs coverage) once the uncertainty head exists
- [x] Error analysis by chemistry class code + val run (`src/analysis/error_by_class.py`, results/error_by_class/val/f_prior)
- [x] Add gc3d_dg to the val class table (300 common molecules; gc3d_dg itself run on all 1722 val)
- [x] ETKDG / ETKDG+MMFF on all 1722 val molecules → paired comparison (PLAN §1b; results/global/val/f_prior_gc3d_dg/full_val_paired.csv)
- [ ] Downstream utility: relaxation steps/time to converge from each method's structure — DFT dropped (no HPC); only a local method (MMFF, or xTB if installed), needs user OK
- [ ] Oligomer series (n = 1…k): time + quality vs length, measured sizes only (part of the benchmark)
- [x] Benchmark harness: gc3d_dg added, every method in a child process with the same thread budget, memory, failures, 4-panel figure + phases figure; smoke run OK
- [x] Preliminary CPU benchmark ≤ 2000 bonds (not idle machine) → PLAN §1b
- [x] Status report for colleagues: `reports/revision_status/report.pdf` (source `report.tex`, build with `~/.local/bin/tectonic report.tex`); update it if numbers change
- [ ] Full benchmark on an idle machine, CPU (`--device cpu`) and GPU (`--device cuda`) — user launches
- [x] Plot: timeout markers spread + ↑; v2 memory = fixed prediction batch (bounded, not a leak)
- [x] Freeze setup: config.yaml = f_prior (header), `--pipeline auto` (dg ≤ 250 bonds, v2 above) in SMILES CLI + figure scripts
- [x] Loss-balance sweep (user, 2026-12-08): geometry_weight 4 / 8 / 16 vs f_prior 2 (`w_geom*`, fold 1 only) → **keep 2**. Val (results/quick_check_wgeom.csv): dist MAE 0.0065 → 0.0069 / 0.0078 / 0.0074 Å (worse), θ 2.12 → 2.12 / 2.18 / 2.19°, mirror-inv Δφ 2.82 → 2.84 / 2.78 / 2.66°, v2 recon valid 0.85 → 0.77 / 0.81 / 0.82, RMSD 1.31 → 1.32 / 1.33 / 1.32 Å (n=100). Angles near their floor; extra weight only costs distance accuracy. gc3d_dg run skipped (no candidate)
- [x] Stereo input, step 1 (no retrain): R/S + E/Z tags into DG / ETKDG on val → −0.15 Å RMSD on stereo molecules for both; gap unchanged (PLAN §1b)
- [x] gc3d_dg stereo loss = embed-failure fallbacks, not refine → `retry_rdkit_bounds` → 99.4 % correct
- [x] Stereo-aware and stereo-free results both reported (test, 3rd use, 2026-12-08)
- [ ] Stereo input, step 2 (retrain, user OK 2026-12-08; answers R2.8 + F9): handedness of A/B (slot_parity w.r.t. canonical slot order) as node feature where RDKit sees a real stereocentre and the slot order is untied; mirror Δφ loss off there. E/Z dropped as model input (ETKDG handles it). Mainly for the v2/polymer mode
  - [x] code: `data.stereo_input`, `geometry.slot_parity/slots_untied`, `MolGraph.set_stereo_from_mol/parity`, `stereo_mol=` through reconstruct/reconstruct_dg/reconstruct_auto, run `x_stereo`
  - [x] `tests/test_stereo_parity.py`: tags vs DFT geometry 849/852 agree (3 = one distorted centre, CID 425516); training labels vs inference 291/294 (same centre). Ties (e.g. ring cis/trans with graph-equivalent arms) → no input in both
  - [x] `x_stereo` (fold 1, val): right-handed stereocentre queries 49 % → 99.6 % (label Δφ at centres 61° → 6°); v2 rebuild with tags: stereo correct 0.44 → 0.94, median RMSD on stereo mols 1.58 → 1.36 Å. But distance outliers (>0.3 Å) 23 → 124, stuck at r_sum + 0.5 Å (F36/F37, not stereo-related) → gc3d_dg validity 0.99 → 0.95. results/stereo_local, results/stereo_input/val/{x_stereo,f_prior_v2}
  - [x] `x_stereo_ln` (stereo + LayerNorm + linear correction, F37 fix): better local metrics, gc3d_dg unchanged, v2 stereo 0.94; v2 validity 0.88 → 0.83 (planarity) — see PLAN §1b
  - [x] **Default model → x_stereo_ln** (user 2026-12-08): config.yaml, AGENTS.md, SMILES CLI stereo
  - [x] v2 planarity: w_planar 0.1 now the reconstruct() default (val 300, no tags): x_stereo_ln valid 0.817 → 0.870, planar 0.86 → 0.97, ΔRMSD +0.025 [−0.008, +0.059]; = f_prior old default (0.873; ΔRMSD +0.007, CI ∋ 0). f_prior itself: valid unchanged 0.873 (planar 0.90 → 0.95, 26 ↔ 26 swaps). results/v2_planar_val.csv
  - [x] Planarity restraint with signed targets (cis 0° / trans 180° from ring membership; DFT agrees 14671/14677): sin² folded polystyrene rings (1,3 atoms 1.29 Å). v2 val validity: f_prior 0.873 → 0.953, x_stereo_ln 0.830 → 0.943 (27 vs 6 vs old v2, p < 0.001), RMSD unchanged; gc3d_dg unchanged (0.989 / 0.976)
  - [x] Example gallery `src/analysis/example_gallery.py` → results/examples/ (val molecules DFT | ETKDG | v1 | v2; polymers ETKDG | v1 | v2 + close-ups). v1 = runs/v1_exact (released v1 model not loadable, F14)
  - [x] Test re-run with x_stereo_ln (3rd use, user OK 2026-12-08)
  - [ ] Figures / full benchmark with x_stereo_ln + v2
  - [x] Training ladder rescored with current v2 incl. stereo rungs → `results/quick_check_ladder.csv`, report §ladder
  - [x] Is 10 epochs enough? **Yes, keep 10.** `x_stereo_ln_ep20` vs `x_stereo_ln` (val): dist MAE 0.0061 → 0.0059 Å, θ 1.996 → 1.996°, Δφ mirror-inv 2.49 → 2.45° (all < seed noise), v2 valid 0.950 → 0.950, RMSD 1.374 → 1.398 Å (n=300). results/quick_check_epochs.csv (R1.14)
  - [x] Results page `src/analysis/gallery_page.py` → results/examples/examples_3d.html: tab per example molecule (3Dmol, synced views, DFT overlay) + Metrics tab with every val table; GraphChem3D shown as linear v2 only (user: no GC3D + DG in comparisons)
  - [x] quick_check refine now uses w_planar 0.1 like reconstruct() (`--w-planar 0` = before)
  - [x] Status report updated (reports/revision_status/report.tex/pdf, 8 Dec): new default model, stereo, signed planarity, v2 vs ETKDG (better / not better), input requirements, rejected ideas, next steps
- [ ] Regenerate Fig. 4/5 structures with `--pipeline v2` (default since 2026-12-08) (figure polymers: choose sizes; report validity json per figure)
- [x] Variants on f_prior: v_cosine_phi, h_rich_edges, i_depth2, j_depth3 → evaluated on val; none beats f_prior beyond noise (PLAN §1b)
- [ ] Then plateau set, 5-fold CV, test once
- [x] ~~Re-run full ablation ladder with the new regime~~ done as the rebuilt ladder above; h_rich_edges is a variant on BASE_RUN
- [x] Re-tune refinement weights (incl. w_torsion) on the retrained models; set `refine()` defaults (done on s3 models; w_torsion 0)
- [x] Re-run `evaluate_runs.sh val` on all finished runs with the new validity rules + refinement (ladder, 2026-12-05)
- [x] MMFF ΔE (single point + 200-step relax) vs MMFF-minimised DFT geometry [R1.17] (xTB not installed)
- [ ] C=O/C=N/amide and rotatable-vs-rigid breakdowns [R2.5]

## WS5 — Benchmark (replaces Fig. 6)
- [x] `src/benchmark/plot.py`: measured points only, per-method fits within measured range, bootstrap CI
- [x] `src/benchmark/run_benchmark.py`: same molecules, overlapping sizes, all methods, repeats, killable timeouts, failures logged [R1.17, F6]
- [ ] Run benchmark (cuda + cpu) after training finishes
- [x] Methods: GraphChem3D v2 (P1 / full), v1 P1, ETKDGv3 (+random-coords fallback), ETKDG+MMFF
- [x] Record time + RMSD + validity + MMFF energy/atom
- [x] `python -m src.reconstruction.reconstruct_v2 --smiles … | --graph-json …` CLI; input = graph only [R1.16]

## WS6 — DFT settings (dropped 2026-12-09: no HPC; dataset fixed)
- [x] `QE_PROFILE=revision`: fixed occupations, MT isolated correction, D3, enlarged box [R2.2, R2.4, F26]
- [x] `src/analysis/dft_settings_pilot.py` prepare/compare; 151 inputs written to `pilot_dft/`
- [-] ~~HPC: run pilot, decide on full rerun~~ — dropped (no HPC). Answer R2.2/R2.4 in text: settings as used, their expected effect, limitation stated; `QE_PROFILE=revision` and `pilot_dft/` kept for future work

## Final
- [x] `scripts/evaluate_runs.sh`, `src/experiments/summarize.py` (val for selection, test once)
- [ ] Regenerate all tables (main + SI) and Figs 3–6 from scripts, one command each
- [ ] Update README with exact rerun commands
- [x] Centre (diameter-midpoint) start for v2 placement tested on val → worse (+0.07 Å paired), not adopted; `--start center` kept
- [x] Leakage audit (F40): CID split clean; 26 test molecules duplicate a training graph, results unchanged without them

## Full rerun with clean names (code ready 2026-12-09; launch only with the user's OK)
- [x] Planarity restraint off by default; `--planarity` / `graphchem3d_planarity` to add it
- [x] Names without v1/v2 / letters (pipeline, methods, runs); `reconstruct_v2.py` → `pipeline.py` (shim)
- [x] `run_matrix` rewritten: explicit settings per run (F41), `--list`, side-effect-free `--dry-run`
- [x] `scripts/run_all.sh` stages; README front page; results page reads the new layout
- [x] Unused code → `archive/` (archive/README.md); optional tools kept
- [x] `data` stage done 2026-12-09 (leakage audit reproduced)
- [ ] **Blocker:** `train` stage collapsed twice (F38, Δφ sigmoid saturation); fix the Δφ output, check on fold-1 val, then retrain
  - [x] `model.phi_output: circular` added (flag; old = sigmoid)
  - [x] `run_matrix --set circular_check` (3 seeds) + val comparison: no collapse, Δφ equal, θ +0.05–0.2°
  - [x] adopted (user 2026-12-09): config.yaml `phi_output: circular`; ladder step `circular_azimuth`
  - [ ] `run_all.sh train` (final model, circular)
  - [ ] report.tex ladder section: add the `circular_azimuth` rung after the rerun
- [x] F42: keep stereocentre handedness in refinement (`stereo_strict`: signed azimuth + chirality volume term); fold-1 val: stereo all-correct 107 → 122 of 123, RMSD/validity unchanged
- [x] F42: `stereo_strict` is the default whenever stereo tags are given (user 2026-12-09); `--no-stereo-strict` = old
- [ ] F42 follow-up (optional): chirality check during placement (1/123 val molecules has ring centres inverted at placement)
- [x] F42: DG pipeline strict by default too — val (300): neutral (stereo 122/123 both ways, ETKDG embedding already right; validity 0.983 both, RMSD +0.005 = run-to-run noise)
- [x] Local Δφ metric strict at stereocentres (local_metrics, quick_check), like the loss; old one kept as `*_mirror_inv_everywhere`; Δφ at stereocentres reported alone (quick_check is stereo-free by design → no stereocentres there)
- [x] Training log prints mirror-invariant Δφ next to the plain one (checked with a tiny 1-epoch run)
- [x] PoseBusters added (dependency 0.6.5; RDKit/torch/numpy unchanged): `src/evaluation/posebusters_eval.py`; global_eval columns pb_<test>, pb_valid, pb_geometry_valid (also for the DFT reference); `--no-posebusters` to skip
- [ ] PoseBusters on 300 val molecules (final model ± planarity, ETKDG, ETKDG+MMFF) — running; 30-molecule smoke test: GraphChem3D fails PoseBusters' internal clash check more often than ETKDG (to look into)
- [ ] Results page / ladder table / error_by_class: show pb_valid and pb_geometry_valid as headline validity
- [ ] `scripts/run_all.sh train` → `ladder` → `extra` (ask before the long training stages)
- [ ] `scripts/run_all.sh val`, then choose; `CONFIRM_TEST=1 scripts/run_all.sh test` once (a fresh model: disclose as the
      final test evaluation; earlier uses stay disclosed)
- [ ] `scripts/run_all.sh benchmark` on an idle machine (user launches)
- [ ] `scripts/run_all.sh examples`; regenerate report tables from the new outputs
