# PLAN — Code fixes for the GraphChem3D revision (J. Cheminformatics, major revision)

Sources: `papers/review.pdf` (Reviewer 1, items R1.1–R1.18), `papers/report 1.pdf` (Reviewer 2, items R2.1–R2.9),
manuscript `papers/v1_covered_*.pdf`.

**Scope:** code changes only, so that every experiment can be rerun and every number/figure regenerated.
Writing-only comments (literature review R1.1/R1.2/R1.4/R2.1, condensing text R1.5/R1.13, citation typo R2.9,
conclusions R1.18) are **out of scope** here. No code has been written yet; this file says what *will* change.

---

## 1. What we found in the current code (why a rerun is needed)

These are confirmed by reading the code, not guesses. Each one invalidates or weakens a reported result.

| # | Problem | Where | Effect on paper |
|---|---------|-------|-----------------|
| F1 | Train/val split seeded with `hash(filename)`. Python string hashing is randomised per process, so **every run gets a different split**. | `src/utils/dataset.py:550`, `src/train/train_loop.py:304`, `src/train/train_model.py:312` | "Deterministic 5-fold CV" claim is false; saved `validation_ids.json` does not match a re-run. |
| F2 | Evaluation script iterates **all** CSVs with no held-out filter. | `src/metrics_calculation.py:234` (`iter_valid_molecules`) | Tables 1–3 likely include training molecules (leakage). |
| F3 | Δφ loss is linear `|Δφ̂−Δφ|/360`, not periodic. 359° vs 1° is penalised as 358° instead of 2°. A `circular_angle_loss` exists but is unused. | `src/utils/loss.py:177` | Inflates Δφ error, bad gradients near 0/360 (R2.6). |
| F4 | Phase 1 places each atom's azimuth relative to an **arbitrary x-axis** from `create_orthonormal_frame`, never anchored to already-placed atoms. The model predicts no torsion across a bond. | `src/reconstruction/reconstruction.py:688` (`reconstruct_from_center`), `src/utils/geometry.py:21` | Random torsions → out-of-plane aromatic H, compact polyester, broken PEG (R1.3). |
| F5 | Figures 4/5 use **Phase 1 only**; the multi-start + L-BFGS refinement described in Sec. 3.4 is never called. | `src/reconstruction/molecules.py:160` (`run`) | Figures do not show the method the paper describes. |
| F6 | Timing benchmark also runs Phase 1 only, and only GraphChem3D (no RDKit code in repo). | `src/reconstruction/reconstruct_polymer_time.py:78` | Fig. 6 excludes refinement cost; baselines not reproducible (R1.17). |
| F7 | `create_graph_data` rebuilds adjacency from **all** bonds and copies all coordinates for **every** bond query → O(B) per query × O(B) queries = O(B²). | `src/reconstruction/reconstruction.py:156` | The "B^1.98" scaling is an implementation artefact, not an algorithmic property. |
| F8 | Neighbour slot order ties broken by **atom index**; centre atom ties broken by index. | `src/utils/geometry.py:399`, `src/reconstruction/reconstruction.py:295` | Output depends on input atom ordering; –CH3 vs –CH2CH3 not distinguished (R1.12, R2.8). |
| F9 | Chirality feature is enabled in config/model but **never populated** (dataset never sets `data.chirality`) → always zeros. | `src/utils/model.py:172`, `src/utils/dataset.py` | README/paper claim a feature that does nothing. |
| F10 | 5 GAT layers but subgraph depth hard-coded to 1 hop (not passed from config). | `src/utils/dataset.py:376`, `src/train/train_model.py` | Layers 2–5 add no receptive field; R2.5 asks about deeper extraction. |
| F11 | DFT inputs: MV smearing on closed-shell molecules, `assume_isolated=None` (no dipole/isolated correction), no vdW. | `src/simulation/geom_relaxation_mass.py:175-186` | R2.2, R2.4. |
| F12 | Hygiene: `config.yaml` points at `B3YLP_Database` but data is in `Database_final/`; `src/train_model.py` duplicates `src/train/train_model.py`; all files show as modified only due to CRLF line endings. | repo | Fresh clone cannot run. |

### Further problems found during execution
| # | Problem | Where | Status |
|---|---------|-------|--------|
| F13 | Validation "θ MAE" logged during training actually used index 1 (= Δφ, unwrapped) and divided by bond count, not slot count. | `src/train/train_loop.py` (`validate_on_file`) | fixed: logs θ and wrapped Δφ per slot |
| F14 | Released `models/best_model.pt` was trained with hidden 384 / depth 10 / emb 16 / vocab 60 / batch 512 / w_g=1, but repo config + paper say 128 / 5 / 128 / w_g=2; the 60-element vocab file is lost, so the checkpoint cannot be reloaded with the released code. | `models/`, `config/config.yaml` | fixed going forward: checkpoints store vocab + arch; loader reads them. v1 checkpoint is retired. |
| F15 | Paper says 9,691 converged molecules; the CSVs contain 9,566 valid molecules (0 rejected by filters, 0 duplicate CIDs). | `Database_final/` | needs author explanation (WS1) |
| F16 | `metrics_calculation.py` reports Δφ error without wrapping either → Table 3 inflated near 0/360. | `src/metrics_calculation.py` | to fix in WS4 |
| F17 | Training always wrote `models/final_model.pt` regardless of `checkpoint_dir`. | `src/train/train_model.py` | fixed |
| F18 | Validation-ID exporters read columns `geometry_xyz`/`bonds_geom_valence` that do not exist → always exported 0 IDs. | `train_loop.py`, `train_model.py` | superseded by split file; exporter disabled when `split_file` is set |
| F19 | `use_chirality` was never passed from config to the model (always True), `elements_txt` pointed at a non-existent root file. | `train_model.py`, `reconstruction.py`, config | fixed |
| F20 | **Bond orientation never varies in training.** PubChem lists bonds with the lower atom id first and heavy atoms get the lowest ids, so endpoint A is always the heavier atom (100% of bonds). Reconstruction (v1 and v2) queries bonds in both orientations → half the queries are out of distribution. | `src/utils/dataset.py` | fixed: `data.random_orientation` swaps A/B with p=0.5 in training; ablation step `a2_orient` isolates the effect |
| F21 | `reconstruction.py` imports `imageio`, not a declared dependency → module fails to import in a clean env. | `pyproject.toml` | fixed (`uv add imageio`) |
| F22 | The per-molecule wrapper scripts (`reconstruct_*.py`) only add `src/` to `sys.path`, but `reconstruction.py` imports `src.utils…` → every wrapper crashed with "No module named 'src'". | `src/reconstruction/molecules.py` | fixed |
| F23 | PTFE builder left both terminal carbons with 3 bonds (diradical input graph). | `molecules.py` (`PTFE.create_topology`) | fixed: CF3 caps; all 7 example topologies now sanitize as neutral molecules in RDKit |
| F24 | Model loader merged checkpoint config **over** the repo config, so a flag missing from an older checkpoint silently took today's default. | `reconstruction.py` (`load_trained_model`) | fixed: checkpoint config used wholesale |
| F25 | **Direct evidence for F2:** the whole dataset has exactly 62,407 aromatic bonds, and v1 Table 1 reports C–C (1.5) with count 62,407 → Table 1 was computed over *all* molecules, training included. | v1 Table 1 | superseded by test-only `local_metrics.py` |
| F26 | `assume_isolated` and `nspin` were defined in the QE driver but never written to the input → no effect. | `geom_relaxation_mass.py` | documented; `QE_PROFILE=revision` writes them |
| F27 | 18 bonds carry PubChem order codes 6/7 (non-covalent/ionic); the dataset maps them silently to "single". 26 molecules (0.27%) contain metals, 98 metalloids/noble gases, 9,442 (98.7%) are purely organic (R2.4). | `Database_final/` | reported in `results/dataset/dataset_stats.json`; decide whether to drop those molecules |
| F28 | Models trained with the A/B swap under-predict single bonds to heavy terminal / 2nd-row atoms **on their own training set** (C–Cl 1.51 vs 1.77 Å, C–S 1.57 vs 1.80 Å; MAE ≈0.25 Å vs 0.003 Å for C–H). Independent of training length (same in 5- and 10-epoch, plateau and cosine runs) → **not** caused by F29 (first attribution was wrong). Cause: F33. | all swap-trained models | fixed by F33 (`model.distance_prior`) — verify in short runs |
| F29 | **LR schedule / model selection driven by per-file validation.** After every file (1/20 of the data) the loop validated on *that file's* val molecules and fed that loss to `ReduceLROnPlateau`, early stopping and `best_model.pt`. Losses from different molecule sets are not comparable → "plateaus" every few files → LR 1e-3 → ~0 by iteration 60 of 100; `best_model.pt` = iteration whose file happened to be easiest. Also `next_file()` cycling re-trained the last file at the start of each epoch. Combined with `num_epochs: 5` the models were badly under-trained. | `train_loop.py`, `config.yaml` | fixed: `training.validation_mode: epoch` (whole val fold once per epoch drives scheduler / early stopping / best checkpoint), explicit file positioning, `num_epochs` 60 + early stopping 8 epochs; `per_file` keeps v1 |
| F30 | Logged validation "Distance MAE" broadcast a (B,1) prediction against a (B,) target → B×B matrix: every prediction compared with every target in the batch (reported ≈0.20 Å; true 0.020 Å). Training loss unaffected. | `train_loop.py` (`validate_on_file`) | fixed |
| F31 | Torsion label is "dihedral to the *first* neighbour of A and of B", but when that neighbour is tied with graph-equivalent atoms (3 H of CH3, 2 H of CH2, …) the choice is arbitrary → 20.5% of torsion targets, **31% of single heavy-atom bonds** (val), are unlearnable noise. The (1−cos)/2 loss on them stays high and pulls the shared encoder away from θ / distance (train geometry loss *rises* while torsion falls). | `dataset.py`, `loss.py` | fixed: dataset returns dihedrals to all equivalent reference atoms (≤9); `loss.torsion_symmetric: true` takes the min (on a 5-epoch model: 0.29 → 0.19, i.e. ⅓ of the torsion loss was symmetry noise) |
| F32 | **Δφ handedness is not determined by a stereo-free graph.** At sp3 centres slot-1/2 Δφ is +120° or 240° depending on (i) the index order of graph-equivalent neighbours and (ii) *which* equivalent atom is the bond partner (the two C–H bonds of a CH2 see mirror-image arrangements) and (iii) real stereocentres (no stereo in the input). ~50% of slot-2 labels sit in each mode; models settle on one mode by chance (one 10-epoch run put endpoint B in the wrong mode: Δφ error 158°). The torsion sign (gauche+/−) has the same ambiguity. | `geometry.py`, `loss.py`, `reconstruct_v2.py` | `data.tie_order: azimuth` (tied neighbours ordered by azimuth; removes only a few % of flips), `loss.phi_mirror` (per-centre min over label / mirror image), torsion loss also min over ±τ; matching mirror-invariant restraints in `refine()` |
| F33 | Terminal-atom element identity is weak in the GNN node embedding: without the swap the model read the heavy atom from slot A (v1 never saw C-first queries: those give 1.26 Å for every halogen); with the swap it must read slot B too and rare elements collapse (Cl 1.48 > Br 1.41 > I 1.37 Å). | `model.py` | `model.distance_prior`: d = r(A) + r(B) + 0.5·tanh(correction), learnable per-element radius initialised from covalent radii, correction head zero-initialised and symmetrised over A/B order |
| F34 | `train_model.py` caught every exception and exited 0 → `run_matrix` marked crashed runs DONE. | `train_model.py` | fixed (exit 1 / 130) |
| F35 | **Root cause of F28/F33: coupled L2 weight decay under Adam.** `optim.Adam(weight_decay=0.002)` on *all* parameters. Adam normalises each parameter's step, so for an embedding row / radius whose data gradient is zero in most batches (rare elements) the decay term alone moves it toward 0 by ≈ lr per step. Evidence: with the distance prior, learned radii after 10 epochs H 0.31→0.22, Cl 1.02→0.61, **Br 1.20→0.09 Å** (data can only push them up); training-set C–Cl MAE 0.30 Å in train *and* eval mode, with correct targets. Explains why the 5-epoch v1-like model (LR collapsed early by F29) was best on C–Cl. | `train_model.py` | `training.optimizer: adamw` (decoupled decay, none on embeddings / radii / biases / norms); `adam` = v1 |
| F36 | **Saturated distance correction.** With the distance prior, d = r(A) + r(B) + 0.5·tanh(c). In rare contexts the head saturates at tanh = +1, where the gradient is ≈ 0, and never recovers: every azide/diazo N=N (true 1.15 Å) is predicted at exactly r_sum + 0.5 = 1.870 Å, also P–P, P–S, S–S (f_prior: 23 val bonds with |err| > 0.3 Å, 2.8 % of the distance MAE; m_uncertainty, a second seed: 147 bonds, Cl–H, N–N, N–O). Under gc3d_dg these wrong lengths become tight bounds. Found because the uncertainty head gives these bonds σ ≫ median (σ > 0.1 Å catches 145 of 147). | `model.py` | root cause is F37; `model.distance_correction: linear` alone makes it worse (below) |
| F37 | **Root cause of F36: BatchNorm after ReLU, in eval mode.** Channels that never fire in training have running variance ≈ 0 (down to 10⁻⁴⁵; 14–65 of 128 channels per layer < 10⁻³). An unusual input (HCl salts, azides, N-oxides) that fires one is multiplied by 1/√ε ≈ 300 per layer: activation max 1 → 3.6·10⁷ over 5 layers (hooks, `m_dist_linear`, cid 200155). With the bounded tanh head this shows as saturation at +0.5 Å; with an unbounded head as distances of −3·10⁵ Å (val distance MAE 262 Å, best epoch 1). | `model.py` | `model.norm: layer` (LayerNorm per atom, no running statistics); `batch` = old |
| F38 | **Δφ output can collapse onto its sigmoid boundary.** Δφ = 360·sigmoid(z); in `n_layernorm` (seed run) the Δφ head saturated at z → +∞ in epoch 1 (median prediction exactly 360°, val Δφ MAE 56.5° for all 10 epochs, mirror-invariant 90.7°) — no gradient, never recovers. Same kind of failure as F36 (saturated output). `n_layernorm_linear`, same architecture otherwise, trained normally. | `model.py` | not fixed (a periodic (cos, sin) Δφ output would remove the boundary). **Seen again 2026-12-09:** the clean rerun of the final config (`graphchem3d`, identical config and code to x_stereo_ln) collapsed twice (val Δφ 55.6° from epoch 1, mirror-invariant 91.7°, recon validity 0.62 vs 0.93); training differs from x_stereo_ln only by GPU floating-point noise (losses equal to 4 decimals for ~10 steps). So x_stereo_ln escaped the collapse by chance: of 4 LayerNorm runs, 3 collapsed (n_layernorm, graphchem3d ×2). The final config is not reliably trainable → fix before any ladder/CV rerun. Broken run kept in runs/graphchem3d_broken_20261209 |
| F39 | **Local metrics used basic edge types for every model.** `local_metrics.py` did not pass `edge_features` to the dataset, so `h_rich_edges` was evaluated with the wrong edge-type indices (its global/reconstruction numbers were fine: `MolGraph.use_rich_edges`). | `local_metrics.py` | fixed 2026-12-08; rerun h_rich_edges local metrics if it is reported |
| F40 | **2D-graph duplicates across splits (audit 2026-12-08).** The CID split is clean (no CID in two splits), but 97 2D graphs occur under more than one CID (222 molecules). 26 of 957 test molecules share a 2D graph with a molecule in the fold-1 training set; 21 have the same stereo, 18 are the same structure within 0.06 Å RMSD (PH3, NH3, H2S, HF, HCl, CH4, H2, fluorobenzene, DOPA, aspartate, …). 28 of 1,722 val molecules likewise. Effect on test (x_stereo_ln, linear v2): excluding the 26, v2 RMSD median 1.42→1.45, valid 0.931→0.933, paired v2−ETKDG +0.43→+0.44 Å (CI 0.36…0.52); distance MAE 0.00595→0.00597. Conclusions unchanged; ETKDG gains slightly too. Also: vocabulary scans all CSVs (element symbols only; Li, Zn occur only in test, Ga only in val → untrained embeddings, no label information). | `splits/`, `src/analysis/leakage_audit.py` | report both; list in `splits/test_duplicates_of_train_fold1.csv`; for the paper: dedupe by InChIKey in a future split or report the duplicate-free test subset as a sensitivity check |
| F41 | **`run_matrix` ladder inherited the final model from config.yaml (found 2026-12-09, before any rerun).** Every run was config.yaml + overrides, and the old-behaviour dict did not switch off `model.norm`, `model.distance_correction`, `data.stereo_input`, `model.use_chirality`. Once config.yaml became x_stereo_ln (2026-12-08), re-running the ladder would have given every rung stereo + LayerNorm and `v1_exact` would not have reproduced v1. Existing runs are unaffected (trained before the config change; checked: each old run's config equals the new definition on every ladder key). Also `--only <variant>` skipped the base-run merge. | `src/experiments/run_matrix.py` | rewritten: every ladder run states all switches explicitly (`ORIGINAL` + cumulative `STEPS`); the last step equals config.yaml (checked); `--dry-run` writes nothing |
| F42 | **Stereocentre handedness is not kept by the refinement (found 2026-12-09).** With stereo input the loss is strict at known stereocentres and mirror-forgiving elsewhere (F32), and placement uses those predictions. But `refine` applies the mirror-invariant azimuth restraint (|τ| vs |τ̂|) to *every* azimuth, stereocentres included, and has no chirality term, so it can flip a stereocentre without penalty. Plausible cause of stereo-correct 0.92 (GraphChem3D) vs 1.00 (ETKDG) on test. | `src/reconstruction/pipeline.py` `refine` | **fixed: `stereo_strict`, default on everywhere (user decision 2026-12-09): `refine()`, `reconstruct()`, `reconstruct_dg()`, `global_eval`; it acts only at known stereocentres, so stereo-free results are unchanged. Old behaviour: `stereo_strict=False` / `--no-stereo-strict`. DG pipeline: neutral on val (stereo already right from the ETKDG embedding).** Signed azimuth restraint alone: 107 → 110 of 123 molecules fully stereo-correct (placement was right; refinement still inverted ring centres). Plus a chirality term (signed volume of 3 neighbours, margin 0.5 Å³; all 353 DFT centres have s·V ≥ 1.55 Å³; gradient checked): **122/123** (ETKDG 122/122), mean 0.940 → 0.996; paired RMSD +0.005 Å (CI −0.011 to +0.022), validity +0.007, time unchanged (300 fold-1 val molecules, x_stereo_ln, `results/stereo_strict/val/`). Remaining failure (CID 175712): two ring centres already inverted by placement. |

---

## 1b. Changes to the plan during execution (log)

- **No git commits are being made** (none requested). Consequently the CRLF normalisation is deferred; all edits
  preserve CRLF so the diff stays readable with `git diff --ignore-cr-at-eol`.
- **Canonical ordering without RDKit:** implemented as capped Weisfeiler–Lehman colour refinement
  (`geometry.canonical_ranks`, 3 rounds, linear time) instead of RDKit `CanonicalRankAtoms`, which is global and
  O(N log N)-plus on 10⁵-atom polymers. Flag `data.canonical_neighbor_order`.
- **Chirality:** the data has no stereo annotations, so it cannot be derived from the graph. Decision: disable
  (`model.use_chirality: false`) and drop the claim; stereo handling becomes a stated limitation (R2.8).
- **Torsion head:** implemented (decision taken as recommended; `model.use_torsion`, `loss.torsion_weight`).
  Target = dihedral a0–A–B–b0 with a0/b0 the first canonical neighbours; predicted as (cos, sin).
- **Reconstruction rewrite instead of patching:** the model never reads coordinates (inputs are elements, bond
  types and a constant chirality scalar), so all bond predictions can be computed **once, batched**, before
  placement. New module `src/reconstruction/reconstruct_v2.py`; v1 functions kept for reproducing v1.
- **Ablation restart:** the first ladder was stopped after `a_v1_like` when F20 was found; `a_v1_like` (no swap,
  = v1) is kept, all later steps were retrained with the swap. New step `a2_orient` = v1 + swap only.
- **Evaluation design:** local metrics reuse the training dataset class (`split='test'`) so targets are built by
  the identical code path; dataset items now carry `cid`, endpoint and slot-neighbour ids for labelling.
- **Multi-start averaging dropped from v2 default:** averaging two aligned reconstructions atom-wise is not
  guaranteed to give a valid structure; with anchored torsions both starts agree up to optimiser noise
  (order-permutation RMSD 0.002 Å on aspirin). Kept available in the v1 path.
- **Validity reference lengths are data-driven:** median/p01/p99 per (element pair, order) from the non-test DFT
  geometries (`src/evaluation/bond_reference.py` → `splits/bond_reference.json`); covalent radii only as fallback.
- **ETKDG fallback:** on embedding failure, retry with `useRandomCoords=True` (RDKit's documented setting for large
  molecules); both attempts timed. Without it ETKDG fails on PTFE at 250 bonds.
- **v2 with non-swap models** (`a_v1_like`, v1) queries distances only in the training orientation (heavier atom
  first). Direct evidence of F20: `a_v1_like` predicts C–H = 1.091 Å with C first but 1.417 Å with H first.
- **Benchmark timing must not overlap training** (CPU contention inflated a smoke timing ~40×); WS5 runs after WS2.
- **First qualitative result (aspirin, v1-faithful model):** v1 path breaks the ring (3.39 Å ring bond) and fails
  connectivity; v2 full pipeline passes all validity checks with the *same* model weights.
- **WS6 implemented as a settings profile:** `QE_PROFILE=v1` reproduces v1 inputs; `QE_PROFILE=revision` = fixed
  occupations, `assume_isolated='mt'`, `vdw_corr='dft-d3'`, cubic box ≥ 2×extent+4 Å. Pilot = 151 test molecules
  (80 polar, 31 large-flexible — all the test split has —, 40 other) in `pilot_dft/`, started from the v1 PBE
  geometries so differences isolate the settings. Running it needs `pw.x` on the HPC (not available here).
- **R2.5 implemented as an ablation** (`h_rich_edges`): RDKit conjugation + ring flags combined with bond order
  into 16 edge types; cached per CID in the dataset; v2 inference builds identical edge types.
- **MMFF minimiser failures** (RDKit line-search invariant on degenerate geometries) are recorded as NaN rather
  than aborting an evaluation.
- **First validation numbers (a_v1_like, fold-1 val):** distance (heavy) MAE 0.029 Å, θ 3.9°, Δφ 24.6° — but
  2.3° when the reference bond is rigid vs 39.6° when rotatable: the Δφ error is the torsion problem.
- **Experiment runner:** `src/experiments/run_matrix.py` (ablation ladder a→g on fold 1, CV, plateau sets); each
  run in `runs/<name>/` with its exact config. Full training run ≈ minutes on the RTX 5090, so all ablations
  and 5-fold CV are affordable.
- **Environment:** `uv` installed; `rdkit` added to dependencies. `xtb` and `pw.x` are **not** installed →
  energies use RDKit MMFF; xTB optional. WS6 DFT runs must happen on the HPC cluster (code + pilot script only here).
- **Validity thresholds calibrated on DFT references (CV fold 0, not used for selection):** the first clash rule
  ("vdW sum − 0.6 Å") flagged 19% of the *DFT reference* molecules as clashing → replaced by d < 0.55·(vdW sum)
  for pairs ≥ 4 bonds apart (flags 0.25% of references). Fragments are compared with the graph's own component
  count (salts are multi-fragment by design). Added `planarity_ok` (aromatic-substituent deviation < 0.40 Å; flags
  0.8% of references) to `valid_all`, because the tuner otherwise picked a non-planar setting.
- **Refinement destroyed aromatic planarity** (median substituent deviation 0.97 Å with bonds+angles only: angles
  alone don't fix out-of-plane bending). Added **Δφ azimuth restraints** to `refine()`: consecutive-slot Δφ is
  converted to a dihedral target using the verified identity Δφᵢ = −dihedral(nᵢ, C, R, nᵢ₋₁). Deviation → 0.086 Å.
- **Refinement weights are tuned on val** (`src/experiments/tune_refine.py`, 150 fold-1 val molecules; criterion
  valid_all, then median RMSD). a_v1_like, first grid: best w_angle 1.0, w_azimuth 0.1 → valid_all 0.74,
  connectivity 0.96, clash-free 1.00, planar 0.91, bond_ok 0.79, RMSD 1.35 Å.
- **Bond outliers are created by refinement, not by the model:** only 25/5,946 *predicted* lengths fall outside the
  reference range, vs 113 after refinement (mostly C–C ring bonds). The relative-squared bond term was ~6× weaker
  than the angle term, so ring-closure strain went into stretching bonds → added `w_bond` to `refine()` and to the
  tuning grid.
- **w_bond tuned (a_v1_like, 150 val molecules):** w_bond 10, w_angle 1.0, w_azimuth 0.1 → valid_all 0.79 (was
  0.73), bond_ok 0.86, connectivity 0.98, planar 0.91, RMSD 1.36 Å. bond_ok saturates at ≈0.867 even at w_bond 30,
  matching the molecules whose *predicted* lengths are already out of range → the remaining outliers are model
  error, not refinement. These are now the `refine()` defaults; differences between neighbouring settings
  (≈±0.035 s.e. at n=150) are not over-interpreted. Torsion models are re-tuned for w_torsion/w_azimuth
  (`tune_refine.py --grid`). Grids/results: `results/tune_refine/<run>/`.
- **d_torsion tuning (5-epoch model) exposed F28–F30:** valid_all only 0.54 and bond_ok 0.61, the torsion term
  made every score worse. Diagnosis chain: predicted (not refined) C–S / C–Cl lengths are 0.25 Å short → the
  error is the same on *training* molecules → under-fitting, not generalisation → LR had collapsed to ~0 because
  the plateau scheduler was stepped on per-file validation losses (F29). The logged val "Distance MAE" was also
  wrong (F30), which is why this was not visible in the training logs.
- **Training regime changed (all models are retrained):** `validation_mode: epoch`, `num_epochs: 60` (cap) with
  early stopping after 8 epochs without improvement on the whole val fold; plateau scheduler unchanged
  (×0.7 after 2 epochs) but now per epoch. The 5-epoch runs are archived in `runs_5ep/` and their evaluations in
  `results/5ep/` (kept as the record of the v1 training regime, not used for model selection).
- **Refinement weights must be re-tuned on the retrained models** (the 5-epoch tuning in `results/5ep/tune_refine/`
  is superseded; `refine()` defaults w_bond 10 / w_angle 1.0 / w_azimuth 0.1 stay until re-tuned).
- **Short regime tests (user asked: test with small epochs first; `--set short`, `runs_short/`, 10 epochs,
  d_torsion settings).** 60-epoch "epoch+plateau" run early-stopped at epoch 10; at LR 1e-3 neither train nor val
  improves after epoch 2. With cosine decay to 1e-5, θ MAE got *worse* (3.7° → 5.4°) while the torsion loss fell:
  a loss trade-off on the *training* set, not overfitting → F31. The 5-epoch v1 models looked better only because
  the F29 LR collapse froze training early. Next: compare no-torsion / torsion weight 0.1 / symmetric torsion,
  all with cosine-10, using `src/experiments/quick_check.py` (val-fold local metrics, train+val C–Cl/C–S MAE,
  reconstruction validity on 100 val molecules). Full retrains wait for this.
- **Short-test round 1 results** (`results/quick_check/`): torsion at weight 1 degrades θ / distance as training
  continues; without torsion or at weight 0.1, cosine-10 training improves steadily (θ 3.19° → 2.86°, dist MAE
  0.031 → 0.022 Å). The "symmetric torsion" run exposed F32 (B-side Δφ in the wrong mirror mode). The C–Cl/C–S
  error is the same in every swap-trained model regardless of regime → F28 re-attributed to F33.
- **Round 2 (running):** `s2_prior_notors` (prior only), `s2_all_notors` (prior + F32 symmetry handling),
  `s2_all_t1` / `s2_all_t01` (+ symmetric/mirror torsion at weight 1 / 0.1). Mirror-invariant Δφ MAE is now
  reported by `quick_check` so mirror-trained and label-trained models are compared fairly.
- **Round 2 results** (`results/quick_check/short_round2.csv`): mirror-invariant Δφ loss cuts the
  mirror-invariant slot Δφ MAE from 18–23° to **6.3°** (θ 2.48°); torsion w=1 still hurts (w=0.1 neutral). The
  distance prior did **not** fix C–Cl (0.30 Å) — learned radii had collapsed toward 0 → F35. Round 3 (AdamW)
  running: `s3_all_notors`, `s3_all_t01`, `s3_sym_noprior_notors` (is the prior still needed with AdamW?).
- **Round 3 results (AdamW, F35 fix; `results/quick_check/short_round3.csv`, same 100–120 val molecules):**
  `s3_all_notors` vs the best earlier model (a_v1_like, 5 ep): distance MAE 0.017 → **0.007 Å**, C–Cl 0.079 →
  **0.010 Å**, slot θ 2.57° → **2.01°**, mirror-invariant Δφ 18.4° → **2.9°**, recon valid 0.79 → 0.82, bond_ok
  0.85 → 0.94; median RMSD unchanged (~1.3 Å: dominated by rotatable-bond torsions, not local error). Learned radii
  stay physical (Cl 1.00, Br 1.17 Å). Without the distance prior one model predicted 0.000 Å for an N=N bond →
  prior kept as default; `bond_length()` now falls back to the covalent sum for predictions < 0.5 Å and records
  `n_fallback_bonds`. Training converges within the 10-epoch cosine schedule.
- **Refinement re-tuned on the new models** (`results/tune_refine/s3_*`): best for both w_angle 1.0, w_azimuth 0.1,
  **w_torsion 0** (torsion restraints *lower* validity: 0.83 → 0.65–0.69). Predicted torsions about rotatable
  bonds are weakly determined by the graph; using them as restraints adds conflicts. `refine()` default
  w_torsion → 0 (still available as an option). Torsion head model vs none at that setting: 0.833 vs 0.787 valid
  (within ±0.035 noise at n=150).
- **New defaults in `config.yaml`:** AdamW, cosine-10, epoch validation, distance prior, tie_order azimuth,
  phi_mirror, symmetric torsion (weight 0.1). Ablation ladder rebuilt: `v1_exact` (reproduces v1 training) then
  a_train → b_orient → c_wrapped → d_canonical → e_mirror → f_prior → g_torsion, each adding one change, plus
  variants on the base rung (cosine Δφ, rich edges, depth 2/3). The 5-epoch / short runs are kept in `runs_5ep/`,
  `runs_short/` as the record of how these choices were made (on val only).
- **Ladder results on val (2026-12-05; 300 val molecules for reconstruction, `results/global/val/<run>/`,
  `results/quick_check/ladder_val.csv`).** v2 full pipeline, heavy-atom RMSD median / valid fraction:
  v1_exact 1.45 / 0.68, a_train 1.41 / 0.78, b_orient 1.37 / 0.83, c_wrapped 1.39 / 0.84, d_canonical 1.36 / 0.83,
  e_mirror 1.43 / 0.53, f_prior 1.36 / 0.88, g_torsion 1.45 / 0.89 (ETKDG 1.28 / 0.92, ETKDG+MMFF 1.23 / 0.95;
  v1 Phase-1 pipeline ≈2.2 Å on every rung). Mirror-invariant Δφ MAE drops 19–22° → 2.7–2.8° at e_mirror;
  C–Cl val MAE 0.059 → 0.011 Å. e_mirror alone lowers validity (0.53; planarity 0.61) — the prior restores it;
  to be explained before it is reported.
- **BASE_RUN = f_prior (not g_torsion).** Paired per-molecule comparison on the same 300 val molecules:
  g_torsion − f_prior mean heavy RMSD +0.10 Å (bootstrap 95% CI +0.02 … +0.18), g better on 44%; validity equal
  within noise. `model.use_torsion` default → false; the torsion rung stays in the ablation as a negative result.
  Variants, plateau set and CV now start from f_prior.
- **Variants on f_prior (val, 2026-12-05; `results/quick_check/variants_val.csv`).** Paired mean heavy-RMSD
  change vs f_prior (bootstrap 95% CI, n=300) / valid fraction: v_cosine_phi +0.005 (−0.02 … +0.03) / 0.84,
  h_rich_edges −0.003 (−0.03 … +0.03) / 0.86, i_depth2 −0.012 (−0.06 … +0.03) / 0.88, j_depth3 −0.016
  (−0.06 … +0.02) / 0.87 (f_prior 0.88). Rich edges and depth 2/3 lower the local mirror-invariant Δφ MAE
  (2.82° → 2.47–2.54°) and θ slightly, but none changes reconstruction beyond noise. BASE_RUN stays f_prior
  (simplest, cheapest). Reported as: richer bond typing / larger receptive field improve local angles only.
- **Bug fixed before CV evaluation (2026-12-06):** `global_eval.py --split val` defaulted to fold 1 regardless of
  the checkpoint, so CV models of folds 0/2/3/4 would have been scored on their own training molecules. Now the
  val fold is read from the checkpoint's `data.current_fold`; a mismatching `--fold` is refused. All earlier val
  results used fold-1 models and are unaffected.
- **Plateau set (R1.14, val fold 1, 2026-12-06; `results/quick_check/plateau_val.csv`).** Local errors are flat
  across capacity and data size: distance MAE 0.006–0.008 Å, slot θ 1.99–2.03°, mirror-invariant Δφ 2.76–2.91°
  for hidden 64/128/256 and 25/50/100 % of training molecules. Reconstruction RMSD median 1.36–1.43 Å. The
  plateau is therefore neither capacity- nor data-limited at this scale; the remaining reconstruction error is
  dominated by torsional freedom not determined by the graph (cf. ETKDG). p_hidden256 has low validity (0.53).
- **Run-to-run noise:** cv_f_prior_fold1 repeats f_prior's config/fold: paired mean RMSD difference 0.000
  (95% CI −0.03 … +0.03), valid 0.86 vs 0.88 → differences of this size between rungs are noise.
- **5-fold CV of f_prior (each model on its own val fold, 300 molecules each), mean ± sd:** v2 full heavy RMSD
  median 1.36 ± 0.05 Å (mean 1.67 ± 0.09), valid 0.83 ± 0.02, planarity 0.88 ± 0.02, connectivity 0.96 ± 0.01,
  clash-free 0.99 ± 0.01. ETKDG 1.18 ± 0.06 / valid 0.91 ± 0.02; ETKDG+MMFF 1.17 ± 0.05 / 0.94 ± 0.02. GC3D is
  0.12–0.23 Å behind ETKDG on every fold; it is better on connectivity and clashes, worse on aromatic planarity.
- **Low-validity models (e_mirror 0.53, p_hidden256 0.53) fail on aromatic planarity** (planar 0.61 / 0.59,
  median substituent out-of-plane deviation 0.49 / 0.53 Å vs 0.15 for f_prior). Planarity is also the main
  validity gap to ETKDG for every model → candidate fix: an aromatic-ring planarity restraint in `refine()`
  (the graph marks aromatic bonds); not implemented yet.
- **Test evaluation with the current pipeline (user decision, 2026-12-06):** final model f_prior (chosen on val
  fold 1) and v1_exact, all 957 test molecules, ETKDG / ETKDG+MMFF on the same molecules. No planarity restraint.
- **Planarity restraint (`refine(w_planar)`, method `gc3d_v2_planar`, val fold 1, f_prior, n=300; tuning stopped
  by user after 4 of 6 weights; log `results/tune_refine/f_prior_planar.log`).** w=0: valid 0.883, planar 0.903,
  RMSD 1.379; w=0.1: valid 0.880, planar 0.917, median substituent deviation 0.156 → 0.010 Å, but connectivity
  0.973 → 0.943, RMSD 1.401; w≥0.3 breaks structures. Flattens near-flat rings, does not fix the failures
  (rings folded in placement). Default stays w_planar = 0; not used for test. Possible follow-up: last round only.
- **TEST (once, 2026-12-06; 957 molecules; `results/{local,global}/test/{f_prior,v1_exact}/`).** f_prior v2 full:
  heavy RMSD median 1.41 Å (mean 1.73), valid 0.84, connectivity 0.97, clash-free 0.98, planar 0.87, 0.30 s/mol.
  v1_exact v2 full: 1.48 / 0.60. v1 pipeline (Phase 1): 2.18–2.28 Å, valid ≤ 0.08. ETKDG 1.21 / 0.89 (0.005 s);
  ETKDG+MMFF 1.20 / 0.93 (0.010 s). Local (f_prior): distance MAE 0.0066 Å (heavy 0.010), θ 2.13° (heavy 3.17°).
  Test agrees with val/CV. Note: local_metrics' Δφ is label-based (37.7°), not mirror-invariant — add the
  mirror-invariant Δφ to local_metrics before quoting Δφ.
- **Test, mirror-invariant Δφ (f_prior, `local_metrics` now reports `dphi_*_mirror_inv`):** 2.96° all / 3.02°
  heavy (label-based: 37.7° / 24.0°). Matches val (2.8°).
- **Evaluation metrics beyond RMSD (2026-12-06, `src/evaluation/structure_geometry.py`).** RMSD to one DFT
  conformer mostly measures torsions the graph does not determine. Every method's final structure is now also
  scored on: bond-length and bond-angle errors vs DFT; rigid-fragment RMSD (cut at RDKit rotatable bonds, each
  rigid core ≥ 3 heavy atoms + attached atoms superimposed separately; graph-determined); dRMSD (alignment-free);
  TFD (RDKit torsion fingerprint deviation; not graph-determined); RMSD by rotatable-bond count [R2.5].
  Fragment RMSD and dRMSD take the minimum over graph automorphisms, like heavy_rmsd. Sanity test: other
  conformer → fragment RMSD 0.03 Å, TFD 0.37; 0.3 Å noise → fragment RMSD 0.32 Å, TFD 0.12.
- **TEST, final-structure geometry (f_prior, 957 molecules, `results/structure/test/f_prior/`).**
  Bond MAE all / heavy (Å): GC3D 0.0072 / 0.0110, ETKDG 0.0229 / 0.0292, ETKDG+MMFF 0.0084 / 0.0115.
  Bond-angle MAE all / heavy: GC3D 1.84° / 2.51°, ETKDG 3.08° / 3.41°, ETKDG+MMFF 1.50° / 1.71°.
  Rigid-fragment RMSD median (mean): GC3D 0.113 (0.296) Å, ETKDG 0.093 (0.264), ETKDG+MMFF 0.058 (0.241).
  dRMSD median: 0.76 / 0.57 / 0.55 Å. TFD median: 0.30 / 0.26 / 0.23.
  By rotatable bonds (n = 70 / 211 / 322 / 354 for 0 / 1–2 / 3–5 / >5), heavy RMSD median GC3D vs ETKDG:
  0.13 vs 0.10, 0.91 vs 0.74, 1.29 vs 1.14, 2.11 vs 1.64 Å; validity GC3D vs ETKDG: 0.79 vs 0.89, 0.85 vs 0.95,
  0.84 vs 0.92, 0.86 vs 0.83. Reading: GC3D's bond lengths are the most accurate of the three (3× better than
  ETKDG, slightly better than MMFF); its bond angles beat ETKDG but not MMFF; its rigid fragments are slightly
  worse than ETKDG's (heavier tail, consistent with the planarity failures) — so the gap is not only torsions;
  and the RMSD gap grows with flexibility.
- **Added method `gc3d_v2_mmff` (2026-12-06, user request):** gc3d_v2_full followed by the same MMFF94
  optimisation as etkdg_mmff (maxIters 2000). Defined after the main test run was seen → reported as an
  additional method, not as the selected pipeline. No parameters tuned.
- **GC3D + MMFF on test (additional method):** heavy RMSD median 1.23 Å (mean 1.58), valid 0.96 (best of all
  methods; ETKDG+MMFF 0.93), connectivity 0.99, fragment RMSD 0.058 Å (= ETKDG+MMFF), bond MAE 0.0088 Å.
- **Reviewers and ETKDG:** R1 (summary, point 3, point 17) frames the paper's claim as scaling better than
  ETKDG / ETKDG+MMFF and asks for same-molecule timing *with* structure quality and post-processing cost;
  R2 point 7 asks for global heavy-atom RMSD vs RDKit ETKDG and ETKDG+MMFF and about ring-closure distortions.
- **Reconstruction redesign (user request, 2026-12-06), selected on val only; the paper must state that
  reconstruction was revised after a first test evaluation.**
  * Option 1 — `reconstruct_v2.reconstruct_dg`: ETKDGv3 embedding with a bounds matrix whose 1-2 and 1-3
    entries are GraphChem3D's (bond length ± tol12; law of cosines from predicted bonds + angle ± tol13), then
    optionally the v2 refinement. Tuned by `src/experiments/tune_dg.py` → `results/tune_dg/<run>/`.
  * Option 2 — binned torsion head, **72 bins of 5°** (user request; first 12-bin run stopped before
    finishing), centred on −180 + 5k; `model.torsion_detach: true` so the head cannot change the geometry
    predictions. Loss `loss.torsion_bin_loss: soft_ce`: −log Σ_k p_k w_k / log K with a cosine (von Mises)
    kernel w_k = max_alt exp(κ(cos(c_k − τ_alt) − 1)), κ = 1/σ², σ = `loss.torsion_bin_sigma` = 10°, over
    all equivalent-atom dihedrals and their mirrors (a 5° miss costs 0.03, 30° 0.9, 180° 5.3). A pure
    expected-cosine loss (`expected_cos`, Σ p_k(1−cos)/2) is linear in p and collapses to one bin at the
    circular mean of the answers — the regression head's failure — so it is trained only as an ablation
    (`k_torsion_bins_cos`, user request). Used in refine as a multimodal torsion potential
    `w_tdist`·Σ −log Σ_k p_k exp(κ(cos(τ−c_k)−1)), κ defaulting to 1/(bin width)².
- **Option 1 tuning (val fold 1, f_prior, n=300; `results/tune_dg/f_prior/`).** Best: tol12 0.005 Å, tol13 0.1 Å,
  + v2 refine → heavy RMSD median 1.25 (mean 1.35), valid 0.89, connectivity 0.99, planar 0.90; without refine
  1.26 / valid 0.89 / connectivity 0.92 / planar 0.99. References on the same molecules: gc3d_v2_full 1.37 / 0.89 /
  planar 0.91; ETKDG 1.28 / 0.92 / planar 1.00. → DG fixes the global shape; our refine fixes bonds but un-flattens
  rings. ~3% of molecules (multi-fragment salts) fall back to RDKit's own bounds (RDKit ignores a user bounds
  matrix for them). Next: sweep w_planar (now from flat DG starts) and w_azimuth in refine after DG.
- **Option 2 trained (k_torsion_bins, k_torsion_bins_cos; 10 epochs each). Torsion heads on 6,567 val bonds:**
  soft cosine-kernel CE — top bin within 15° of a correct answer 0.75, mean probability within 15° 0.69,
  normalised entropy 0.31 (multimodal, roughly calibrated); expected-cosine ablation — 0.31 / 0.31 / entropy
  0.005 (collapsed to one bin per bond, as predicted). Expected-cosine is reported as the ablation only.
- **Option 1 refine sweep (val, n=300; `results/tune_dg/f_prior_planar/`).** DG + refine with w_planar 0.1,
  w_azimuth 0.1: valid 0.923 (ETKDG 0.920 on the same molecules), connectivity 0.99, clash-free 0.997, planar
  0.94, heavy RMSD median 1.27 (mean 1.35). Lowering w_azimuth makes planarity worse (the azimuth restraints keep
  substituents in plane). Larger w_planar does not help further: all 16 remaining planarity failures (of 297)
  are rings RDKit perceives as aromatic but the input graph writes in Kekulé form (furan, pyrrole, pyridone…),
  so the 1.5-order-based restraint never saw them. Fix: aromatic bonds for the planarity term now come from
  RDKit aromaticity perception on the input graph (`_aromatic_bond_set`; graph only, no coordinates).
- **Option 1 final (val fold 1, f_prior, n=300; `results/tune_dg/f_prior_planar2/`), with perceived aromaticity:**
  DG (tol12 0.005, tol13 0.1) + refine (w_planar 0.1, w_azimuth 0.1): valid **0.980**, connectivity 0.987, planar
  0.997, clash-free 0.993, heavy RMSD median 1.245 (mean 1.346), fragment RMSD 0.088, TFD 0.226. Same molecules:
  ETKDG 0.920 / 0.960 / 0.997 / 0.967 / 1.279 (1.381) / 0.097 / 0.230; gc3d_v2_full 0.877 / … / 1.372 (1.583).
  Other w_planar ∈ {0.1, 0.3, 1} × w_azimuth ∈ {0.1, 0.2, 0.3} within noise (valid 0.977–0.980, RMSD 1.22–1.24);
  simplest kept. Now the defaults of `reconstruct_dg`; evaluation method `gc3d_dg` (global_eval,
  `--gc3d-dg` in structure_geometry).
- **Option 2 in reconstruction is a negative result (val; `results/tune_dg/k_torsion_bins/`).** On top of Option 1
  with the k_torsion_bins model, w_tdist 0 / 0.03 / 0.1 / 0.3 / 1: valid 0.960 → 0.957 → 0.940 → 0.937 → 0.927,
  RMSD median 1.30 → 1.33–1.35, TFD 0.236 → 0.277. Convention check on DFT geometries: the predicted distributions
  put 0.50 of their mass within 15° of the DFT dihedral as measured in refine (0.51 on the mirror) → no
  sign/reference bug; the learned torsion preferences are not better than ETKDG's knowledge-based ones and only
  add conflicting restraints. Keep the binned head as a result about torsion *uncertainty* (accuracy 0.75 vs
  0.31 for the expected-cosine ablation), not as part of the pipeline. (The k_torsion_bins backbone, retrained,
  is itself ~0.05 Å worse than f_prior in DG+refine: 1.295 vs 1.245.)
- **TEST, final pipeline gc3d_dg (f_prior; single post-revision test run, user-approved 2026-12-06; 957/957 ok;
  `results/global/test/f_prior_gc3d_dg/`, `results/structure/test/f_prior_gc3d_dg/`).** Heavy RMSD median 1.237
  (mean 1.339), valid 0.969, connectivity 0.982, clash-free 0.996, planar 1.000, MMFF ΔE(200 steps) median 0.56,
  0.12 s/molecule. Same molecules: ETKDG 1.206 (1.321) / 0.891; ETKDG+MMFF 1.203 (1.310) / 0.931; gc3d_v2_full
  1.406 (1.732) / 0.844; gc3d_v2_mmff 1.232 (1.583) / 0.964. Paired heavy RMSD gc3d_dg − X (bootstrap 95% CI):
  ETKDG +0.018 (−0.001 … +0.037), ETKDG+MMFF +0.029 (+0.005 … +0.053), gc3d_v2_full −0.393 (−0.478 … −0.314).
  Local geometry of final structures: bond MAE 0.0066 / heavy 0.0101 Å (ETKDG 0.0229, ETKDG+MMFF 0.0084), angle
  MAE 1.70° / 2.27° (ETKDG 3.08°, ETKDG+MMFF 1.50°), fragment RMSD median 0.068 Å (ETKDG 0.092, ETKDG+MMFF 0.058),
  dRMSD 0.61, TFD 0.254 (ETKDG 0.257). By rotatable bonds (0 / 1–2 / 3–5 / >5) RMSD median 0.065 / 0.755 /
  1.198 / 1.674 and valid 0.93 / 0.99 / 0.98 / 0.95 (ETKDG 0.099 / 0.741 / 1.141 / 1.635; valid 0.89 / 0.95 /
  0.92 / 0.83). Val → test consistent (val: valid 0.98, RMSD 1.245).
- **Speed work (2026-12-06).** gc3d_v2 time is ~99% refinement (median predict 5 ms, place 1 ms, refine
  290 ms; ~550 energy evaluations per molecule at ~0.47 ms each, half of the rounds stopped at maxiter).
  `refine(backend="numpy")` (now default) computes the same energy with vectorised analytic gradients
  (`_make_fg_np`, `_dihedral_np`; Blondel–Karplus dihedral gradients); matches torch autograd to ~1e-10
  (energy and gradient, 25 val molecules, all terms incl. planarity and mirror restraints). On 147 val
  molecules (DG starts): identical validity / planarity / connectivity / RMSD, refine median 121 → 46 ms.
  The torch path is kept as `backend="torch"` and is used automatically when w_tdist > 0.
- **Chunk assembly (user idea, 2026-12-06; `src/reconstruction/chunks.py`).** Cut at RDKit rotatable bonds
  except joints where the two query directions disagree (bond length > 2 % or angle > 5°); build each chunk
  + one-atom shell with GraphChem3D-bounded ETKDG; attach outward from the largest chunk, most confident
  joints first, rotation about each joint from staggered / planar candidates by clash score (optionally a
  torsion distribution); short global refine. Salts / multi-fragment graphs fall back to reconstruct_dg.
- **Chunk assembly on val (150 molecules, f_prior; `results/cmp_chunks_val.csv`).** chunks: valid 0.960,
  planar 1.00, connectivity 0.98, RMSD median 1.395 (mean 1.564), fragment RMSD 0.107, TFD 0.294, 64 ms;
  10°-scan variant 0.947 / 1.420 / TFD 0.305. Same molecules: gc3d_dg 0.967 / 1.156 (1.299) / 0.119 / TFD 0.209 /
  71 ms; ETKDG 0.947 / 1.164 / TFD 0.208 / 4 ms. Paired RMSD chunks − gc3d_dg +0.27 Å (chunks better on 35 %).
  Rigid parts and validity are as good, but choosing joint rotations by clash score is clearly worse than
  ETKDG's torsion knowledge (TFD 0.29 vs 0.21), and at these sizes it is not faster. Not adopted; kept as
  code (possible use for polymers with repeated chunks). 5/150 fell back to DG (multi-fragment).
- **Refine iterations (DG starts, val 147):** rounds 2 × maxiter 50 = same validity 0.986 / RMSD as 3 × 300,
  refine 49 → 25 ms median; 1 round loses validity (0.90; clash list rebuilt only between rounds).
- **ETKDG start + NN refine (user idea; `reconstruct_dg(gc3d_bounds=False)`; val 150, `results/cmp_etkdg_start_val.csv`).**
  Fast refine (2×50): valid 0.960, planar 1.00, RMSD median 1.21 (mean 1.34), bond MAE 0.0062 Å, angle 1.75°,
  fragment RMSD 0.101, TFD 0.199, 34 ms. Same molecules: gc3d_dg 0.967 / 1.15 (1.32) / 0.0061 / 1.73° / 0.107 /
  0.215 / 62 ms (fast refine 36 ms, same quality); ETKDG 0.947 / 1.16 (1.33) / 0.0220 / 3.01° / 4 ms; ETKDG+MMFF
  0.967 / 1.18 (1.32) / 0.0079 / 1.43° / fragment 0.086 / TFD 0.189 / 9 ms. → The GraphChem3D bounds in the
  embedding are not what makes gc3d_dg good; the learned refinement is. Simplest description: "ETKDG +
  learned force field". ETKDG+MMFF stays better on angles / rigid fragments / TFD; GC3D wins on bond lengths.
- **Ensemble evaluation (item 3): `src/evaluation/ensemble_eval.py`** (+ `reconstruct_v2.dg_ensemble`): k structures
  per method → best-of-k / mean RMSD, validity fraction, coverage at 0.5 / 1.0 / 1.5 Å; floor = best of 50 ETKDG.
- **Uncertainty heads (item 2):** `model.uncertainty` adds two small heads on *detached* features predicting a
  Laplace scale b for the distance (Å) and for θ / Δφ per slot (°); trained only by the Laplace NLL of the detached
  residuals (`loss.uncertainty_nll`), so geometry predictions and model selection are unchanged. Uses: calibration
  and selective prediction (`src/evaluation/uncertainty_eval.py`), and per-pair DG bound widths k·σ (1-3 widths
  propagated through the law of cosines) instead of fixed tol12 / tol13 (`unc_k12` / `unc_k13`, tuned on val).
- **Ensemble result (val, 150 molecules, k = 10, results/ensemble/val/f_prior):** best-of-10 heavy RMSD median
  ETKDG 0.666, ETKDG+MMFF 0.646, ETKDG start+NN 0.668, gc3d_dg 0.675 Å (floor: best of 50 ETKDG 0.467); coverage@1 Å
  0.69 / 0.71 / 0.69 / 0.70; valid fraction 0.925 / 0.964 / 0.972 / 0.979. → With several conformers all methods reach
  the same RMSD: GC3D does not choose better conformers, it makes each conformer more valid with better local
  geometry. Times were measured with a training job running (not for reporting).
- **Error by chemistry class (val, f_prior, results/error_by_class/val/f_prior):** RMSD is driven by size and
  rotatable bonds for every method (0 rot. bonds: ETKDG 0.25, v2 0.37 Å; ≥ 8: 1.70 / 1.79 Å); v2 validity lowest on
  fused rings (0.79) and > 30 heavy atoms (0.71). Charged molecules (n = 18) too few to claim anything.
  gc3d_dg (same 300 molecules) fixes exactly those classes: valid 0.99 on aromatic / fused rings, 1.00 on 21–30
  heavy atoms, 0.94 on > 30 (ETKDG 0.90 / 0.88 / 0.84 / 0.83); RMSD within ±0.1 Å of ETKDG in every class with
  n ≥ 30. gc3d_dg on the full val fold (1722 molecules): RMSD median 1.216 / mean 1.343, valid 0.967.
  error_by_class.py compares methods only on molecules every method has.
- **Full val fold, paired (1722 molecules):** RMSD median ETKDG 1.203, ETKDG+MMFF 1.192, gc3d_dg 1.216 Å; paired mean
  difference gc3d_dg − ETKDG +0.004 Å (95 % bootstrap CI −0.012..0.018), − ETKDG+MMFF +0.014 (−0.006..0.032) → RMSD
  statistically indistinguishable. Valid: 0.895 / 0.937 / 0.967; paired gain +0.072 (0.057..0.087) vs ETKDG, +0.031
  (0.018..0.044) vs ETKDG+MMFF → validity gain is significant. Consistent with the single test evaluation.
- **Uncertainty heads, val (m_uncertainty, results/uncertainty/val/m_uncertainty):** geometry ≈ f_prior (distance MAE
  0.0074 vs 0.0065 Å, θ 2.16 vs 2.12°, Δφ mirror-inv 3.05 vs 2.95° — seed-level differences). Calibration: nominal 50 / 80 /
  90 / 95 % Laplace intervals cover 55 / 86 / 94 / 97 % (distance), 56 / 84 / 91 / 95 % (θ), 69 / 92 / 95 / 96 % (Δφ) →
  close to calibrated, slightly conservative. Ranking: Spearman ρ(σ, |err|) distance 0.57, Δφ 0.45, θ 0.19 (weak).
  Selective: the 50 % most confident distances have MAE 0.0025 vs 0.0074 Å overall; Δφ heavy 1.11 vs 2.94°; θ only
  2.64 vs 3.16°. σ runs away (10³–10⁸) on ~0.2 % of bonds — exactly the gross failures of F36 → DG widths capped.
  Per molecule (gc3d_dg structures of m_uncertainty, 300 val molecules, 25 invalid): the largest predicted distance σ
  detects an invalid final structure with AUROC 0.94 (largest θ σ 0.86; size baseline 0.40; oracle = largest true bond
  error 0.97). Mean σ is only weakly related to RMSD (Spearman ≤ 0.26; RMSD is a conformer property), but the 25 % of
  molecules with lowest mean Δφ σ have median RMSD 0.81 vs 1.27 Å overall. (m_uncertainty has more F36 failures than
  f_prior → gc3d_dg valid 0.917 here vs 0.967.)
- **m_dist_linear (unbounded correction only) failed:** val median distance error fine (0.0036 Å) but 108 bonds > 5 Å off
  (MAE 262 Å), best val epoch 1 → led to F37. Retraining `n_layernorm` (tanh) and `n_layernorm_linear`.
- **LayerNorm models (val, local):** gross errors (> 0.3 Å) f_prior 23 → 4 bonds in both. n_layernorm_linear vs f_prior:
  distance MAE 0.00610 vs 0.00645 Å (heavy 0.0093 vs 0.0099), θ 2.03 vs 2.12°, Δφ mirror-inv 2.67 vs 2.95° (heavy 2.89 vs
  2.94°). n_layernorm (tanh): distances/θ as good but Δφ collapsed (F38). → n_layernorm_linear chosen on val.
  Full val fold, gc3d_dg (1722 molecules, paired): n_layernorm_linear valid 0.972 vs f_prior 0.968 (+0.005, CI
  −0.002..0.011, n.s.), connectivity 0.993 vs 0.987, RMSD median 1.221 vs 1.216 (paired −0.007, CI −0.017..0.002); vs
  ETKDG valid +0.077 (0.061..0.093), RMSD −0.004 (−0.019..0.011). Local gains do not move structure metrics much
  (validity already near ceiling after DG), but the model no longer has silent gross errors. Uncertainty: no
  runaway σ; θ Spearman 0.29 (was 0.19), Δφ heavy 0.61 (0.54); 90 % intervals cover 93 % (distance), 90 % (θ).
- **σ-scaled DG bounds (val, 300 molecules, n_layernorm_linear, results/tune_dg/n_layernorm_linear_unc): no gain.**
  unc_k12 ∈ {fixed, 1, 2, 3} × unc_k13 ∈ {fixed, 1, 2, 4}: valid 0.980–0.983 in every setting (fixed tolerances 0.983);
  RMSD median 1.26–1.32 Å, spread no larger than the change of ETKDG random stream when bounds change; fragment RMSD
  0.075–0.084, TFD 0.21–0.24 (fixed: 0.078 / 0.236). Tight 1-3 widths (k13 = 1) make bound smoothing fail on 1.7 %.
  → Not adopted (negative result): with accurate predictions, per-pair widths add nothing over fixed tolerances. The
  uncertainty is useful for *flagging* (calibration, invalid-structure AUROC), not for embedding.
  Flagging with n_layernorm_linear (full val, 44 / 1715 invalid): AUROC max distance σ 0.77 (oracle max bond error 0.84,
  size 0.46) — lower than m_uncertainty (0.94) because the gross errors that σ caught are gone; the remaining
  invalid structures are mostly not caused by bond-length errors.
- **Paper setup frozen (user, 2026-12-07): keep it minimal.** Model f_prior (training bug fixes only, same GATv2);
  drug-sized molecules: gc3d_dg (already test-evaluated once); polymers: gc3d_v2_full (local, near-linear). Torsion
  heads, chunks, ensembles, σ-bounds, LayerNorm model stay behind flags (off); F36/F37 = one-line limitation.
- **Benchmark harness (R1.17 / R2.7, `src/benchmark/run_benchmark.py`, `plot.py`).** Every (molecule, method) in a
  fresh child process with the same thread budget (`--threads 1`: OMP/MKL/torch + RDKit numThreads), untimed
  load + warm-up, then only the graph → final-coordinates call is timed (all phases, fallbacks included), ≥ 3
  repeats; timeout / OOM / crash recorded at the size where it happened and larger sizes of that family skipped;
  peak RSS per call (working memory = peak − post-warm-up). Methods: gc3d_dg, gc3d_v2_full, etkdg, etkdg_mmff,
  gc3d_v1_p1 (≤ 4000 bonds). Molecules: 40 size-stratified test molecules (frozen pipeline; RMSD to DFT) + PEG,
  polyester, polystyrene, PTFE at 30 … 16000 bonds. Quality: validity (connectivity, bond outliers, clashes
  → R2.7, planarity), MMFF energy/atom after 200 steps. Figures: (a) time vs bonds with exponents fitted per
  method over its own measured polymer range (95 % bootstrap CI; overall and per family), (b) memory, (c) polymer
  quality, (d) drug-sized time vs RMSD / validity; phases.png = GraphChem3D time per phase vs size. Smoke run
  (≤ 130 bonds) OK. Known edge case: H₂ (cid 119434) is flagged invalid for every method incl. DFT (H–H not in
  the bond reference; covalent fallback 0.62 vs 0.75 Å) — same for all methods, rule left unchanged.
- **Expected complexity (to be checked by the benchmark, not assumed):** prediction O(B) (local subgraphs, F7),
  placement O(B), refinement O(B log B) per iteration (local terms + KD-tree clash pairs, capped iterations);
  ETKDG / gc3d_dg ≥ O(N²) memory (bounds matrix) and up to O(N³) bounds smoothing; MMFF O(N²) non-bonded.
  v1 paper claimed GC3D B^1.98 vs ETKDG B^3.04 on non-overlapping sizes (R1.17).
- **Preliminary CPU benchmark (2026-12-07, NOT paper-grade: another user's GPU training job was running; 1 thread,
  3 repeats, timeout 300 s, ≤ 2000 bonds; results/benchmark/prelim_cpu/benchmark_merged.csv + figures).** User decision:
  gc3d_dg is timed on drug-sized molecules only (`--test-only-methods`), not in the polymer scaling figure.
  Polymers (PEG, polyester, polystyrene, PTFE, same molecules for all methods): crossover 120–250 bonds; at ~1000
  bonds GC3D v2 1.5–2.5 s vs ETKDG 65–101 s vs ETKDG+MMFF 116–162 s; at ~2000 bonds ETKDG (and MMFF where reached)
  time out (> 300 s) in all 4 families, GC3D v2 3.1–4.9 s. Exponents (≥ 250 bonds, 95 % bootstrap CI): GC3D v2
  1.06 [0.94, 1.19], v1 code 1.28 [1.14, 1.37], ETKDG 3.34 [2.97, 3.83], ETKDG+MMFF 3.07 [2.82, 3.36]. Polymer
  validity: GC3D v2 0.96 (27/28; one polystyrene: 12 bond outliers), ETKDG 0.54 (bond outliers grow with size, up to
  67 at 1004 bonds), ETKDG+MMFF 1.00, v1 code 0.48 (clashes). Drug-sized (40 test molecules): ETKDG 4 ms, MMFF
  10 ms, gc3d_dg 89 ms, v2 121 ms. Working memory: v2 ~300 MB at 1000–2000 bonds (RDKit below RSS resolution).
  Memory profile: the ~300 MB is the prediction step (one batch of 2048 bond queries through the GNN); it is
  bounded by the batch size, not the molecule (peak +26 MB from 1000 to 2000 bonds) — not a leak.
- **Setup frozen in code (2026-12-08).** `config/config.yaml` = f_prior (only difference: loss.torsion_symmetric,
  inert with use_torsion false; new flags default to f_prior behaviour) — header says so. Reconstruction default
  `--pipeline auto` = `reconstruct_v2.reconstruct_auto`: gc3d_dg up to DG_MAX_BONDS = 250 bonds (top of the measured
  crossover), v2 above; in the SMILES CLI and all figure scripts (`molecules.py`); dg / v2 / v2_p1 / v1 selectable.
  Checked: aspirin and naphthalene → dg, valid; polystyrene 52 bonds → dg, valid; 341 bonds → v2, valid, planar,
  0 clashes. (Figure-script phase times include first-call / CUDA start-up: not timings.)
  Benchmark plot: failure markers spread sideways per method, drawn with ↑ (time limit = lower bound).
- **Stereo as input (val, 300 molecules, `src/experiments/stereo_input.py`, results/stereo_input/val/f_prior).**
  Val: 39 % of molecules have a stereocentre, 10 % an E/Z double bond (from DFT 3D; first count of 0 E/Z was
  wrong — RDKit needs bond directions from 3D). Stereo tags from the DFT geometry (= isomeric SMILES input)
  passed to the DG embedding (`reconstruct_dg(stereo_mol=...)`, model unchanged) and to ETKDG. Without
  stereo both methods get stereo elements right ~50 % (coin flip: ETKDG 0.49, gc3d_dg 0.53). With stereo:
  ETKDG 1.00, gc3d_dg 0.97; RMSD median on the 123 stereo molecules ETKDG 1.43 → 1.28, gc3d_dg 1.48 → 1.32
  (means 1.66 → 1.47, 1.58 → 1.46); molecules without stereo unchanged; validity unchanged (gc3d_dg 0.96–0.99
  vs ETKDG 0.91–0.93). → Stereo input helps every method by ~0.15 Å on stereo molecules; the gap between
  methods stays. It is an input specification (isomeric vs stereo-free graph), so both must get the same
  input. gc3d_dg lost 3 % of stereo elements: all from 10 / 123 molecules whose embedding failed with tight
  GC3D bounds + stereo → stereo-free v2 fallback (refinement flipped 0). Fix: `reconstruct_dg(retry_rdkit_bounds)`,
  on by default only with stereo input: retry with RDKit bounds (stereo kept) then GC3D refinement → 351 / 353
  (99.4 %) correct, 1 molecule still falls back. Stereo-free gc3d_dg unchanged.
- **Paper structure → revision evidence:** §4.2 local accuracy → per-type bond/angle/Δφ tables incl. mirror-
  invariant Δφ and ETKDG/MMFF local accuracy; §4.3.4 small molecules (Fig. 4) → test-set global metrics (RMSD,
  validity, fragment RMSD, TFD, flexibility split, chemistry classes) + paired CIs; §4.3.5 polymer extrapolation
  (Fig. 5, was qualitative) → quantitative polymer validity / clashes / MMFF energy vs size; §4.3.6 + Fig. 6 →
  same-molecule benchmark with memory and quality; S1 complexity → per-phase analysis + measured phases.png.
- **Blocked inputs:** PubChemQC B3LYP geometries are not in the CSVs, and the atom-correspondence script is not in
  this repo → WS1 items `pbe_vs_b3lyp` and correspondence timing need those inputs from the authors.
- **Loss balance (2026-12-08, user):** geometry_weight 4 / 8 / 16 vs 2, one fold-1 run each (user: no CV for
  change tests). No gain: distances get worse (0.0065 → 0.0069–0.0078 Å), angles within noise (mirror-invariant
  Δφ best 2.66° at 16 vs 2.82°, θ unchanged or worse), v2 validity on 100 val not better. f_prior (2) kept.
- **Stereo input, step 2:** handedness of A/B fed only where RDKit finds a real centre *and* the slot order is
  untied by the graph (ties, e.g. ring cis/trans arms, are broken by geometry in training, so no consistent
  label exists); E/Z not a model input (ETKDG handles it). Retrain `x_stereo` on fold 1.
- **Stereo results (val, fold 1).** `x_stereo` (f_prior + stereo): right-handed stereocentre queries 49 % → 99.6 %,
  but distances stuck at r_sum + 0.5 Å (F36/F37; outliers > 0.3 Å 23 → 124) → gc3d_dg validity 0.99 → 0.95.
  `x_stereo_ln` (+ LayerNorm, linear correction): dist MAE 0.0065 → 0.0059 Å, outliers 23 → 4, θ 2.12 → 2.03°,
  mirror-inv Δφ (non-stereo) 2.71 → 2.38°, handedness 99.9 %; gc3d_dg unchanged (valid 0.98 / 0.98, ΔRMSD +0.005,
  CI ∋ 0); v2 with tags: stereo correct 0.44 → 0.94, ΔRMSD −0.07 Å [−0.12, −0.03]; **but v2 validity 0.88 → 0.83**
  (paired p = 0.006), mostly aromatic planarity (v2 refine has w_planar 0; dg uses 0.1) → testing w_planar 0.1 in v2.
- **Default model → `x_stereo_ln` (user, 2026-12-08).** `config/config.yaml` now reproduces it; f_prior reachable
  with stereo_input/use_chirality false, norm batch, distance_correction tanh. Test-set numbers so far are f_prior:
  reporting x_stereo_ln on test = 3rd test use (needs user OK). Pending: v2 planarity fix, 10 vs 20 epochs
  (`x_stereo_ln_ep20`). SMILES CLI passes @/@@ to the model (D/L-alanine both correct through v2).
- **v2 planarity restraint on (w_planar 0.1, = gc3d_dg).** x_stereo_ln v2 validity 0.817 → 0.870 (planar 0.86 → 0.97),
  now equal to f_prior with the old v2 (0.873; ΔRMSD +0.007 Å [−0.03, +0.04]). For f_prior it only swaps failure
  types (26 ↔ 26). `reconstruct(w_planar=0.0)` = earlier v2. Benchmark / polymer figures must be re-run.
- **Planarity restraint: signed targets.** sin²τ has minima at 0° and 180°; from a badly placed ring v2
  refinement could fall into the wrong one and fold the ring (polystyrene: 1,3 ring atoms 1.29 Å apart, all 30 units).
  Now 2w(1 − s·cosτ) with s = +1 (cis: a, b in a common ring with i–j, or both outside) / −1 (trans) from RDKit ring
  info; sin² kept where s is unknown. DFT agrees with s for 14671/14677 dihedrals (500 val mols). v2 val validity
  f_prior 0.873 → 0.953, x_stereo_ln 0.830 → 0.943; RMSD unchanged; gc3d_dg unchanged. Also used by gc3d_dg / chunks.
- **10 epochs is enough (R1.14).** Same model with a 20-epoch cosine schedule: per-bond metrics within seed noise
  (0.0061 → 0.0059 Å, Δφ 2.49 → 2.45°), v2 validity equal (0.950), RMSD 1.37 → 1.40 Å (n=300 val). Kept 10.
- **Comparisons use the linear v2 construction, not GC3D + DG (user, 2026-12-08)** — examples, metric tables,
  timing. Whether the paper pipeline `auto` (DG ≤ 250 bonds) stays is open.

---

- **Test set, third use (user-approved 2026-12-08): x_stereo_ln + linear v2 (signed planarity), 957 molecules,
  `results/{global,structure,local}/test/x_stereo_ln{,_stereo}`.** No tags: v2 RMSD median 1.42 / valid 0.931,
  ETKDG 1.21 / 0.891, ETKDG+MMFF 1.20 / 0.931; paired v2 − ETKDG +0.43 Å (bootstrap 95% CI 0.35 … 0.51; v2 better
  on 36%). With DFT-derived stereo tags: v2 1.37 / 0.934 / stereo right 0.92, ETKDG 1.13 / 0.895 / 1.00, ETKDG+MMFF
  1.09 / 0.928 (ETKDG failed on 1); paired +0.46 Å (0.38 … 0.55). Final structures vs DFT (all atoms): bond MAE v2
  0.0074, ETKDG 0.0229, MMFF 0.0084 Å; angle 1.97 / 3.08 / 1.50°; frag RMSD 0.074 / 0.092 / 0.058; TFD 0.29 / 0.26 /
  0.23. Local model on test: distance 0.0060 Å, θ 2.03°, mirror-invariant Δφ 2.60° (f_prior 0.0066 / 2.13 / 2.96).
  Matches val. Must be disclosed as the third test use; no further test use planned.
- **Training ladder rescored (val fold 1, 300 molecules, 2026-12-08, `results/quick_check_ladder.csv`):** every rung
  with the current v2 (signed planarity, no stereo tags), plus n_layernorm_linear, x_stereo, x_stereo_ln. Report §ladder.

- **Start atom for v2 placement (val fold 1, x_stereo_ln, 300 molecules, 2026-12-08,
  `results/global/val/x_stereo_ln_start_{degree,center}`).** `--start center` = midpoint of a longest shortest path
  (double BFS, `center_start_atom`) vs default highest-degree atom. Placement only: RMSD median 2.10 vs 1.99, paired
  +0.10 Å (CI 0.03 … 0.18). Full v2: 1.41 vs 1.40, paired +0.07 Å (CI 0.00 … 0.15), valid 0.937 vs 0.930 (CI of
  difference −0.02 … +0.04); largest quartile +0.18 Å. Error is not mainly drift along branches; the start's local
  frame (ring / branch point) matters more. Default stays highest degree; `--start center` kept (global_eval).

- **Planarity restraint on vs off (val fold 1, x_stereo_ln, 500 molecules, no tags, 2026-12-08;
  `results/{global,structure}/val/x_stereo_ln_planar_ablation`, methods gc3d_v2_full / gc3d_v2_noplanar).** On: valid
  0.952, planar 0.978, RMSD 1.373, bond MAE 0.0068, frag 0.077. Off: 0.820, 0.854, 1.374, 0.0073, 0.122. Paired off − on:
  valid −0.132 (CI −0.166 … −0.098), RMSD −0.006 (−0.030 … +0.017). v2 − ETKDG valid +0.050 with, −0.082 without.
  Report §planar, HTML Metrics tab; gallery shows a "no planarity" viewer per molecule. Not run on test.

- **Clean-up for the full rerun (user decision 2026-12-09; code only, nothing rerun).**
  * Planarity restraint **off by default** (`pipeline.reconstruct(w_planar=0.0)`; `--planarity` / method
    `graphchem3d_planarity` add it, weight `PLANARITY_WEIGHT` = 0.1). Val evidence for both settings: §planar entry above.
  * No v1/v2 or letter names. Module `reconstruct_v2.py` → `pipeline.py` (shim kept). Pipelines: v2 → `full`,
    v2_p1 → `placement`, v1 → `original` (old names accepted). Methods (`src/evaluation/methods.py`): gc3d_v2_full →
    `graphchem3d` (now planarity off), gc3d_v2_planar → `graphchem3d_planarity`, gc3d_v2_p1 → `graphchem3d_placement`,
    gc3d_v1_p1 → `graphchem3d_original`, gc3d_dg → `graphchem3d_dg`, gc3d_v2_mmff → `graphchem3d_mmff`.
  * Runs: v1_exact → `original`, a_train → `training_fixes`, b_orient → `random_orientation`, c_wrapped →
    `periodic_azimuth`, d_canonical → `canonical_order`, e_mirror → `mirror_invariant`, f_prior → `distance_prior`,
    n_layernorm_linear → `layernorm`, x_stereo_ln → `graphchem3d` (the last ladder step = the final model).
    Variants now on the final model: torsion_head, torsion_bins, cosine_azimuth_loss, rich_edges, depth2/3,
    geometry_weight4/8, epochs20, uncertainty; plateau hidden64/256, data25/50; cv_fold0–4. The torsion variants were
    run on f_prior before; the rerun puts them on the final model. The `short` exploration set and x_stereo (stereo
    without the F37 fix) are not part of the rerun; their old folders keep their configs.
  * `scripts/run_all.sh data|train|ladder|extra|val|test|benchmark|examples` = the whole rerun (test needs
    CONFIRM_TEST=1). New output layout: results/{global,structure,local}/{val,test}/graphchem3d[_stereo],
    results/global/<split>/original, results/ladder/val/, results/leakage/, results/benchmark/{cpu,cuda},
    results/examples/. The results page (`gallery_page.py`) now reads these and computes paired statistics itself.
  * README rewritten as the project's front page; config header, AGENTS.md updated. Old results/ and runs/ folders
    are left as they are (record of the revision so far); the page built 2026-12-08 stays in results/examples until
    the examples stage is rerun.

- **Unused code moved to `archive/` (2026-12-09; see archive/README.md):** metrics_calculation.py (original tables,
  F2), reconstruct_polymer_time.py (original timing, F6), chunks.py (rejected), tune_dg.py / tune_refine.py (tuning
  done), summarize.py (replaced by ladder_table + results page), stereo_input.py (replaced by global_eval --stereo;
  `stereo_labels` → src/evaluation/molio.py), a stray top-level utils/__pycache__. Kept as optional: dg pipeline,
  planarity, ensemble_eval, uncertainty_eval, error_by_class, dft_settings_pilot, figure scripts, reconstruct_v2 shim.
  The val stage of run_all.sh now also scores variants / plateau / cv runs (results/<set>/val/quick_check.csv).

- **F38 fix under test (2026-12-09, user OK).** `model.phi_output: circular` — the slot decoder predicts (c, s) and
  Δφ = atan2(s, c) mod 360°, so the Δφ output has no saturating ends; `sigmoid` (old) stays the default and is what
  a missing key means. Check: `run_matrix --set circular_check` = final config + circular, seeds 42 / 1 / 2, fold 1;
  compared with x_stereo_ln on fold-1 val (`results/circular_check/val/quick_check.csv`). Adopt if no seed collapses
  and val is at least as good; then it becomes part of config.yaml and the final ladder step.
  **Result + decision (user, 2026-12-09): adopted.** 0/3 seeds collapsed (sigmoid: 3/4). Fold-1 val (300 recon,
  `results/circular_check/val/quick_check.csv`), x_stereo_ln vs circular seeds 42/1/2: mirror-inv Δφ 2.49 vs
  2.49/2.40/2.53°; θ 2.04 vs 2.24/2.09/2.21°; validity 0.940 vs 0.923/0.953/0.880; median RMSD 1.405 vs
  1.360/1.359/1.455 Å. Seed-to-seed spread in reconstruction (validity 0.88–0.95) is larger than the
  sigmoid/circular difference → report the final model over CV folds / seeds (mean ± spread), not one run.
  `config.yaml: model.phi_output: circular`; new ladder step `circular_azimuth` after `distance_prior` (layernorm and
  graphchem3d inherit it). Collapsed sigmoid runs kept: runs/graphchem3d_broken_20261209,
  runs/graphchem3d_sigmoid_collapsed_retry_20261209.

- **No HPC / dataset fixed (user decision 2026-12-09).** The DFT pilot (WS6) is dropped; reference geometries stay as they are. Reviewer 2's DFT-settings comments (R2.2, R2.4) are answered in text with the limitation stated. Pilot code and `pilot_dft/` inputs are kept but not used.

- **Evaluation changes (2026-12-09).** (1) PoseBusters (Buttenschoen et al. 2024, `mol` config, package defaults)
  in `global_eval` via `src/evaluation/posebusters_eval.py`: pb_valid (all tests) and pb_geometry_valid (bond
  lengths/angles vs RDKit bounds, internal clash, ring / C=C flatness, internal energy); chemistry tests fail
  equally for the DFT reference (salts, charge heuristic). In-house `valid_all` kept as a secondary column (its
  ring-planarity rule removed, user 2026-12-09). (2) Mirror-invariant Δφ is strict at known stereocentres in
  local_metrics / quick_check (old: forgiving everywhere, kept as `*_everywhere`). (3) Training log prints the
  mirror-invariant Δφ. (4) Pipeline defaults checked: every entry point uses `full` (placement + refinement); DG only
  on request.

## 2. Planned changes (what will be edited)

Each change lists **file → change → reviewer item it answers**. Ordered by dependency.

### WS0 — Make the repo runnable and the run reproducible
| Change | Files | Answers |
|---|---|---|
| Normalise line endings (`.gitattributes`, one commit, no content change). | repo | — |
| Point `data.train_folder` to `Database_final`; delete duplicate `src/train_model.py`. | `config/config.yaml`, `src/train_model.py` | — |
| Replace `hash(filename)` with a stable hash (e.g. `zlib.crc32` of the basename) in all three places. | `dataset.py`, `train_loop.py`, `train/train_model.py` | R1.8 |
| **Split at molecule (CID) level into train/val/test once**, write `splits/split_seed42.json` (CID lists), and have training + evaluation read that file. Test set never used for model selection. | new `src/data/make_split.py`, `dataset.py`, `metrics_calculation.py` | R1.8, R1.15 |
| Log run metadata (git SHA, config, split file hash) into each checkpoint. | `src/utils/checkpoint.py` | reproducibility |

### WS1 — Dataset accounting (numbers the reviewers asked for)
| Change | Files | Answers |
|---|---|---|
| Script that reports the funnel: PubChemQC candidates selected → submitted → converged → mapping OK → used in train/val/test, plus selection criteria. Reads QE outputs/CSVs. | new `src/analysis/dataset_funnel.py` | R1.6, R1.8 |
| Parse QE `.out` files for CPU time per molecule and aggregate (by size, converged vs failed). | new `src/analysis/cpu_budget.py` | R1.6 |
| Count organic vs metal-containing molecules; element histogram. | same script | R2.4 |
| Instrument the atom-correspondence step (distance-based bonds + graph isomorphism) with timing vs atom count. | the preprocessing code (locate — not in this repo snapshot; see TODO) | R1.7 |
| PBE vs PubChemQC B3LYP comparison: per-molecule heavy-atom RMSD after Kabsch alignment, bond-length and angle deltas by bond type. | new `src/analysis/pbe_vs_b3lyp.py` | R1.6, R2.3 |

### WS2 — Model and loss fixes (requires retraining)
| Change | Files | Answers |
|---|---|---|
| Periodic Δφ loss: use wrapped difference (`circular_angle_loss`) or `1−cos(Δφ̂−Δφ)`, selectable via `loss.phi_loss: linear|wrapped|cosine`. Report Δφ metrics with wrapped error everywhere. | `src/utils/loss.py`, `config.yaml` | R2.6, R1.14 |
| Canonical neighbour ordering independent of input order: sort key = (element, bond order, canonical rank from RDKit `CanonicalRankAtoms`) instead of raw index. Same for centre-atom choice. | `src/utils/geometry.py`, `reconstruction.py`, `dataset.py` | R1.12, R2.8 |
| Either populate chirality (CIP / signed volume from **graph** stereo tags, not coordinates) or remove the flag and the claim. Recommendation: populate from RDKit chiral tags. | `dataset.py`, `model.py`, `reconstruction.py` | R2.8 |
| Expose `data.subgraph_depth` in config and pass it through; run depth ∈ {1,2,3} ablation. | `config.yaml`, `train/train_model.py`, `dataset.py`, `reconstruction.py` | R2.5, R1.14 |
| Optional richer bond features: conjugation / amide flag, ring membership, aromaticity (RDKit) as extra edge features. | `dataset.py`, `model.py` | R2.5 |
| **Add a torsion (dihedral) target**: for bond A–B, the dihedral between A's slot-0 neighbour and B's slot-0 neighbour, predicted as (sin, cos) with a cosine loss. This is the missing degree of freedom behind F4. | `geometry.py`, `dataset.py`, `model.py`, `loss.py` | R1.3, R1.14 |
| Loss-plateau diagnostics: log per-component loss per bond type; learning-curve vs train-set size (25/50/100%) and vs hidden_dim. | `train_loop.py`, `src/utils/metrics.py` | R1.14 |

### WS3 — Reconstruction fixes
| Change | Files | Answers |
|---|---|---|
| Anchor azimuth to placed atoms: when a centre already has another placed neighbour (or ref has one), set φ=0 from that atom and use the predicted torsion (WS2) instead of the arbitrary frame axis. | `reconstruction.py:688` | R1.3, R2.7 |
| Make `molecules.run` and the timing script call the **full** pipeline (`reconstruct_molecule`: multi-start + refinement), with a flag to time each phase separately. | `molecules.py`, `reconstruct_polymer_time.py` | R1.3, R1.17 |
| Add to the Phase-3 objective: a soft non-bonded repulsion term (pairs > 3 bonds apart, via a neighbour list) and the torsion term; keep analytic gradients. | `reconstruction.py` (`global_optimization_refinement`) | R1.3, R2.7 |
| Linear-time inference: build adjacency/bond-type maps **once**, extract the k-hop subgraph locally, batch all bond queries per BFS level into one forward pass. | `reconstruction.py:156` and callers | R1.17 (F7) |
| Order-invariance test: reconstruct the same molecule under 10 random atom permutations, report RMSD between outputs. | new `tests/test_permutation_invariance.py` | R1.12 |

### WS4 — Evaluation (new, honest metrics)
| Change | Files | Answers |
|---|---|---|
| `metrics_calculation.py` evaluates the **test split only** and writes **all** bond/angle types to CSV (tables in SI), with counts and an explicit "(bond order)" legend. | `src/metrics_calculation.py` | R1.15, R1.13 |
| New global evaluation: for every test molecule, full reconstruction → heavy-atom and all-atom RMSD to DFT (Kabsch, with symmetry-aware matching via RDKit `GetBestRMS`). | new `src/evaluation/global_rmsd.py` | R2.7, R1.17 |
| Chemical validity checks per structure: connectivity preserved (re-perceive bonds from coordinates and compare), bond-length outliers, angle outliers, aromatic-ring planarity, steric clashes (< 0.7×vdW), fragment count. | new `src/evaluation/validity.py` | R1.3 |
| Short-relaxation energy: GFN2-xTB (or MMFF) single-point and energy after N steps from each method's output. | `src/evaluation/global_rmsd.py` | R1.17 |
| Ring-closure error metric for fused/macro rings before vs after Phase 3. | `validity.py` | R2.7 |
| Error breakdown for C=O / C=N / amide motifs (R2.5) and Δφ by rotatable vs rigid bond. | `metrics_calculation.py` | R2.5, R1.15 |

### WS5 — Fair baseline benchmark (Fig. 6 replacement)
| Change | Files | Answers |
|---|---|---|
| New benchmark runner: **same molecules** for all methods, spanning test-set small molecules → polymers (overlapping bond counts, e.g. 10–10⁴ bonds), same hardware, single-thread CPU and GPU reported separately, repeats ≥ 3. | new `src/benchmark/run_benchmark.py` | R1.17 |
| Methods: GraphChem3D (Phase 1 only / full), RDKit ETKDGv3, ETKDG+MMFF, optional GFN2-xTB opt from ETKDG. Per-method timeout; record failures rather than drop them. | same | R1.17, R1.2 |
| Record time **and** quality (RMSD to DFT where available, validity, xTB energy) per molecule; no extrapolation in plots — only measured points. | same + `src/benchmark/plot.py` | R1.17 |
| Report input explicitly: pipeline input = SMILES/graph (element + bond list), no coordinates. Add a `--smiles` entry point. | `reconstruction.py` CLI | R1.16 |

### WS6 — DFT reference settings (decision needed: costly)
| Change | Files | Answers |
|---|---|---|
| Update QE template: `occupations='fixed'` for closed-shell molecules, `assume_isolated='mt'` (Martyna–Tuckerman) or dipole correction, `vdw_corr='dft-d3'`, cell padding check. | `src/simulation/geom_relaxation_mass.py` | R2.2, R2.4 |
| Pilot: re-relax a stratified subset (~200 molecules, polar + large flexible) with new settings; measure geometry change vs current data. Full re-run only if changes are material. | new `src/analysis/dft_settings_pilot.py` | R2.2, R2.4 |

---

## 3. Rerun order

1. WS0 (split file fixed) → 2. WS1 analyses (no training needed) → 3. WS6 pilot (runs on HPC in parallel)
→ 4. WS2 retrain: baseline (fixed split + periodic loss) then ablations (canonical order, depth, torsion, chirality)
→ 5. WS3 reconstruction with best model → 6. WS4 evaluation on test split → 7. WS5 benchmark → regenerate all tables/figures.

Each retrain: 5 folds on train/val, one final evaluation on the untouched test split.

## 4. Decisions for the authors

- WS6: full DFT re-run vs pilot-only + discussion (compute budget).
- WS2 torsion head: accept architecture change (recommended — it fixes the root cause of R1.3) vs only add refinement terms.
- Whether xTB is available on the cluster for WS4/WS5.
