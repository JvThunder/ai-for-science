# Human review: methodology and training-pipeline decisions

The high-level choices that shape every number in the paper, for a person to check and sign off.
Agents keep the detailed task list in `TODO.md` and the evidence in `PLAN.md` (findings F1–F41).
Status: **decided** (date, by whom) · **open** (needs your decision) · **pending** (waiting for a result).

**Constraint (user, 2026-12-09):** the dataset is fixed as it is — no HPC, no DFT pilot, no recomputed or new reference data.
So everything below works with the existing reference geometries; data questions are about how to *report* them.

How to use: for each item, read the "Check" line, look at the evidence, then tick it or write your decision.

---

## A. Data: what the "truth" is

- [ ] **A1. How to answer reviewer 2 on the DFT settings.** — *decided 2026-12-09: no pilot, no recomputation*
  The references used smearing, no isolated-system correction and no dispersion (F11). The data cannot be
  recomputed or checked by re-relaxation (no HPC).
  Check: the response states the settings as used, argues their likely effect (closed-shell organics: smearing and
  the periodic-image correction should move geometries little; missing dispersion matters most for large flexible
  molecules, i.e. where RMSD is already reported separately), and lists it as a limitation.

- [ ] **A2. Which molecules are in scope?** — *open*
  98.7% purely organic; 26 contain metals; ~5% are salts / multi-part molecules; 18 bonds with PubChem codes 6/7
  (ionic / non-covalent) are read as single bonds (F27).
  Check: the data stays as it is; report results by class (organic / metal / salt) and state the code-6/7 mapping
  as a limitation? (Excluding molecules from the *reported* tables is still possible; changing the data is not.)

- [ ] **A3. Formal charges are guessed.** — *open*
  The PubChem graphs have no formal charges; `src/evaluation/molio.py` assigns them with a small rule set
  (e.g. 4-valent N → +1). This affects the RDKit baselines and PoseBusters' "no radicals" check.
  Check: the heuristic is stated in the paper as a limitation (no charges can be added to the data).

- [ ] **A4. Stereo tags come from the DFT geometry.** — *decided 2026-12-08 (stereo input on), disclosed*
  At inference the model is told R/S and E/Z, as an isomeric SMILES would. In the dataset these tags are read
  off the DFT structure.
  Check: the paper says clearly that the model assumes stereochemistry is known, and that ETKDG gets the same tags.

## B. Splits and leakage: is the evaluation honest?

- [ ] **B1. Split design.** — *decided (WS0)*
  Fixed CID split (`splits/split_seed42.json`): 5 folds + held-out test; fold 1 = validation for every choice.
  Check: you are comfortable that all choices were made on fold-1 val only (PLAN.md §1b log).

- [ ] **B2. Test-set uses.** — *open*
  The test set has been used 3 times (all disclosed). The clean rerun would be a 4th use, of the final model only.
  Check: approve one final test evaluation after the rerun, and how the earlier uses are described.

- [ ] **B3. Near-duplicates.** — *open*
  26 of 957 test molecules (2.7%) have the same 2D graph as a training molecule. Removing them changes median RMSD
  1.42 → 1.45 Å and the gap to ETKDG +0.43 → +0.44 Å (F40, `results/leakage/`).
  Check: keep them and report the sensitivity, or drop them from the test set?

- [ ] **B4. Element vocabulary.** — *open (minor)*
  The element list is built from all CSVs, so Li and Zn (test-only) have untrained embeddings.
  Check: acceptable as is (no labels leak), or build it from training molecules only?

## C. Model and training

- [ ] **C1. The final model, step by step.** — *decided, rerun pending*
  Original code → training fixes → random bond orientation → periodic Δφ loss → canonical neighbour order →
  mirror-invariant Δφ → distance prior → LayerNorm + linear distance correction → stereo input
  (`src/experiments/run_matrix.py`, rung descriptions in the report's ladder section).
  Check: every step is justified by a finding and helps (or at least doesn't hurt) on fold-1 val.

- [x] **C2. Δφ output: sigmoid or circular?** — *decided 2026-12-09: circular (0/3 seeds collapsed; Δφ equal; θ slightly worse)*
  The sigmoid output collapsed in 3 of 4 runs with the final settings (F38); the earlier final model escaped by luck.
  The circular output (atan2 of a 2D vector) has no edges to get stuck on.
  Check: adopt circular if no seed collapses and fold-1 val is at least as good; accept a small cost in θ if needed?

- [ ] **C3. What Δφ handedness the model is asked for.** — *decided (F32)*
  Away from stereocentres, an atom's neighbour arrangement and its mirror image are the same molecule, so the loss
  forgives the mirror there; at stereocentres (with stereo input) it does not.
  Check: you agree with this framing; the evaluation metric should follow the same rule (fix pending, see E3).
  Note (F42): refinement used to forgive the mirror everywhere, so it inverted ring stereocentres that placement got
  right. Fix tested on val (`stereo_strict`): 122/123 molecules stereo-correct (was 107/123), RMSD unchanged.
  Decided 2026-12-09: on by default whenever stereo tags are given (`--no-stereo-strict` for the old behaviour).

- [ ] **C4. Torsions are not predicted.** — *decided (no torsion head)*
  The model predicts bond lengths and angles around each atom; rotation about single bonds comes only from
  placement + refinement. Torsion-head variants were tried (on the older model) without a clear gain.
  Check: acceptable, with flexible molecules discussed as the main limitation (RMSD by flexibility)?

- [ ] **C5. Training budget and variance.** — *open*
  10 epochs, AdamW, cosine schedule; one seed per configuration, CV (5 folds) planned for the final model only.
  Check: report the final model as mean ± spread over the 5 CV folds (and the seeds), not a single run?
  Evidence (2026-12-09): three seeds of the same settings gave reconstruction validity 0.88 / 0.92 / 0.95 and
  median RMSD 1.36–1.46 Å on val, a larger spread than many ladder steps. Single-run comparisons can mislead.

## D. Reconstruction (graph → 3D)

- [ ] **D1. Default pipeline.** — *decided 2026-12-08*
  BFS placement from the highest-degree atom, then L-BFGS refinement on the predicted local geometry + clash term.
  Distance geometry (`--pipeline dg`) stays optional; starting from the graph centre was tried and was worse.
  Check: the default is what the paper describes and compares.

- [ ] **D2. Planarity restraint off by default.** — *decided 2026-12-09*
  On val it raises validity 0.82 → 0.95 at unchanged RMSD, but it targets the same property a planarity check
  measures. Both settings are reported.
  Check: the paper presents "off" as the method and "on" as an option, with both numbers.

- [ ] **D3. Refinement settings were tuned on val.** — *decided*
  Rounds / iterations / weights were chosen on fold-1 val (`archive/src/experiments/tune_refine.py`, `tune_dg.py`).
  Check: no setting was ever chosen by looking at test.

## E. Evaluation: what "good" means

- [ ] **E1. Validity definition.** — *in progress (PoseBusters wired in 2026-12-09; val run going)*
  Plan: PoseBusters (published, standard) as the headline: "all checks" and "geometry checks only" (the chemistry
  checks fail equally for the DFT reference). In-house checks (bonds match the graph, bond lengths within the DFT
  range) become extra columns.
  Check: approve PoseBusters as the headline; keep or drop its aromatic-ring flatness check (it overlaps D2).

- [ ] **E2. RMSD against one DFT conformer.** — *open (framing)*
  Heavy-atom, symmetry-aware RMSD to a single DFT structure. Flexible molecules have many valid conformers, so a
  high RMSD can be a different but valid shape. RMSD is reported by flexibility.
  Check: how the paper frames RMSD (main metric vs. one of several), given GraphChem3D is +0.43 Å worse than ETKDG.

- [x] **E3. Local Δφ metric.** — *done 2026-12-09*
  Now strict at stereocentres, like the loss; Δφ at stereocentres is reported on its own; the old everywhere-
  mirror-invariant number is kept for comparison with values reported before (`*_mirror_inv_everywhere`).
  Check: the paper says which definition its numbers use.

- [ ] **E4. Baselines.** — *open*
  ETKDG and ETKDG + MMFF, same molecules, same stereo tags.
  Check: are these enough for the reviewers, or is another learned 3D generator needed?

- [ ] **E5. Timing.** — *decided (rules in AGENTS.md)*
  Same idle machine, CPU and GPU separately, warm-up, ≥3 repeats, every phase timed, no extrapolation.
  Check: you will launch the benchmark yourself on an idle machine.

## F. The claim

- [ ] **F1. What the paper claims.** — *open*
  Current evidence (test, final model with planarity on): bond lengths much closer to DFT than ETKDG
  (0.0074 vs 0.0229 Å), validity comparable to ETKDG + MMFF, but whole-molecule RMSD worse than ETKDG (+0.43 Å).
  Check: the headline claim matches this (local geometry and validity, not global shape), after the rerun numbers are in.
