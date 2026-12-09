"""The reconstruction methods compared by the evaluation scripts, in one place.

GraphChem3D (this work):
  graphchem3d            placement + refinement: the default pipeline (src.reconstruction.pipeline.reconstruct)
  graphchem3d_planarity  the same + aromatic planarity restraint (weight pipeline.PLANARITY_WEIGHT)
  graphchem3d_placement  placement only, no refinement
  graphchem3d_dg         GraphChem3D 1-2 / 1-3 distances as bounds in RDKit distance geometry, then refinement
  graphchem3d_mmff       graphchem3d + MMFF94 optimisation (maxIters 2000): same clean-up as etkdg_mmff
  graphchem3d_original   the original code (reconstruct_from_center, placement only), as in the first submission
Baselines:
  etkdg                  RDKit ETKDGv3, one conformer, fixed seed
  etkdg_mmff             ETKDGv3 + MMFF94 optimisation (maxIters 2000)
"""

LABELS = {
    "graphchem3d": "GraphChem3D",
    "graphchem3d_planarity": "GraphChem3D + planarity restraint",
    "graphchem3d_placement": "GraphChem3D, placement only",
    "graphchem3d_dg": "GraphChem3D + distance geometry",
    "graphchem3d_mmff": "GraphChem3D + MMFF94",
    "graphchem3d_original": "GraphChem3D, original code",
    "etkdg": "ETKDG",
    "etkdg_mmff": "ETKDG + MMFF94",
}
METHODS = tuple(LABELS)

# Method names in result files written before 2026-12-09, for reading old outputs only. Not an alias:
# gc3d_v2_full had the planarity restraint on between 2026-12-08 and 2026-12-09 (= graphchem3d_planarity).
LEGACY_NAMES = {
    "gc3d_v1_p1": "graphchem3d_original",
    "gc3d_v2_p1": "graphchem3d_placement",
    "gc3d_v2_noplanar": "graphchem3d",
    "gc3d_v2_planar": "graphchem3d_planarity",
    "gc3d_dg": "graphchem3d_dg",
    "gc3d_v2_mmff": "graphchem3d_mmff",
}
