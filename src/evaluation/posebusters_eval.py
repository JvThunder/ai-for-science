"""
PoseBusters checks on one 3D molecule: the standard, published validity test for generated structures
(Buttenschoen, Morris & Deane, Chem. Sci. 2024; package `posebusters`, "mol" configuration).

Thresholds are the package defaults and are not changed here, so the numbers are comparable to other work.
The checks fall into two groups:

* chemistry (properties of the molecule's graph): loads, sanitises, InChI, all atoms connected, no radicals.
  They fail equally for the DFT reference itself (salts are "not connected", our charge heuristic can leave a
  radical), so they cannot separate methods;
* geometry (properties of the 3D structure): bond lengths and angles within RDKit's distance-geometry bounds,
  no internal clash, flat aromatic rings and C=C bonds, non-flat saturated 6-rings, internal energy not far
  above an ETKDG ensemble of the same molecule.

Reported per molecule: every test (pb_<test>), pb_valid (all tests pass, the standard PoseBusters score) and
pb_geometry_valid (all geometry tests pass, the one that tells methods apart).
"""
from typing import Dict

import numpy as np

CHEMISTRY = ("mol_pred_loaded", "sanitization", "inchi_convertible", "all_atoms_connected", "no_radicals")
GEOMETRY = ("bond_lengths", "bond_angles", "internal_steric_clash", "aromatic_ring_flatness",
            "non-aromatic_ring_non-flatness", "double_bond_flatness", "internal_energy")
TESTS = CHEMISTRY + GEOMETRY

_PB = None


def _buster():
    global _PB
    if _PB is None:
        from posebusters import PoseBusters
        _PB = PoseBusters(config="mol")
    return _PB


def _key(test: str) -> str:
    return "pb_" + test.replace("-", "_")


def check(mol, pos) -> Dict:
    """PoseBusters result for `mol` (RDKit, explicit H, same atom order as pos) placed at `pos` (N, 3)."""
    from rdkit import Chem
    nan = {**{_key(t): np.nan for t in TESTS}, "pb_valid": np.nan, "pb_geometry_valid": np.nan}
    if mol is None:
        return nan
    try:
        m = Chem.Mol(mol)
        m.RemoveAllConformers()
        conf = Chem.Conformer(m.GetNumAtoms())
        for i, xyz in enumerate(np.asarray(pos, float)):
            conf.SetAtomPosition(i, [float(c) for c in xyz])
        m.AddConformer(conf, assignId=True)
        r = _buster().bust([m], None, None, full_report=False).iloc[0]
    except Exception as e:  # pragma: no cover
        return {**nan, "pb_error": str(e)[:80]}
    out = {_key(t): bool(r[t]) if t in r and not _isnan(r[t]) else np.nan for t in TESTS}
    out["pb_valid"] = all(out[_key(t)] is True for t in TESTS)
    out["pb_geometry_valid"] = all(out[_key(t)] is True for t in GEOMETRY)
    return out


def _isnan(x) -> bool:
    try:
        return bool(np.isnan(x))
    except TypeError:
        return False
