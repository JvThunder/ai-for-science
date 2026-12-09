"""
Molecule I/O for evaluation: dataset rows → (elements, bonds, DFT coords) and
graph → RDKit Mol (needed for ETKDG/MMFF baselines and symmetry-aware RMSD).

The PubChem graph in the CSVs has elements + bond orders but **no formal
charges**, so zwitterions / nitro groups etc. fail RDKit valence checks. We
assign charges with a small, documented heuristic (N with valence 4 → +1;
O/S with valence 1 bonded to such N → −1, etc.) and report how many molecules
still fail; those are excluded from RDKit-based comparisons and counted.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from dataset import GEOMETRY_COLUMN, _pubchem_mapping_has_error, parse_pubchem_data, parse_xyz_string  # noqa: E402


def iter_split_molecules(csv_dir, cids: set):
    """Yield (cid, elements, bonds, coords[N,3]) for molecules whose CID is in `cids`."""
    for f in sorted(Path(csv_dir).glob("*.csv")):
        for chunk in pd.read_csv(f, chunksize=5000, low_memory=False):
            for _, row in chunk.iterrows():
                cid = int(row["cid"])
                if cid not in cids or pd.isna(row.get(GEOMETRY_COLUMN)):
                    continue
                if _pubchem_mapping_has_error(row.get("Pubchem_to_xyz_aid_mapping")):
                    continue
                xyz, _ = parse_xyz_string(row[GEOMETRY_COLUMN])
                coords, elements, bonds = parse_pubchem_data(row, xyz)
                if coords and bonds:
                    yield cid, elements, bonds, np.asarray(coords, dtype=float)


def to_rdkit(elements: List[str], bonds: List[Dict], coords: Optional[np.ndarray] = None):
    """Graph (+ optional coords) → sanitized RDKit Mol, or None if it cannot be sanitized."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    rw = Chem.RWMol()
    for e in elements:
        a = Chem.Atom(e)
        a.SetNoImplicit(True)          # all H are explicit in the dataset
        rw.AddAtom(a)
    bt = {1.0: Chem.BondType.SINGLE, 1.5: Chem.BondType.AROMATIC,
          2.0: Chem.BondType.DOUBLE, 3.0: Chem.BondType.TRIPLE}
    for b in bonds:
        o = float(b.get("order", 1.0))
        rw.AddBond(int(b["i"]), int(b["j"]), bt.get(o, Chem.BondType.SINGLE))
        if o == 1.5:
            rw.GetAtomWithIdx(int(b["i"])).SetIsAromatic(True)
            rw.GetAtomWithIdx(int(b["j"])).SetIsAromatic(True)
    _assign_charges(rw)
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    if coords is not None:
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i, (x, y, z) in enumerate(coords):
            conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
        mol.AddConformer(conf, assignId=True)
    return mol


def stereo_labels(mol):
    """Stereo tags of a 3D mol, as an isomeric SMILES would give them: returns (copy of mol with tags assigned
    from its geometry, {atom: 'R'/'S'}, {(i, j): 'STEREOE'/'STEREOZ'})."""
    from rdkit import Chem
    m = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(m)
    atoms = dict(Chem.FindMolChiralCenters(m, includeUnassigned=False, useLegacyImplementation=False))
    bonds = {(b.GetBeginAtomIdx(), b.GetEndAtomIdx()): str(b.GetStereo()) for b in m.GetBonds()
             if b.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ)}
    return m, atoms, bonds


def _valence(rw, idx):
    s = 0.0
    for b in rw.GetAtomWithIdx(idx).GetBonds():
        s += b.GetBondTypeAsDouble()
    return s


def _assign_charges(rw):
    """Minimal formal-charge heuristic for graphs without charges."""
    normal = {"C": 4, "N": 3, "O": 2, "S": 2, "P": 3, "B": 3}
    for a in rw.GetAtoms():
        e, v = a.GetSymbol(), _valence(rw, a.GetIdx())
        if e == "N" and round(v) == 4:
            a.SetFormalCharge(1)
        elif e == "O" and round(v) == 3:
            a.SetFormalCharge(1)
        elif e in ("O", "S") and round(v) == 1:
            a.SetFormalCharge(-1)
        elif e == "N" and round(v) == 2 and not a.GetIsAromatic():
            a.SetFormalCharge(-1)
        elif e == "C" and round(v) == 3 and not a.GetIsAromatic():
            a.SetFormalCharge(-1)
        elif e == "B" and round(v) == 4:
            a.SetFormalCharge(-1)


def heavy_rmsd(mol_ref, coords_pred: np.ndarray) -> Tuple[float, float]:
    """
    (heavy-atom RMSD, all-atom RMSD) after optimal superposition, symmetry-aware
    (RDKit GetBestRMS enumerates graph automorphisms, so e.g. swapped equivalent
    O atoms of a carboxylate are not penalised).
    """
    from rdkit import Chem
    from rdkit.Chem import rdMolAlign
    from rdkit.Geometry import Point3D

    prb = Chem.Mol(mol_ref)
    conf = prb.GetConformer()
    for i, (x, y, z) in enumerate(coords_pred):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    heavy_ref, heavy_prb = Chem.RemoveHs(mol_ref), Chem.RemoveHs(prb)
    r_heavy = rdMolAlign.GetBestRMS(heavy_prb, heavy_ref, maxMatches=1000)
    r_all = rdMolAlign.GetBestRMS(prb, mol_ref, maxMatches=1000)
    return float(r_heavy), float(r_all)
