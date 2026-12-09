"""
Stereo input (data.stereo_input / model.use_chirality): the handedness fed to the model at inference
(MolGraph.parity, from RDKit chiral tags) must equal the one used in training (geometry.slot_parity on
the DFT geometry, in the model's slot order). Checked on validation molecules.

    uv run pytest tests/test_stereo_parity.py -s --no-cov -p no:cacheprovider
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "utils"))

N_MOL = int(os.environ.get("GC3D_STEREO_N", "200"))


def test_ccw_sign_from_embedding():
    """_CCW_SIGN: sign of (n0-c)·((n1-c)×(n2-c)) for a CCW-tagged centre, from embedded conformers."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from src.reconstruction.pipeline import _CCW_SIGN
    for smi in ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "F[C@](Cl)(Br)I", "O[C@@H]1CCCC[C@H]1N"):
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        assert AllChem.EmbedMolecule(m, randomSeed=1) == 0
        P = m.GetConformer().GetPositions()
        for a in m.GetAtoms():
            t = a.GetChiralTag()
            if t not in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
                continue
            c = a.GetIdx()
            n = [b.GetOtherAtomIdx(c) for b in a.GetBonds()]
            v = np.dot(P[n[0]] - P[c], np.cross(P[n[1]] - P[c], P[n[2]] - P[c]))
            want = _CCW_SIGN if t == Chem.ChiralType.CHI_TETRAHEDRAL_CCW else -_CCW_SIGN
            assert np.sign(v) == want, (smi, c, v)


def test_inference_parity_matches_training_label():
    """For every stereocentre c and every neighbour r of it, in val molecules: MolGraph.parity(c, r)
    (tags only, no coordinates) == slot_parity on the DFT geometry with the same slot order."""
    import torch
    from geometry import slot_parity
    from src.evaluation.molio import iter_split_molecules, to_rdkit
    from src.evaluation.molio import stereo_labels
    from src.reconstruction.pipeline import MolGraph
    split = json.load(open(ROOT / "splits" / "split_seed42.json"))
    val = set(split["folds"][1])
    n_centres = n_checks = n_bad = n_tied = 0
    for k, (cid, el, b, dft) in enumerate(iter_split_molecules(str(ROOT / "Database_final"), val)):
        if k >= N_MOL:
            break
        ref = to_rdkit(el, b, dft)
        if ref is None:
            continue
        st, atoms, _ = stereo_labels(ref)
        if not atoms:
            continue
        g = MolGraph.from_bond_dicts(el, b, canonical=True)
        g.set_stereo_from_mol(st)
        P = np.asarray(dft, float)
        for c in g.chiral:
            n_centres += 1
            for r in g.adjacency[c]:
                s = g.sorted_neighbors(c, exclude=r)
                got = g.parity(c, r)
                if got == 0:          # tied slot order: no stereo input (same rule as training)
                    n_tied += 1
                    continue
                want = slot_parity(P, c, r, s[0], s[1])
                n_checks += 1
                n_bad += int(want != got)
    print(f"\n{n_centres} stereocentres, {n_checks} (centre, reference) checks, {n_bad} mismatches, {n_tied} tied (no input)")
    assert n_centres > 20
    # Tags and slot parity agree for any proper tetrahedron. A strongly distorted centre (in the first
    # 200 val molecules: one, CID 425516, triple volumes of mixed sign) has no single handedness.
    assert n_bad <= 0.01 * n_checks
