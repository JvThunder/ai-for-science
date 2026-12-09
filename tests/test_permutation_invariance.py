"""
Reviewer 1, comment 12: does the reconstruction depend on input atom ordering?

Reconstruct molecules under random atom permutations and compare (after
undoing the permutation and rigid Kabsch alignment). v2 with a model trained
with graph-canonical neighbour ordering should be invariant up to optimiser
noise; the test also records how much v1 varies, for the paper.

Needs a trained checkpoint: set GC3D_CKPT (default runs/d_torsion/...).
    uv run pytest tests/test_permutation_invariance.py -s -p no:cacheprovider --no-cov
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

CKPT = os.environ.get("GC3D_CKPT", str(ROOT / "runs/d_torsion/checkpoints/best_model.pt"))
SMILES = {
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "methyl_vs_ethyl": "CCC(C)(O)c1ccccc1",      # -CH3 and -CH2CH3 on one carbon (R2.8)
    "cyclohexane": "C1CCCCC1",
}


def kabsch_rmsd(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    return float(np.sqrt(((a @ r - b) ** 2).sum(1).mean()))


def permute(elements, bonds, perm):
    inv = np.argsort(perm)
    return [elements[p] for p in perm], [{"i": int(inv[b["i"]]), "j": int(inv[b["j"]]), "order": b["order"]}
                                         for b in bonds], inv


@pytest.fixture(scope="module")
def model():
    if not Path(CKPT).exists():
        pytest.skip(f"checkpoint not found: {CKPT}")
    from src.reconstruction.reconstruction import load_trained_model
    return load_trained_model(CKPT, str(ROOT / "config/config.yaml"))


@pytest.mark.parametrize("name", list(SMILES))
def test_v2_permutation_invariance(model, name):
    from src.reconstruction.pipeline import graph_from_smiles, reconstruct
    m, vocab, dev = model
    if not getattr(m, "canonical_order", False):
        pytest.skip("model trained without canonical neighbour ordering")
    el, b = graph_from_smiles(SMILES[name])
    ref, _ = reconstruct(m, el, b, vocab, dev, m.max_bonds)
    rng = np.random.default_rng(0)
    rmsds = []
    for _ in range(10):
        el2, b2, inv = permute(el, b, rng.permutation(len(el)))
        pos, _ = reconstruct(m, el2, b2, vocab, dev, m.max_bonds)
        rmsds.append(kabsch_rmsd(pos[inv], ref))
    print(f"\n{name}: v2 permutation RMSD max {max(rmsds):.4f} Å, mean {np.mean(rmsds):.4f} Å")
    assert max(rmsds) < 0.05


@pytest.mark.parametrize("name", list(SMILES))
def test_v1_permutation_sensitivity_report(model, name):
    """Not an assertion: documents how much the v1 path changes with atom order."""
    from src.reconstruction.pipeline import MolGraph, choose_start_atom, graph_from_smiles
    from src.reconstruction.reconstruction import reconstruct_from_center
    import torch
    m, vocab, dev = model
    el, b = graph_from_smiles(SMILES[name])

    def v1(el_, b_):
        g = MolGraph.from_bond_dicts(el_, b_, canonical=False)
        with torch.no_grad():
            return reconstruct_from_center(m, el_, b_, vocab, dev, m.max_bonds, choose_start_atom(g))[0]

    ref = v1(el, b)
    rng = np.random.default_rng(0)
    rmsds = []
    for _ in range(10):
        el2, b2, inv = permute(el, b, rng.permutation(len(el)))
        rmsds.append(kabsch_rmsd(v1(el2, b2)[inv], ref))
    print(f"\n{name}: v1 permutation RMSD max {max(rmsds):.3f} Å, mean {np.mean(rmsds):.3f} Å")
