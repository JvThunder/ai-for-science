"""
Is stereochemistry worth passing in?  VALIDATION only (checkpoint's own val fold).

Stereo tags (R/S, E/Z) are taken from the DFT reference geometry (RDKit AssignStereochemistryFrom3D),
which is equivalent to giving an isomeric SMILES as input. Methods, each with and without stereo:
ETKDG, and graphchem3d_dg (stereo tags passed to the distance-geometry embedding; the model itself is
unchanged). Reports heavy-atom RMSD (no reflection allowed), validity, and the fraction of
stereo elements reproduced (CIP labels / E-Z of the output vs the reference), split by whether the
molecule has any stereo element.

    uv run python -m src.experiments.stereo_input --checkpoint runs/graphchem3d/checkpoints/best_model.pt \
        --n 300 --out results/stereo_input/val/graphchem3d
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def stereo_labels(mol):
    """{atom: R/S} and {(i, j): E/Z} of a 3D mol."""
    from rdkit import Chem
    m = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(m)
    atoms = dict(Chem.FindMolChiralCenters(m, includeUnassigned=False, useLegacyImplementation=False))
    bonds = {(b.GetBeginAtomIdx(), b.GetEndAtomIdx()): str(b.GetStereo()) for b in m.GetBonds()
             if b.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ)}
    return m, atoms, bonds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--methods", nargs="+", default=["etkdg", "graphchem3d_dg"],
                    choices=["etkdg", "graphchem3d_dg", "graphchem3d"],
                    help="graphchem3d = placement + refinement (default pipeline); with a stereo-input model "
                         "(data.stereo_input) the stereo tags also go into the model's predictions")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import torch
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from src.evaluation import validity
    from src.evaluation.global_eval import aromatic_rings
    from src.evaluation.molio import heavy_rmsd, iter_split_molecules, to_rdkit
    from src.reconstruction import pipeline as R
    from src.reconstruction.reconstruction import load_trained_model

    model, vocab, dev = load_trained_model(a.checkpoint, a.config)
    fold = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["config"]["data"].get("current_fold", 1)
    val = set(json.load(open("splits/split_seed42.json"))["folds"][fold])

    def with_coords(mol, pos):
        m = Chem.Mol(mol)
        m.RemoveAllConformers()
        conf = Chem.Conformer(m.GetNumAtoms())
        for i, p in enumerate(pos):
            conf.SetAtomPosition(i, [float(x) for x in p])
        m.AddConformer(conf, assignId=True)
        return m

    rows = []
    for k, (cid, el, b, dft) in enumerate(iter_split_molecules("Database_final", val)):
        if k >= a.n:
            break
        ref = to_rdkit(el, b, dft)
        if ref is None:
            continue
        ref_st, ref_atoms, ref_bonds = stereo_labels(ref)
        has = bool(ref_atoms or ref_bonds)
        rings = aromatic_rings(ref)
        for method in a.methods:
            for stereo in (False, True):
                if method == "etkdg":
                    m = Chem.Mol(ref_st if stereo else to_rdkit(el, b))
                    m.RemoveAllConformers()
                    prm = AllChem.ETKDGv3()
                    prm.randomSeed = 42
                    if AllChem.EmbedMolecule(m, prm) != 0:
                        prm.useRandomCoords = True
                        if AllChem.EmbedMolecule(m, prm) != 0:
                            continue
                    pos = m.GetConformer().GetPositions()
                elif method == "graphchem3d_dg":
                    pos, _ = R.reconstruct_dg(model, el, b, vocab, dev, model.max_bonds,
                                              stereo_mol=ref_st if stereo else None)
                else:
                    pos, _ = R.reconstruct(model, el, b, vocab, dev, model.max_bonds,
                                           stereo_mol=ref_st if stereo else None)
                _, out_atoms, out_bonds = stereo_labels(with_coords(ref, pos))
                n_el = len(ref_atoms) + len(ref_bonds)
                ok = sum(out_atoms.get(i) == c for i, c in ref_atoms.items()) + \
                    sum(out_bonds.get(ij) == s for ij, s in ref_bonds.items())
                v = validity.check(el, b, pos, rings)
                rows.append(dict(cid=cid, method=method, stereo_input=stereo, has_stereo=has,
                                 n_stereo_elements=n_el, stereo_correct=(ok / n_el) if n_el else np.nan,
                                 rmsd_heavy=heavy_rmsd(ref, pos)[0], valid=v["valid_all"]))
        if k % 50 == 0:
            print(k, flush=True)
    d = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out / "stereo_input.csv", index=False)
    s = d.groupby(["method", "stereo_input", "has_stereo"]).agg(
        n=("cid", "size"), rmsd_median=("rmsd_heavy", "median"), rmsd_mean=("rmsd_heavy", "mean"),
        valid=("valid", "mean"), stereo_correct=("stereo_correct", "mean"))
    s.to_csv(a.out / "summary.csv")
    pd.set_option("display.width", 200)
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
