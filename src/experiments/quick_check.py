"""
Quick, comparable health check of trained checkpoints (training-regime tests, F28/F29).

For each checkpoint:
  1. local metrics on the WHOLE validation fold (same code the trainer uses);
  2. per-bond-type distance MAE on train and val molecules that contain rare
     elements (C–Cl, C–S fitted on the training set? → under-fitting test);
  3. reconstruction (placement + refinement, default weights) on the first N val molecules:
     validity fractions and median heavy-atom RMSD to DFT. No stereo tags, so every model gets the same input.

    uv run python -m src.experiments.quick_check runs/{original,training_fixes,graphchem3d}/checkpoints/best_model.pt \
        --n-recon 300 --out results/ladder/val/quick_check.csv
"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

TYPES = ["C-H", "C-C", "C-O", "C-N", "C-Cl", "C-S"]


def per_type_mae(model, vocab, dev, mols, R):
    st = defaultdict(list)
    for cid, el, b, x in mols:
        g = R.MolGraph.from_bond_dicts(el, b, canonical=getattr(model, "canonical_order", False))
        if getattr(model, "edge_features", "basic") == "rich":
            g.use_rich_edges()
        pred = R.predict_all_bonds(model, g, vocab, dev, model.max_bonds)
        for i, j, o in g.bonds:
            k = "-".join(sorted([el[i], el[j]]))
            if o == 1.0 and k in TYPES:
                st[k].append(abs(R.bond_length(pred, i, j) - np.linalg.norm(x[i] - x[j])))
    return {k: float(np.mean(v)) for k, v in st.items()}


def dphi_slot_metrics(model, ds, dev, n_batches=4):
    """Δφ MAE over slots >= 1 (slot 0 is 0 by definition), plain and
    mirror-invariant (per centre: min over label / 360°−label for all slots; at centres whose handedness the
    model was given (stereo input) the label only, as in the loss), the old everywhere-mirror-invariant value,
    Δφ at those stereocentres alone, plus θ MAE. Same molecules for every checkpoint (first val batches)."""
    from torch_geometric.loader import DataLoader
    ds.current_file_idx = -1
    from src.train.train_loop import _set_file
    _set_file(ds, 0)
    plain, mirror, mirror_all, theta, n, st_err, st_n = 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0
    for k, b in enumerate(DataLoader(ds, batch_size=1024)):
        if k >= n_batches:
            break
        b = b.to(dev)
        with torch.no_grad():
            out = model(b)
        known_a = getattr(b, "stereo_a", None)
        known_b = getattr(b, "stereo_b", None)
        for g, tg, mk, kn in ((out[1], b.target_geometry_a, b.bond_mask_a, known_a),
                              (out[2], b.target_geometry_b, b.bond_mask_b, known_b)):
            tg = tg.view(-1, model.max_bonds, 2)
            mk = mk.view(-1, model.max_bonds).clone()
            mk[:, 0] = 0
            e1 = (torch.remainder(g[:, :, 1] - tg[:, :, 1] + 180, 360) - 180).abs() * mk
            e2 = (torch.remainder(g[:, :, 1] + tg[:, :, 1] + 180, 360) - 180).abs() * mk
            plain += e1.sum().item()
            best = torch.minimum(e1.sum(1), e2.sum(1))
            mirror_all += best.sum().item()
            kn = torch.zeros(e1.shape[0], device=e1.device) if kn is None else kn.view(-1).float()
            mirror += torch.where(kn > 0.5, e1.sum(1), best).sum().item()
            st_err += (e1.sum(1) * (kn > 0.5)).sum().item()
            st_n += (mk.sum(1) * (kn > 0.5)).sum().item()
            theta += ((g[:, :, 0] - tg[:, :, 0]).abs() * mk).sum().item()
            n += mk.sum().item()
    return {"val_dphi_slots_mae": plain / n, "val_dphi_slots_mae_mirror_inv": mirror / n,
            "val_dphi_slots_mae_mirror_inv_everywhere": mirror_all / n,
            "val_dphi_stereocentres_mae": st_err / st_n if st_n else float("nan"),
            "val_theta_slots_mae": theta / n}


def pick(mols_iter, n, need_rare=False):
    out = []
    for m in mols_iter:
        if need_rare and not ({"Cl", "S"} & set(m[1])):
            continue
        out.append(m)
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--n-recon", type=int, default=100)
    ap.add_argument("--n-rare", type=int, default=120)
    ap.add_argument("--w-planar", type=float, default=0.0, help="planarity restraint weight (0 = off, the default)")
    ap.add_argument("--out", type=Path, default=Path("results/quick_check.csv"))
    a = ap.parse_args()

    from src.evaluation import validity
    from src.evaluation.global_eval import aromatic_rings
    from src.evaluation.molio import heavy_rmsd, iter_split_molecules, to_rdkit
    from src.reconstruction import pipeline as R
    from src.reconstruction.reconstruction import load_trained_model
    from src.train.train_loop import validate_all_files
    from src.utils.dataset import MultiFileStreamingDataset

    rows = []
    for ck in a.checkpoints:
        cfg = torch.load(ck, weights_only=False, map_location="cpu")["config"]
        d = cfg["data"]
        split = json.load(open(d["split_file"]))
        fold = d.get("current_fold", 1)
        val_c = set(split["folds"][fold])
        tr_c = set(c for f, cs in enumerate(split["folds"]) if f != fold for c in cs)
        model, vocab, dev = load_trained_model(ck, "config/config.yaml")
        row = {"checkpoint": ck}

        ds = MultiFileStreamingDataset(
            file_paths=sorted(glob.glob(f"{d['train_folder']}/*.csv")), element_to_idx=vocab,
            max_bonds=model.max_bonds, training=False, split="val", current_fold=fold,
            kfold=d.get("kfold", 5), split_file=d["split_file"], subgraph_depth=d.get("subgraph_depth", 1),
            canonical_order=d.get("canonical_neighbor_order", False), tie_order=d.get("tie_order", "index"),
            edge_features=d.get("edge_features", "basic"))
        ev = validate_all_files(model, ds, dev, cfg, dict(batch_size=128, num_workers=4))
        row.update({f"val_{k}": ev.get(k) for k in
                    ("distance_mae", "distance_rmse", "theta_mae_deg", "dphi_mae_deg", "torsion_loss")})

        row.update(dphi_slot_metrics(model, ds, dev))

        for name, cids in (("train", tr_c), ("val", val_c)):
            mols = pick(iter_split_molecules(d["train_folder"], cids), a.n_rare, need_rare=True)
            for k, v in per_type_mae(model, vocab, dev, mols, R).items():
                row[f"{name}_mae_{k}"] = v

        res = []
        for cid, el, b, dft in pick(iter_split_molecules(d["train_folder"], val_c), a.n_recon):
            g = R.MolGraph.from_bond_dicts(el, b, canonical=getattr(model, "canonical_order", False))
            if getattr(model, "edge_features", "basic") == "rich":
                g.use_rich_edges()
            pred = R.predict_all_bonds(model, g, vocab, dev, model.max_bonds)
            p1, _ = R.place_atoms(g, pred)
            # same refinement as reconstruct() (planarity restraint off by default; --w-planar 0.1 = on)
            pos = R.refine(g, pred, p1, use_torsion=getattr(model, "use_torsion", False), w_planar=a.w_planar)
            mol = to_rdkit(el, b, dft)
            v = validity.check(el, b, pos, aromatic_rings(mol) if mol else None)
            res.append(dict(valid=v["valid_all"], conn=v["connectivity_ok"], bond_ok=v["bond_outliers"] == 0,
                            arom_dev=v.get("arom_substituent_max_dev", np.nan), clash_free=v["clashes"] == 0,
                            rmsd=heavy_rmsd(mol, pos)[0] if mol is not None else np.nan))
        r = pd.DataFrame(res)
        row.update(recon_valid=r.valid.mean(), recon_conn=r.conn.mean(), recon_bond_ok=r.bond_ok.mean(),
                   recon_arom_dev_median=r.arom_dev.median(), recon_clash_free=r.clash_free.mean(),
                   recon_rmsd_median=r.rmsd.median())
        rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 250)
    print(df.set_index("checkpoint").T.round(4).to_string())


if __name__ == "__main__":
    main()
