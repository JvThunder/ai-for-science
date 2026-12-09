"""
Local (per-bond) geometry errors on the held-out TEST split — replaces Tables 1-3.

Differences from the original ``archive/src/metrics_calculation.py`` (PLAN.md F2, F16, R1.15):
* evaluates only CIDs in the split file's ``test`` list (v1 used every CSV row,
  i.e. mostly training molecules);
* builds targets with the *training* dataset class, so slot order / canonical
  ranks / torsion targets are identical to training;
* Δφ and torsion errors are periodic (shortest way round the circle);
* writes **every** bond / angle type to CSV (for the SI), with counts, so tables
  in the paper can be any documented subset (e.g. top-N by count) of the full set.

Outputs in --out:
  bond_errors.csv   one row per (bond, orientation): cid, types, true/pred distance
  angle_errors.csv  one row per slot: θ and Δφ true/pred/abs error, labels
  torsion_errors.csv one row per bond with a defined torsion
  summary.json      overall MAE/RMSE (all atoms and heavy atoms only)
  by_bond_type.csv, by_angle_type.csv  grouped tables (ALL types, sorted by count)

Usage::

    uv run python -m src.evaluation.local_metrics --checkpoint runs/d_torsion/checkpoints/best_model.pt \
        --out results/local/d_torsion
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "utils"))
sys.path.insert(0, str(ROOT))
from src.reconstruction.reconstruction import load_trained_model  # noqa: E402
from src.utils.dataset import MultiFileStreamingDataset  # noqa: E402

ORDER_OF_TYPE = {0: 1.0, 1: 1.5, 2: 2.0, 3: 3.0}


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def _mol_tables(ds):
    """cid -> (elements, {(i,j): order}) for the molecules of the current file."""
    from src.utils.dataset import GEOMETRY_COLUMN, parse_pubchem_data, parse_xyz_string
    out = {}
    for chunk in pd.read_csv(ds.current_file, chunksize=5000, low_memory=False):
        for _, row in chunk.iterrows():
            cid = int(row["cid"])
            if cid not in ds.allowed_cids:
                continue
            coords, _ = parse_xyz_string(row[GEOMETRY_COLUMN])
            _, elements, bonds = parse_pubchem_data(row, coords)
            orders = {}
            for b in bonds:
                orders[(b["i"], b["j"])] = orders[(b["j"], b["i"])] = float(b.get("order", 1.0))
            out[cid] = (elements, orders)
    return out


def fmt(o):
    return f"{o:.1f}"


@torch.no_grad()
def evaluate(model, element_to_idx, device, cfg, split_file, split, csv_dir, batch_size=512):
    files = sorted(str(p) for p in Path(csv_dir).glob("*.csv"))
    use_t = getattr(model, "use_torsion", False)
    bond_rows, angle_rows, tors_rows = [], [], []
    centre_id = 0        # one id per (bond query, side): the unit of the mirror-invariant Δφ
    for fidx, f in enumerate(files):
        ds = MultiFileStreamingDataset(
            [f], element_to_idx, max_bonds=cfg["data"]["max_bonds"], training=False,
            split=split, split_file=split_file, current_fold=cfg["data"].get("current_fold", 0),
            subgraph_depth=getattr(model, "subgraph_depth", 1),
            canonical_order=getattr(model, "canonical_order", False),
            tie_order=getattr(model, "tie_order", "index"), chunk_size=10000,
            edge_features=getattr(model, "edge_features", "basic"),          # F39: was not passed
            stereo_input=getattr(model, "stereo_input", False))
        if len(ds) == 0:
            continue
        mols = _mol_tables(ds)
        for data in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4):
            data = data.to(device)
            res = model(data, return_torsion=True) if use_t else model(data)
            dist, ga, gb = res[0].view(-1), res[1], res[2]
            B, K = ga.shape[0], ga.shape[1]
            cid = data.cid.view(-1).tolist()
            aa, bb = data.atom_a.view(-1).tolist(), data.atom_b.view(-1).tolist()
            tdist = data.target_distance.view(-1).tolist()
            st_a = data.stereo_a.view(-1).tolist() if hasattr(data, "stereo_a") else [0.0] * B
            st_b = data.stereo_b.view(-1).tolist() if hasattr(data, "stereo_b") else [0.0] * B
            sa = data.slot_nbrs_a.view(B, K).tolist()
            sb = data.slot_nbrs_b.view(B, K).tolist()
            tga = data.target_geometry_a.view(B, K, 2).cpu().numpy()
            tgb = data.target_geometry_b.view(B, K, 2).cpu().numpy()
            pga, pgb = ga.cpu().numpy(), gb.cpu().numpy()
            pdist = dist.tolist()
            unc = model.last_uncertainty if getattr(model, "uncertainty", False) else None
            if unc is not None:
                ud = unc["dist"].view(-1).tolist()
                uga, ugb = unc["geom_a"].cpu().numpy(), unc["geom_b"].cpu().numpy()
            for q in range(B):
                el, orders = mols[cid[q]]
                a, b = aa[q], bb[q]
                oab = orders.get((a, b), 1.0)
                pair = "–".join(sorted([el[a], el[b]]))
                heavy_bond = el[a] != "H" and el[b] != "H"
                bond_rows.append(dict(cid=cid[q], bond_type=f"{pair} ({fmt(oab)})", heavy=heavy_bond,
                                      true=tdist[q], pred=pdist[q],
                                      **({"sigma": ud[q]} if unc is not None else {})))
                sides = ((a, b, sa[q], tga[q], pga[q], uga[q] if unc is not None else None, st_a[q]),
                         (b, a, sb[q], tgb[q], pgb[q], ugb[q] if unc is not None else None, st_b[q]))
                for center, ref, slots, tg, pg, us, stc in sides:
                    centre_id += 1
                    for k, nb in enumerate(slots):
                        if nb < 0:
                            break
                        o2 = orders.get((center, nb), 1.0)
                        angle_rows.append(dict(
                            cid=cid[q], slot=k, centre=centre_id, centre_atom=int(center), ref_atom=int(ref),
                            stereo_input_centre=bool(stc),
                            angle_type=f"{el[ref]}–{el[center]}–{el[nb]} ({fmt(orders.get((center, ref), 1.0))}–{fmt(o2)})",
                            heavy=(el[ref] != "H" and el[center] != "H" and el[nb] != "H"),
                            rotatable_ref_bond=(orders.get((center, ref), 1.0) == 1.0),
                            theta_true=float(tg[k, 0]), theta_pred=float(pg[k, 0]),
                            dphi_true=float(tg[k, 1]), dphi_pred=float(pg[k, 1]),
                            **({"theta_sigma": float(us[k, 0]), "dphi_sigma": float(us[k, 1])}
                               if us is not None else {})))
            if use_t:
                tt = data.target_torsion.view(-1).tolist()
                tm = data.torsion_mask.view(-1).tolist()
                from src.utils.model import torsion_to_deg
                tp = torsion_to_deg(res[3]).view(-1).tolist()
                for q in range(B):
                    if tm[q] > 0:
                        el, orders = mols[cid[q]]
                        a, b = aa[q], bb[q]
                        tors_rows.append(dict(cid=cid[q],
                                              bond_type=f"{'–'.join(sorted([el[a], el[b]]))} ({fmt(orders.get((a, b), 1.0))})",
                                              heavy=el[a] != "H" and el[b] != "H",
                                              true=tt[q], pred=tp[q]))
        print(f"[{fidx + 1}/{len(files)}] {Path(f).name}: {len(bond_rows)} bonds so far")
    bonds = pd.DataFrame(bond_rows)
    bonds["abs_err"] = (bonds.pred - bonds.true).abs()
    angles = pd.DataFrame(angle_rows)
    angles["theta_abs_err"] = (angles.theta_pred - angles.theta_true).abs()
    angles["dphi_abs_err_wrapped"] = wrap(angles.dphi_pred - angles.dphi_true).abs()
    angles["dphi_abs_err_linear_v1"] = (angles.dphi_pred - angles.dphi_true).abs()
    # Mirror-invariant Δφ (F32): a stereo-free graph does not fix a centre's handedness, so per centre
    # take whichever of label / mirror label (360° − Δφ, all slots) fits better. Slot 0 is excluded.
    # Same rule as the loss: at centres whose handedness the model was given (stereo input), the label only
    # (dphi_abs_err_mirror_inv). dphi_abs_err_mirror_inv_everywhere forgives the mirror at every centre, the
    # definition used for numbers reported before 2026-12-09.
    e_mir = wrap(angles.dphi_pred + angles.dphi_true).abs()
    s0 = angles.slot > 0
    tot = pd.DataFrame({"c": angles.centre, "e": angles.dphi_abs_err_wrapped.where(s0, 0.0),
                        "m": e_mir.where(s0, 0.0)}).groupby("c")[["e", "m"]].transform("sum")
    angles["dphi_abs_err_mirror_inv_everywhere"] = angles.dphi_abs_err_wrapped.where(tot.e <= tot.m, e_mir)
    angles["dphi_abs_err_mirror_inv"] = angles.dphi_abs_err_wrapped.where(
        (tot.e <= tot.m) | angles.stereo_input_centre, e_mir)
    # slot 0 has Δφ ≡ 0 by definition → exclude from Δφ statistics
    tors = pd.DataFrame(tors_rows)
    if len(tors):
        tors["abs_err"] = wrap(tors.pred - tors.true).abs()
    return bonds, angles, tors


def stats(x):
    x = np.asarray(x, dtype=float)
    return dict(n=int(x.size), mae=float(np.mean(x)) if x.size else None,
                rmse=float(np.sqrt(np.mean(x ** 2))) if x.size else None)


def summarise(bonds, angles, tors, out: Path):
    dphi = angles[angles.slot > 0]
    s = {
        "distance_all": stats(bonds.abs_err), "distance_heavy": stats(bonds[bonds.heavy].abs_err),
        "theta_all": stats(angles.theta_abs_err), "theta_heavy": stats(angles[angles.heavy].theta_abs_err),
        "dphi_all_wrapped": stats(dphi.dphi_abs_err_wrapped),
        "dphi_heavy_wrapped": stats(dphi[dphi.heavy].dphi_abs_err_wrapped),
        "dphi_all_mirror_inv": stats(dphi.dphi_abs_err_mirror_inv),
        "dphi_heavy_mirror_inv": stats(dphi[dphi.heavy].dphi_abs_err_mirror_inv),
        "dphi_all_mirror_inv_everywhere": stats(dphi.dphi_abs_err_mirror_inv_everywhere),
        "dphi_stereocentres": stats(dphi[dphi.stereo_input_centre].dphi_abs_err_wrapped),
        "n_stereocentre_slots": int(dphi.stereo_input_centre.sum()),
        "dphi_heavy_linear_v1_definition": stats(dphi[dphi.heavy].dphi_abs_err_linear_v1),
        "dphi_heavy_rotatable_ref": stats(dphi[dphi.heavy & dphi.rotatable_ref_bond].dphi_abs_err_wrapped),
        "dphi_heavy_rigid_ref": stats(dphi[dphi.heavy & ~dphi.rotatable_ref_bond].dphi_abs_err_wrapped),
    }
    if len(tors):
        s["torsion_all"] = stats(tors.abs_err)
        s["torsion_heavy"] = stats(tors[tors.heavy].abs_err)
    (out / "summary.json").write_text(json.dumps(s, indent=1))

    def grp(df, key, col):
        g = df.groupby(key)[col]
        t = pd.DataFrame({"count": g.size(), "mae": g.mean(), "rmse": g.apply(lambda v: float(np.sqrt(np.mean(v ** 2))))})
        return t.sort_values("count", ascending=False)

    grp(bonds, "bond_type", "abs_err").to_csv(out / "by_bond_type.csv")
    th = grp(angles, "angle_type", "theta_abs_err").add_prefix("theta_")
    ph = grp(dphi, "angle_type", "dphi_abs_err_wrapped").add_prefix("dphi_")
    ph = ph.join(grp(dphi, "angle_type", "dphi_abs_err_mirror_inv")[["mae"]].add_prefix("dphi_mirror_inv_"))
    th.join(ph, how="left").to_csv(out / "by_angle_type.csv")
    if len(tors):
        grp(tors, "bond_type", "abs_err").to_csv(out / "by_bond_type_torsion.csv")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    ap.add_argument("--split-file", default="splits/split_seed42.json")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--csv-dir", default="Database_final")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    model, vocab, device = load_trained_model(str(args.checkpoint), str(args.config))
    cfg = torch.load(args.checkpoint, map_location="cpu", weights_only=False).get("config", {})
    args.out.mkdir(parents=True, exist_ok=True)
    bonds, angles, tors = evaluate(model, vocab, device, cfg, args.split_file, args.split, args.csv_dir)
    bonds.to_csv(args.out / "bond_errors.csv", index=False)
    angles.to_csv(args.out / "angle_errors.csv", index=False)
    if len(tors):
        tors.to_csv(args.out / "torsion_errors.csv", index=False)
    s = summarise(bonds, angles, tors, args.out)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
