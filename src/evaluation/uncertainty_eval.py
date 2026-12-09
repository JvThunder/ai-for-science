"""
Does GraphChem3D know when it is wrong?  Evaluates the Laplace uncertainty heads (model.uncertainty)
from the per-bond / per-angle tables written by local_metrics.py (columns sigma, theta_sigma, dphi_sigma).

* calibration: a Laplace(0, b) residual satisfies P(|r| <= b·ln(1/(1−p))) = p, so for each nominal
  level p the observed fraction inside that interval should be ≈ p (reliability table);
* ranking: Spearman ρ between predicted scale and absolute error;
* selective prediction: MAE of the most-confident x % of predictions (x = 100 … 10), next to the
  oracle (sorted by the true error) and random order (= overall MAE);
* per molecule (with --global-csv): mean predicted scale vs final-structure RMSD, and the RMSD of the
  most-confident fraction of molecules.

Δφ uses the mirror-invariant error (F32) and excludes slot 0.

    uv run python -m src.evaluation.uncertainty_eval --local results/local/val/m_uncertainty \
        [--global-csv results/global/val/m_uncertainty/global_eval.csv --method graphchem3d_dg] --out results/uncertainty/val/m_uncertainty
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

LEVELS = (0.5, 0.68, 0.8, 0.9, 0.95)
COVER = (1.0, 0.9, 0.75, 0.5, 0.25, 0.1)


def analyse(err, sig, name):
    m = np.isfinite(err) & np.isfinite(sig)
    err, sig = np.asarray(err)[m], np.asarray(sig)[m]
    row = dict(quantity=name, n=len(err), mae=err.mean(), median_sigma=float(np.median(sig)), frac_sigma_gt_100x_median=float(np.mean(sig > 100 * np.median(sig))),
               nll=float(np.mean(err / sig + np.log(2 * sig))), spearman=spearmanr(sig, err)[0])
    for p in LEVELS:
        row[f"cov@{p}"] = float(np.mean(err <= sig * np.log(1 / (1 - p))))
    sel = []
    by_sig, by_err = np.argsort(sig), np.argsort(err)
    for c in COVER:
        k = max(1, int(round(c * len(err))))
        sel.append(dict(quantity=name, coverage=c, mae_by_sigma=err[by_sig[:k]].mean(),
                        mae_oracle=err[by_err[:k]].mean(), mae_random=err.mean()))
    # area under the selective-risk curve, normalised: 0 = oracle, 1 = random
    cs = np.arange(1, len(err) + 1)
    risk_s, risk_o = np.cumsum(err[by_sig]) / cs, np.cumsum(err[by_err]) / cs
    row["aurc_rel"] = float((risk_s.mean() - risk_o.mean()) / max(err.mean() - risk_o.mean(), 1e-12))
    return row, sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", type=Path, required=True)
    ap.add_argument("--global-csv", type=Path, default=None)
    ap.add_argument("--method", default="graphchem3d_dg")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    bonds = pd.read_csv(a.local / "bond_errors.csv")
    ang = pd.read_csv(a.local / "angle_errors.csv")
    if "sigma" not in bonds:
        raise SystemExit("no sigma columns: evaluate a model trained with model.uncertainty")
    dphi = ang[ang.slot > 0]
    rows, sels = [], []
    for name, err, sig in (("distance_A", bonds.abs_err, bonds.sigma),
                           ("distance_heavy_A", bonds.abs_err[bonds.heavy], bonds.sigma[bonds.heavy]),
                           ("theta_deg", ang.theta_abs_err, ang.theta_sigma),
                           ("theta_heavy_deg", ang.theta_abs_err[ang.heavy], ang.theta_sigma[ang.heavy]),
                           ("dphi_mirror_inv_deg", dphi.dphi_abs_err_mirror_inv, dphi.dphi_sigma),
                           ("dphi_heavy_mirror_inv_deg", dphi.dphi_abs_err_mirror_inv[dphi.heavy],
                            dphi.dphi_sigma[dphi.heavy])):
        r, s = analyse(err.to_numpy(), sig.to_numpy(), name)
        rows.append(r)
        sels += s
    a.out.mkdir(parents=True, exist_ok=True)
    calib, sel = pd.DataFrame(rows), pd.DataFrame(sels)
    calib.to_csv(a.out / "calibration.csv", index=False)
    sel.to_csv(a.out / "selective.csv", index=False)
    pd.set_option("display.width", 250)
    print(calib.round(4).to_string(index=False))
    print(sel.round(4).to_string(index=False))

    if a.global_csv is not None:
        g = pd.read_csv(a.global_csv)
        g = g[g.method == a.method]
        rcol = "rmsd_heavy" if "rmsd_heavy" in g else [c for c in g if c.startswith("rmsd")][0]
        hb = bonds[bonds.heavy].groupby("cid").sigma.mean().rename("mol_sigma_dist")
        ht = ang[ang.heavy].groupby("cid").theta_sigma.mean().rename("mol_sigma_theta")
        hp = dphi[dphi.heavy].groupby("cid").dphi_sigma.mean().rename("mol_sigma_dphi")
        m = g[["cid", rcol]].merge(pd.concat([hb, ht, hp], axis=1), left_on="cid", right_index=True).dropna()
        out = dict(method=a.method, n=len(m))
        mol_sel = []
        for c in ("mol_sigma_dist", "mol_sigma_theta", "mol_sigma_dphi"):
            out[f"spearman_{c}_vs_rmsd"] = spearmanr(m[c], m[rcol])[0]
            order = np.argsort(m[c].to_numpy())
            for cov in COVER:
                k = max(1, int(round(cov * len(m))))
                mol_sel.append(dict(score=c, coverage=cov, rmsd_median=float(np.median(m[rcol].to_numpy()[order[:k]])),
                                    rmsd_mean=float(m[rcol].to_numpy()[order[:k]].mean())))
        m.to_csv(a.out / "per_molecule.csv", index=False)
        pd.DataFrame(mol_sel).to_csv(a.out / "selective_molecules.csv", index=False)
        # failure flagging: does the molecule's largest predicted σ detect an invalid final structure?
        # baselines: molecule size (n_atoms) and, as an oracle ceiling, the largest true bond error.
        from scipy.stats import rankdata

        def roc_auc_score(y, x):   # Mann–Whitney U / (n_pos · n_neg), ties averaged
            y, r = np.asarray(y, bool), rankdata(np.asarray(x, float))
            n1 = y.sum()
            return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))
        f = pd.DataFrame({"max_sigma_dist": bonds.groupby("cid").sigma.max(),
                          "max_sigma_theta": ang.groupby("cid").theta_sigma.max(),
                          "oracle_max_bond_err": bonds.groupby("cid").abs_err.max()})
        v = g[["cid", "valid_all", "n_atoms"]].merge(f, left_on="cid", right_index=True).dropna()
        y = ~v.valid_all.astype(bool)
        out["invalid_n"], out["invalid_of"] = int(y.sum()), len(v)
        if 0 < y.sum() < len(v):
            for c in ("max_sigma_dist", "max_sigma_theta", "n_atoms", "oracle_max_bond_err"):
                out[f"auroc_invalid_{c}"] = roc_auc_score(y, v[c])
        (a.out / "per_molecule_summary.json").write_text(json.dumps(out, indent=1, default=float))
        print(json.dumps(out, indent=1, default=float))
        print(pd.DataFrame(mol_sel).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
