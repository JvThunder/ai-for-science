"""
Collect per-run results into one table: training (best val loss), local metrics
(summary.json) and global metrics (summary.csv) for each split evaluated.

    uv run python -m src.experiments.summarize --results results --out results/ablation_summary.csv
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("results/ablation_summary.csv"))
    a = ap.parse_args()
    rows = []
    for run in sorted(p for p in a.runs.iterdir() if p.is_dir()):
        r = {"run": run.name}
        log = run / "train.log"
        if log.exists():
            m = re.findall(r"Best validation loss: ([0-9.eE+-]+)", log.read_text(errors="ignore"))
            r["best_val_loss"] = float(m[-1]) if m else None
        for split in ("val", "test"):
            ls = a.results / "local" / split / run.name / "summary.json"
            if ls.exists():
                s = json.loads(ls.read_text())
                for k in ("distance_heavy", "theta_heavy", "dphi_heavy_wrapped", "torsion_heavy"):
                    if k in s:
                        r[f"{split}_{k}_mae"] = s[k]["mae"]
            gs = a.results / "global" / split / run.name / "summary.csv"
            if gs.exists():
                g = pd.read_csv(gs, index_col=0)
                for meth in ("graphchem3d", "graphchem3d_original"):
                    if meth in g.index:
                        for col in ("rmsd_heavy_median", "valid_all_frac", "connectivity_ok_frac", "clash_free_frac",
                                    "bond_outlier_frac_mean", "arom_subst_dev_median"):
                            if col in g.columns:
                                r[f"{split}_{meth}_{col}"] = g.loc[meth, col]
        rows.append(r)
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
