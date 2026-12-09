"""LaTeX rows of the training-ladder table from a quick_check CSV of the ladder runs (val fold 1).

    uv run python -m src.analysis.ladder_table results/ladder/val/quick_check.csv --out results/ladder/val/ladder_table.tex
"""
import argparse
from pathlib import Path

import pandas as pd

from src.experiments.run_matrix import DESCRIPTION, LADDER

COLS = [("val_distance_mae", "{:.4f}"), ("val_theta_slots_mae", "{:.2f}"), ("val_dphi_slots_mae_mirror_inv", "{:.2f}"),
        ("recon_valid", "{:.3f}"), ("recon_arom_dev_median", "{:.3f}"), ("recon_clash_free", "{:.3f}"),
        ("recon_rmsd_median", "{:.2f}")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    df["run"] = df["checkpoint"].str.split("/").str[-3]       # runs/<name>/checkpoints/best_model.pt
    df = df.set_index("run")
    tex = lambda s: s.replace("_", r"\_").replace("Δφ", r"$\Delta\phi$")
    lines = []
    for run in LADDER:
        if run not in df.index:
            continue
        r = df.loc[run]
        row = rf"\code{{{tex(run)}}} & {tex(DESCRIPTION[run])} & " + " & ".join(f.format(r[c]) for c, f in COLS) + r" \\"
        lines.append((r"\rowcolor{NavyBlue!8}" if run == "graphchem3d" else "") + row)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(lines) + "\n")
    print(a.out.read_text())


if __name__ == "__main__":
    main()
