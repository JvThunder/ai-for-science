"""
Plot the benchmark (replacement for Fig. 6 of the first submission) and fit scaling exponents.

Rules (R1.17): every method on the same molecules; only measured points are drawn; a power law
T = a·B^k is fitted per method *only over its own measured range* (molecules with ≥ --min-bonds-fit
bonds, all polymer families together and per family) and drawn only over that range; timeouts / out-of-
memory / failures are drawn as × at the size where they happened, never extrapolated. Exponents are
reported with a 95 % bootstrap CI.

Figures (results/benchmark/<device>/):
  benchmark.{png,pdf}  (a) time vs bonds  (b) peak memory vs bonds  (c) polymer quality: MMFF energy per
                       atom after 200 steps, and validity  (d) drug-sized test molecules: time vs RMSD /
                       validity (quality–cost trade-off)
  phases.{png,pdf}     GraphChem3D per-phase time vs bonds (prediction / placement / embedding / refinement)
Tables: scaling_fits.json, summary.csv (per method: completed sizes, failures, exponent, quality).

    uv run python -m src.benchmark.plot results/benchmark/cpu/benchmark.csv --out results/benchmark/cpu
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LABEL = {"graphchem3d_dg": "GraphChem3D + DG", "graphchem3d": "GraphChem3D",
         "graphchem3d_placement": "GraphChem3D (placement only)", "graphchem3d_original": "GraphChem3D, original code",
         "etkdg": "ETKDGv3", "etkdg_mmff": "ETKDGv3 + MMFF"}
COLOR = {"graphchem3d_dg": "#1f5fa8", "graphchem3d": "#2a9d8f", "graphchem3d_placement": "#8ecae6", "graphchem3d_original": "#999999",
         "etkdg": "#c8553d", "etkdg_mmff": "#7a2e1f"}
FAIL = ("timeout", "oom", "embed_fail", "sanitize_fail")


def fit(b, t, n_boot=1000, seed=0):
    x, y = np.log10(b), np.log10(t)
    k, c = np.polyfit(x, y, 1)
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(x[i])) > 1:
            ks.append(np.polyfit(x[i], y[i], 1)[0])
    lo, hi = np.percentile(ks, [2.5, 97.5]) if ks else (np.nan, np.nan)
    return k, c, lo, hi


def is_fail(st):
    return st in FAIL or str(st).startswith(("crash", "error"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-bonds-fit", type=int, default=100,
                    help="fit exponents on molecules with at least this many bonds (asymptotic regime)")
    args = ap.parse_args()
    df = pd.read_csv(args.csv)
    # working memory of the call: peak RSS minus RSS after loading + warm-up (same libraries in every child)
    if "rss_peak_mb" in df:
        df["work_mem_mb"] = (df.rss_peak_mb - df.rss_ready_mb).clip(lower=0.1)
    args.out.mkdir(parents=True, exist_ok=True)
    methods = [k for k in LABEL if k in set(df.method)]
    poly = df[df.family != "test"]
    test = df[df.family == "test"]

    fig, axs = plt.subplots(2, 2, figsize=(12, 9.5))
    ax, axm, axq, axt = axs.ravel()
    fits, summary = {}, []
    for mi, m in enumerate(methods):
        d, c = df[df.method == m], COLOR[m]
        ok = d[d.status == "ok"]
        ax.scatter(ok.n_bonds, ok.time_median_s, s=12, color=c, alpha=0.75, label=LABEL[m])
        bad = d[d.status.map(is_fail)]
        if len(bad):
            # failures sit at the same size for several methods: spread them sideways (×1.18 per method,
            # visual only) and draw them at the time limit they hit (a lower bound on the true time)
            jit = 1.18 ** (mi - (len(methods) - 1) / 2)
            ax.scatter(bad.n_bonds * jit, bad.time_median_s.fillna(ok.time_median_s.max()), marker="x", s=55,
                       color=c, linewidths=2, zorder=5)
            for (_, r) in bad.iterrows():
                ax.annotate("", (r.n_bonds * jit, r.time_median_s * 2.2), (r.n_bonds * jit, r.time_median_s * 1.15),
                            arrowprops=dict(arrowstyle="->", color=c, lw=1))
        # exponent: polymers (all families together, and per family) over the method's own range
        fits[m] = {}
        pf = poly[(poly.method == m) & (poly.status == "ok") & (poly.n_bonds >= args.min_bonds_fit)]
        for fam, f in [("all_polymers", pf)] + list(pf.groupby("family")):
            if f.n_bonds.nunique() >= 3:
                k, cc, lo, hi = fit(f.n_bonds.values, f.time_median_s.values)
                fits[m][fam] = dict(exponent=k, ci95=[lo, hi], n=int(len(f)),
                                    bond_range=[int(f.n_bonds.min()), int(f.n_bonds.max())])
                if fam == "all_polymers":
                    xs = np.logspace(np.log10(f.n_bonds.min()), np.log10(f.n_bonds.max()), 50)
                    ax.plot(xs, 10 ** cc * xs ** k, color=c, lw=1.2)
                    ax.scatter([], [], s=0, label=f"   fit B^{k:.2f} [{lo:.2f}, {hi:.2f}]")
        if "work_mem_mb" in ok:
            axm.scatter(ok.n_bonds, ok.work_mem_mb, s=12, color=c, alpha=0.75, label=LABEL[m])
        po = ok[ok.family != "test"]
        if "mmff_e_per_atom_relax200" in po:
            q = po.dropna(subset=["mmff_e_per_atom_relax200"])
            v = q.valid_all.astype(bool) if "valid_all" in q else pd.Series(True, index=q.index)
            axq.scatter(q.n_bonds[v], q.mmff_e_per_atom_relax200[v], s=14, color=c, alpha=0.8, label=LABEL[m])
            axq.scatter(q.n_bonds[~v], q.mmff_e_per_atom_relax200[~v], s=22, facecolors="none", edgecolors=c)
        to = ok[ok.family == "test"]
        if len(to) and "rmsd_heavy" in to:
            vf = to.valid_all.astype(float).mean() if "valid_all" in to else np.nan
            axt.errorbar(to.time_median_s.median(), to.rmsd_heavy.median(),
                         xerr=[[to.time_median_s.median() - to.time_median_s.quantile(0.25)],
                               [to.time_median_s.quantile(0.75) - to.time_median_s.median()]],
                         fmt="o", color=c, ms=7, capsize=3)
            axt.annotate(f"{LABEL[m]}\nvalid {vf:.2f}", (to.time_median_s.median(), to.rmsd_heavy.median()),
                         textcoords="offset points", xytext=(6, 4), fontsize=7, color=c)
        pd_ok = d[(d.family != "test") & (d.status == "ok")]
        summary.append(dict(
            method=m, label=LABEL[m],
            polymer_runs=int((d.family != "test").sum()), polymer_ok=int(len(pd_ok)),
            polymer_failed=int(sum(is_fail(x) for x in d[d.family != "test"].status)),
            polymer_skipped=int((d.status == "skipped_after_timeout").sum()),
            largest_ok_bonds=int(pd_ok.n_bonds.max()) if len(pd_ok) else 0,
            exponent=fits[m].get("all_polymers", {}).get("exponent", np.nan),
            exponent_ci95=fits[m].get("all_polymers", {}).get("ci95", [np.nan, np.nan]),
            polymer_valid=pd_ok.valid_all.astype(float).mean() if "valid_all" in pd_ok and len(pd_ok) else np.nan,
            polymer_planar=pd_ok.planarity_ok.astype(float).mean() if "planarity_ok" in pd_ok and len(pd_ok) else np.nan,
            polymer_clash_free=(pd_ok.clashes == 0).mean() if "clashes" in pd_ok and len(pd_ok) else np.nan,
            test_n=int(len(to)), test_time_median_s=to.time_median_s.median() if len(to) else np.nan,
            test_valid=to.valid_all.astype(float).mean() if "valid_all" in to and len(to) else np.nan,
            test_rmsd_median=to.rmsd_heavy.median() if "rmsd_heavy" in to and len(to) else np.nan,
            work_mem_mb_max=ok.work_mem_mb.max() if "work_mem_mb" in ok else np.nan))

    ax.set(xscale="log", yscale="log", xlabel="Number of bonds", ylabel="Wall-clock time (s)",
           title="(a) Runtime, identical molecules\n(× ↑ = timeout / OOM / failure: true time is larger)")
    ax.legend(fontsize=7, frameon=False)
    axm.set(xscale="log", yscale="log", xlabel="Number of bonds", ylabel="Working memory (MB; peak RSS − baseline)",
            title="(b) Working memory (0.1 MB floor = below RSS resolution;\nGC3D plateau = fixed prediction batch of 2048 bond queries)")
    axq.set_yscale("symlog", linthresh=1.0)
    axq.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(7))
    axq.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axq.set(xscale="log", xlabel="Number of bonds",
            ylabel="MMFF energy / atom after 200 steps (kcal/mol)",
            title="(c) Polymer structure quality (open = invalid)")
    axt.set(xscale="log", xlabel="Time per molecule (s, median, IQR)", ylabel="Heavy-atom RMSD to DFT (Å, median)",
            title=f"(d) Drug-sized test molecules (n = {test.name.nunique()})")
    for a in axs.ravel():
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out / "benchmark.png", dpi=200)
    fig.savefig(args.out / "benchmark.pdf")

    # per-phase time of the GraphChem3D pipelines (where does the time go as molecules grow?)
    phases = [("t_graph", "graph"), ("t_predict", "prediction"), ("t_place", "placement"),
              ("t_embed", "DG embedding"), ("t_refine", "refinement")]
    gm = [m for m in ("graphchem3d_dg", "graphchem3d") if m in methods]
    if gm:
        figp, axp = plt.subplots(1, len(gm), figsize=(6 * len(gm), 4.5), squeeze=False)
        for a, m in zip(axp[0], gm):
            d = df[(df.method == m) & (df.status == "ok")].sort_values("n_bonds")
            for col, lab in phases:
                if col in d and d[col].notna().any():
                    a.scatter(d.n_bonds, d[col], s=10, label=lab)
            a.set(xscale="log", yscale="log", xlabel="Number of bonds", ylabel="Time (s)", title=LABEL[m])
            a.legend(fontsize=8, frameon=False)
            a.spines[["top", "right"]].set_visible(False)
        figp.tight_layout()
        figp.savefig(args.out / "phases.png", dpi=200)
        figp.savefig(args.out / "phases.pdf")

    (args.out / "scaling_fits.json").write_text(json.dumps(fits, indent=1, default=float))
    pd.DataFrame(summary).to_csv(args.out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(summary).drop(columns=["label"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
