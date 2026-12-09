"""
Interactive results page: one tab per example molecule (rotatable 3D, viewers rotate together, optional DFT
overlay), plus a Metrics tab with every validation table produced so far. Built from saved files only
(results/examples/structures.json from example_gallery.py, plus the metric CSV / JSON files below), so it can
be rebuilt without re-running anything:

    uv run python -m src.analysis.gallery_page --out results/examples

Columns: DFT, ETKDG, GraphChem3D (original), GraphChem3D (default pipeline: placement + refinement) and, optionally,
GraphChem3D + planarity restraint. The Metrics tab reads the outputs of scripts/run_all.sh.
3D rendering: 3Dmol.js from its CDN (the page needs internet access in the browser).
"""
import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.methods import LABELS

R = Path("results")

METHOD_STYLE = {   # colour of the card accent / overlay
    "DFT (ground truth)": ("#64748b", "PBE reference"),
    "ETKDG": ("#2563eb", "RDKit ETKDGv3"),
    "GraphChem3D, original": ("#d97706", "original training + placement-only code"),
    "GraphChem3D": ("#0d9488", "placement + refinement"),
    "GraphChem3D + planarity restraint": ("#7c3aed", "optional restraint on"),
}


# ------------------------------------------------------------------------------------------- metrics
def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    if isinstance(x, (float, np.floating)):
        return f"{x:.{nd}f}"
    return html.escape(str(x))


def _table(df, best=None, nd=3, note=None):
    """df → HTML table. best: {column: 'min'|'max'} highlights the best value per column."""
    best = best or {}
    hi = {}
    for c, how in best.items():
        if c in df and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any():
            hi[c] = df[c].min() if how == "min" else df[c].max()
    out = ["<div class='tw'><table><thead><tr>"] + [f"<th>{html.escape(str(c))}</th>" for c in df.columns]
    out.append("</tr></thead><tbody>")
    for _, r in df.iterrows():
        out.append("<tr>")
        for c in df.columns:
            v = r[c]
            cls = " class='best'" if c in hi and pd.notna(v) and np.isclose(v, hi[c]) else ""
            out.append(f"<td{cls}>{_fmt(v, nd)}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    if note:
        out.append(f"<p class='tnote'>{note}</p>")
    return "".join(out)


def _section(title, desc, body, tag=""):
    t = f"<span class='tag'>{html.escape(tag)}</span>" if tag else ""
    return f"<section class='card msec'><h3>{html.escape(title)}{t}</h3><p class='desc'>{desc}</p>{body}</section>"


def _paired(csv, a, b, col="rmsd_heavy", n_boot=4000, seed=0):
    """Mean per-molecule difference a − b of `col` with a 95% bootstrap CI (molecules where both have a value)."""
    df = pd.read_csv(csv)
    p = df.pivot_table(index="cid", columns="method", values=col, aggfunc="first")
    if a not in p or b not in p:
        return None
    q = p[[a, b]].dropna().astype(float)
    d = (q[a] - q[b]).to_numpy()
    if len(d) < 3:
        return None
    rng = np.random.default_rng(seed)
    bs = [rng.choice(d, len(d)).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return d.mean(), lo, hi, len(d)


def _pfmt(r, unit=""):
    return "–" if r is None else f"{r[0]:+.3f}{unit} (95% CI {r[1]:+.3f} to {r[2]:+.3f}, n = {r[3]})"


def _whole(summary_csv, methods, extra=None):
    """Rows of a global_eval summary.csv for the given methods (in that order)."""
    d = pd.read_csv(summary_csv).set_index("method")
    rows = []
    for k in methods:
        if k in d.index:
            r = d.loc[k]
            row = {"method": LABELS.get(k, k), **(extra or {}), "n": int(r.n),
                   "PoseBusters valid": r.get("pb_valid_frac", np.nan),
                   "PoseBusters geometry valid": r.get("pb_geometry_valid_frac", np.nan),
                   "in-house valid": r.valid_all_frac,
                   "connected": r.connectivity_ok_frac, "clash-free (in-house)": r.clash_free_frac,
                   "stereo correct": r.get("stereo_correct_mean", np.nan),
                   "RMSD median (Å)": r.rmsd_heavy_median,
                   "RMSD mean (Å)": r.rmsd_heavy_mean, "time median (s)": r.time_s_median}
            rows.append(row)
    return rows


def _geometry(summary_json, methods):
    g = json.loads(Path(summary_json).read_text())
    return pd.DataFrame([{"method": LABELS.get(k, k), "bond MAE all (Å)": g[k]["bond_all"]["mae"],
                          "bond MAE heavy (Å)": g[k]["bond_heavy"]["mae"], "angle MAE all (°)": g[k]["angle_all"]["mae"],
                          "angle MAE heavy (°)": g[k]["angle_heavy"]["mae"],
                          "rigid-fragment RMSD median (Å)": g[k]["frag_rmsd"]["median"],
                          "dRMSD median (Å)": g[k]["drmsd"]["median"], "TFD median": g[k]["tfd"]["median"]}
                         for k in methods if k in g])


_BEST_WHOLE = {"PoseBusters valid": "max", "PoseBusters geometry valid": "max", "in-house valid": "max",
               "connected": "max", "clash-free (in-house)": "max", "stereo correct": "max",
               "RMSD median (Å)": "min", "RMSD mean (Å)": "min", "time median (s)": "min"}
GC = ("graphchem3d", "graphchem3d_planarity", "graphchem3d_placement", "graphchem3d_dg", "graphchem3d_mmff",
      "graphchem3d_original", "etkdg", "etkdg_mmff")


def _posebusters_fail_table(*csvs):
    """Per-method failure rate of every PoseBusters check, from global_eval.csv files (None without PB columns)."""
    from src.evaluation.posebusters_eval import TESTS, _key
    frames = [pd.read_csv(c) for c in csvs if Path(c).exists()]
    frames = [f for f in frames if "pb_valid" in f.columns]
    if not frames:
        return None
    rows = []
    for i, f in enumerate(frames):
        tagged = i > 0
        for m, s in f.groupby("method"):
            if tagged and m == "dft_reference":
                continue
            r = {"method": LABELS.get(m, m) + (" (stereo tags)" if tagged else ""), "n": len(s)}
            for t in TESTS:
                k = _key(t)
                if k in s and s[k].notna().any():
                    r[t.replace("_", " ")] = 1.0 - s[k].astype(float).mean()
            rows.append(r)
    d = pd.DataFrame(rows)
    keep = ["method", "n"] + [c for c in d.columns if c not in ("method", "n") and d[c].max() > 0]
    return d[keep]


def _decision_sections():
    """Val checks behind the decisions of 9 Dec 2026 (circular Δφ output, stereocentres in refinement)."""
    S = []
    f = R / "circular_check/val/quick_check.csv"
    if f.exists():
        d = pd.read_csv(f)
        d["run"] = d.checkpoint.str.split("/").str[-3].replace(
            {"x_stereo_ln": "sigmoid Δφ (earlier final model)", "circular_seed42": "circular Δφ, seed 42",
             "circular_seed1": "circular Δφ, seed 1", "circular_seed2": "circular Δφ, seed 2"})
        keep = {"run": "model", "val_distance_mae": "distance MAE (Å)", "val_theta_slots_mae": "θ MAE (°)",
                "val_dphi_slots_mae_mirror_inv": "Δφ MAE mirror-inv (°)", "recon_valid": "in-house valid",
                "recon_clash_free": "clash-free", "recon_arom_dev_median": "aromatic off-plane (Å)",
                "recon_rmsd_median": "RMSD median (Å)"}
        d = d[[k for k in keep if k in d]].rename(columns=keep)
        S.append(_section(
            "Δφ output: sigmoid vs circular (decided 9 Dec)",
            "Δφ = 360·sigmoid(z) can get stuck at its 0°/360° ends in the first epoch and never learn the azimuth: "
            "3 of 4 runs with the final settings did (val Δφ ≈ 56° instead of 19°). Predicting Δφ as a point on a "
            "circle (atan2 of a 2D vector) has no ends. Three seeds, none collapsed, same Δφ accuracy; the spread "
            "between seeds (valid 0.88–0.95) is larger than the sigmoid/circular difference. Same settings "
            "otherwise, fold 1, no stereo tags, 300 val molecules.",
            _table(d, {c: ("max" if "valid" in c or "clash" in c else "min") for c in d.columns if c != "model"},
                   nd=4), "val · fold 1"))
    rows = []
    for name, lab in (("off", "before: mirror forgiven everywhere"),
                      ("signed_azimuth_only", "signed azimuth restraint at stereocentres"),
                      ("on", "+ chirality (signed volume) term — default")):
        c = R / f"stereo_strict/val/{name}/global_eval.csv"
        if c.exists():
            g = pd.read_csv(c)
            for m in ("graphchem3d", "etkdg") if name == "off" else ("graphchem3d",):
                s = g[g.method == m]
                st = s.stereo_correct.dropna()
                rows.append({"refinement": lab if m == "graphchem3d" else "ETKDG (reference)",
                             "molecules with stereo elements": len(st), "all stereo correct": int((st == 1).sum()),
                             "stereo correct (mean)": st.mean(), "in-house valid": s.valid_all.mean(),
                             "RMSD median (Å)": s.rmsd_heavy.median()})
    if rows:
        d = pd.DataFrame(rows)
        S.append(_section(
            "Stereocentres in the refinement (decided 9 Dec)",
            "Placement put stereocentres the right way round, but the refinement restrained azimuths "
            "mirror-invariantly everywhere and could invert ring stereocentres while closing rings. Now, at known "
            "stereocentres, the azimuth restraint is signed and a chirality term keeps the sign of the volume "
            "spanned by three neighbours. Earlier final model (sigmoid Δφ), stereo tags given, 300 val molecules.",
            _table(d, {"stereo correct (mean)": "max", "all stereo correct": "max", "in-house valid": "max",
                       "RMSD median (Å)": "min"}), "val · fold 1"))
    return S


def metric_sections():
    """HTML sections of the Metrics tab, from the outputs of scripts/run_all.sh. Every source is optional (a
    section is left out if its file is missing); all statistics are computed here from the saved files."""
    S = []
    for split, tag in (("test", "test · held out"), ("val", "val · fold 1")):
        G = R / f"global/{split}/graphchem3d"
        if (G / "summary.csv").exists():
            rows = _whole(G / "summary.csv", GC, {"stereo tags": False})
            O = R / f"global/{split}/original/summary.csv"
            if O.exists():
                rows += _whole(O, ["graphchem3d_original"], {"stereo tags": False})
            T = R / f"global/{split}/graphchem3d_stereo/summary.csv"
            if T.exists():
                rows += _whole(T, ("graphchem3d", "etkdg", "etkdg_mmff"), {"stereo tags": True})
            d = pd.DataFrame(rows).dropna(axis=1, how="all")
            c = G / "global_eval.csv"
            vcol = "pb_geometry_valid" if "pb_geometry_valid" in pd.read_csv(c, nrows=1).columns else "valid_all"
            notes = [f"GraphChem3D − ETKDG, per-molecule RMSD: {_pfmt(_paired(c, 'graphchem3d', 'etkdg'), ' Å')}",
                     f"GraphChem3D − ETKDG, PoseBusters geometry valid: {_pfmt(_paired(c, 'graphchem3d', 'etkdg', vcol))}",
                     f"GraphChem3D − ETKDG + MMFF, PoseBusters geometry valid: "
                     f"{_pfmt(_paired(c, 'graphchem3d', 'etkdg_mmff', vcol))}"]
            if "graphchem3d_planarity" in set(pd.read_csv(c, usecols=["method"]).method):
                notes += [f"planarity restraint on − off, PoseBusters geometry valid: "
                          f"{_pfmt(_paired(c, 'graphchem3d_planarity', 'graphchem3d', vcol))}",
                          f"planarity restraint on − off, RMSD: "
                          f"{_pfmt(_paired(c, 'graphchem3d_planarity', 'graphchem3d'), ' Å')}"]
            if (T.parent / "global_eval.csv").exists():
                notes.append("With stereo tags, GraphChem3D − ETKDG RMSD: "
                             f"{_pfmt(_paired(T.parent / 'global_eval.csv', 'graphchem3d', 'etkdg'), ' Å')}")
            S.append(_section(
                f"Whole molecules ({split})",
                "Validity is judged by PoseBusters (Buttenschoen et al., Chem. Sci. 2024), the standard test suite "
                "for generated 3D molecules, with its default thresholds. <i>PoseBusters valid</i> = every check "
                "passes; <i>geometry valid</i> = the 3D checks only (bond lengths and angles, internal clash, ring "
                "and C=C flatness, internal energy). The chemistry checks (e.g. a salt is 'not connected') fail "
                "just as often for the DFT reference, so they cannot separate methods. <i>In-house valid</i> = "
                "bonds re-detected from the coordinates match the graph, bond lengths within the DFT range, no "
                "clashes, no broken fragments. Heavy-atom RMSD to the DFT structure after superposition. Stereo "
                "correct = fraction of R/S and E/Z elements reproduced (molecules with stereo elements only). "
                "Stereo tags are given to both methods or to neither. Original = the original training and "
                "placement-only code.",
                _table(d, _BEST_WHOLE, note="<br>".join(notes)), tag))
            pb = _posebusters_fail_table(c, T.parent / "global_eval.csv")
            if pb is not None:
                S.append(_section(
                    f"PoseBusters: which checks fail ({split})",
                    "Fraction of molecules failing each PoseBusters check, per method. The DFT reference row shows "
                    "the failures that come from the molecule itself (salts, charges), not from a 3D structure.",
                    _table(pb, {k: "min" for k in pb.columns if k != "method"}), tag))
        F = R / f"structure/{split}/graphchem3d/summary.json"
        if F.exists():
            d = _geometry(F, GC)
            S.append(_section(
                f"Local geometry of the final structures vs DFT ({split})",
                "Every method scored on the structure it outputs: bond lengths and bond angles vs DFT, RMSD of rigid "
                "fragments (parts fixed by the graph), dRMSD and torsion fingerprint deviation (TFD: conformation, "
                "not fixed by the graph).",
                _table(d, {c: "min" for c in d.columns if c != "method"}, nd=4), tag))
        F = R / f"local/{split}/graphchem3d/summary.json"
        if F.exists():
            m = json.loads(F.read_text())
            keys = [("distance_all", "distance (Å)"), ("distance_heavy", "distance, heavy atoms (Å)"),
                    ("theta_all", "θ (°)"), ("dphi_all_mirror_inv", "Δφ mirror-invariant (°)"),
                    ("dphi_stereocentres", "Δφ at stereocentres, given handedness (°)"),
                    ("dphi_heavy_rigid_ref", "Δφ heavy, rigid reference (°)")]
            d = pd.DataFrame([{"quantity": lab, "n": m[k]["n"], "MAE": m[k]["mae"], "RMSE": m[k]["rmse"]}
                              for k, lab in keys if k in m])
            S.append(_section(f"Per-bond predictions ({split})",
                              "The model's own output, before any 3D structure is built, vs DFT. Δφ "
                              "mirror-invariant: at a centre whose handedness the graph does not fix (e.g. CH₂), "
                              "the label or its mirror image, whichever is closer; at stereocentres whose "
                              "handedness is given as input, the label only.",
                              _table(d, nd=4), tag))

    f = R / "ladder/val/quick_check.csv"
    if f.exists():
        from src.experiments.run_matrix import DESCRIPTION, LADDER
        d = pd.read_csv(f)
        d["run"] = d.checkpoint.str.split("/").str[-3]
        d["what it adds"] = d.run.map(DESCRIPTION)
        d["order"] = d.run.map({k: i for i, k in enumerate(LADDER)})
        d = d.sort_values("order")
        keep = {"run": "step", "what it adds": "what it adds", "val_distance_mae": "distance MAE (Å)",
                "val_theta_slots_mae": "θ MAE (°)", "val_dphi_slots_mae_mirror_inv": "Δφ MAE mirror-inv (°)",
                "recon_valid": "valid", "recon_arom_dev_median": "aromatic off-plane (Å)", "recon_clash_free": "clash-free",
                "recon_rmsd_median": "RMSD median (Å)"}
        d = d[list(keep)].rename(columns=keep)
        S.append(_section(
            "Training ladder: one change per step",
            "Each step retrains with one more change than the step above (fold 1). Per-bond errors on the whole val "
            "fold; structures for the first val molecules with the default pipeline and no stereo tags, so every "
            "step gets the same input.",
            _table(d, {c: ("max" if c in ("valid", "clash-free") else "min")
                       for c in d.columns if c not in ("step", "what it adds")}, nd=4), "val · fold 1"))

    S += _decision_sections()

    f = R / "leakage/summary.json"
    if f.exists():
        s = json.loads(f.read_text())
        d = pd.DataFrame([{"check": k, "result": v} for k, v in s.items()])
        S.append(_section("Leakage audit", "src/analysis/leakage_audit.py: split overlap, duplicate molecules "
                                           "across splits, elements seen only outside training.", _table(d), "audit"))

    f = R / "examples/examples.csv"
    if f.exists():
        d = pd.read_csv(f)
        d = d[d.method != "DFT (ground truth)"]
        d = d.rename(columns={"panel": "set", "cid": "molecule", "heavy_atoms": "heavy atoms",
                              "rmsd_heavy": "RMSD (Å)", "failed": "failed checks", "seconds": "time (s)"})
        d = d.drop(columns=[c for c in ("pipeline",) if c in d])
        S.append(_section("The example structures in the other tabs", "One run each; times are indicative only "
                          "(see the benchmark for timing).", _table(d, nd=3), "examples"))
    return S


# ------------------------------------------------------------------------------------------- page
CSS = """
:root{--bg:#f4f6f8;--card:#fff;--ink:#0f172a;--mut:#64748b;--line:#e2e8f0;--acc:#0d9488}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif}
header{background:#0f172a;color:#e2e8f0;padding:18px 28px}header h1{margin:0;font-size:20px;font-weight:650;color:#fff}
header p{margin:4px 0 0;color:#94a3b8;font-size:13px}
.wrap{display:flex;min-height:calc(100vh - 70px)}
nav{width:250px;flex:none;background:#fff;border-right:1px solid var(--line);padding:14px 10px;overflow-y:auto}
nav h4{margin:14px 10px 6px;font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--mut)}
nav button{display:block;width:100%;text-align:left;border:0;background:none;padding:8px 12px;border-radius:8px;
cursor:pointer;color:var(--ink);font:inherit}
nav button small{display:block;color:var(--mut);font-size:12px}
nav button:hover{background:#f1f5f9}nav button.on{background:#ccfbf1;color:#134e4a}
nav button.on small{color:#0f766e}
main{flex:1;padding:22px 28px;min-width:0}
.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:16px}
.bar h2{margin:0 16px 0 0;font-size:19px}.bar .sub{color:var(--mut);margin-right:auto}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:#fff}
.seg button{border:0;background:none;padding:6px 11px;cursor:pointer;font:inherit;font-size:13px;color:var(--mut)}
.seg button.on{background:var(--ink);color:#fff}
.tg{display:inline-flex;gap:6px;align-items:center;border:1px solid var(--line);border-radius:8px;padding:5px 10px;
background:#fff;font-size:13px;color:var(--mut);cursor:pointer;user-select:none}.tg input{margin:0}
.btn{border:1px solid var(--line);border-radius:8px;padding:6px 11px;background:#fff;cursor:pointer;font:inherit;
font-size:13px;color:var(--ink)}
.grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden;
box-shadow:0 1px 2px rgba(15,23,42,.04)}
.ch{display:flex;align-items:center;gap:8px;padding:10px 12px;border-bottom:1px solid var(--line)}
.dot{width:10px;height:10px;border-radius:50%;flex:none}.ch b{font-weight:620}
.ch .d{color:var(--mut);font-size:12px;margin-left:auto;text-align:right;white-space:nowrap;overflow:hidden;
text-overflow:ellipsis}.ch b{white-space:nowrap}
.view{position:relative;height:420px;background:radial-gradient(circle at 50% 40%,#fff,#f1f5f9)}
.cf{padding:9px 12px;display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:12px}
.pill{border-radius:999px;padding:2px 9px;font-weight:600;font-size:12px}
.ok{background:#dcfce7;color:#166534}.bad{background:#fee2e2;color:#991b1b}.neu{background:#f1f5f9;color:#334155}
.fails{color:#991b1b}.cf a{margin-left:auto;color:var(--mut)}
.msec{padding:16px 18px;margin-bottom:16px}.msec h3{margin:0 0 4px;font-size:16px}
.tag{margin-left:10px;font-size:11px;font-weight:600;color:#0f766e;background:#ccfbf1;border-radius:999px;
padding:2px 8px;vertical-align:middle}
.desc{margin:0 0 10px;color:var(--mut);max-width:980px}.tw{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:7px 10px;border-bottom:1px solid var(--line);
text-align:right;white-space:nowrap}th{background:#f8fafc;color:#334155;font-weight:600}
th:first-child,td:first-child{text-align:left}td.best{background:#ccfbf1;font-weight:650;color:#134e4a}
.tnote{color:var(--mut);font-size:12px;margin:6px 0 0}.legend{display:flex;gap:16px;flex-wrap:wrap;margin:-4px 0 16px;
color:var(--mut);font-size:12px}.legend span{display:inline-flex;gap:6px;align-items:center}
.hidden{display:none}
"""

JS = """
const D = __DATA__;
const MS = __MSTYLE__;
let viewers = [], cur = null, opt = {style:'bs', h:true, spin:false, overlay:false};
function styleOf(el){
  if(opt.style==='bs') return {stick:{radius:0.13,colorscheme:'Jmol'},sphere:{scale:0.24,colorscheme:'Jmol'}};
  if(opt.style==='stick') return {stick:{radius:0.17,colorscheme:'Jmol'}};
  return {sphere:{scale:0.85,colorscheme:'Jmol'}};
}
function apply(v, item){
  v.removeAllModels();
  const m = v.addModel(item.molblock, 'sdf', {keepH:true});
  m.setStyle({}, styleOf());
  if(!opt.h) m.setStyle({elem:'H'}, {});
  if(opt.overlay && !item.reference && item.kind==='val'){
    const ref = D.groups[cur].items.find(x=>x.reference);
    if(ref){ const r = v.addModel(ref.molblock,'sdf',{keepH:true});
      r.setStyle({}, {stick:{radius:0.09,color:'#94a3b8',opacity:0.55}});
      if(!opt.h) r.setStyle({elem:'H'}, {}); }
  }
  v.render();
}
function show(gid){
  cur = gid; history.replaceState(null,'','#'+gid);
  document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('on', b.dataset.g===gid));
  const isM = gid==='__metrics';
  document.getElementById('mol').classList.toggle('hidden', isM);
  document.getElementById('metrics').classList.toggle('hidden', !isM);
  viewers.forEach(v=>{try{v.clear();}catch(e){}}); viewers=[];
  if(isM) return;
  const g = D.groups[gid];
  document.getElementById('gt').textContent = g.title;
  document.getElementById('gs').textContent = g.subtitle;
  document.getElementById('ovl').style.display = g.kind==='val' ? '' : 'none';
  const grid = document.getElementById('grid'); grid.innerHTML='';
  grid.style.gridTemplateColumns = `repeat(${g.items.length}, minmax(0,1fr))`;
  g.items.forEach((it,i)=>{
    const c = document.createElement('div'); c.className='card';
    const col = (MS[it.method]||['#334155',''])[0], desc=(MS[it.method]||['',''])[1];
    let pills = it.reference ? "<span class='pill neu'>reference</span>"
      : (it.valid ? "<span class='pill ok'>valid</span>" : "<span class='pill bad'>invalid</span>");
    if(it.rmsd!==null) pills += `<span class='pill neu'>RMSD ${it.rmsd.toFixed(2)} Å</span>`;
    if(it.seconds!==null) pills += `<span class='pill neu'>${it.seconds<1?(it.seconds*1000).toFixed(0)+' ms':it.seconds.toFixed(1)+' s'}</span>`;
    const fails = (!it.valid && it.failures.length) ? `<span class='fails'>${it.failures.join(' · ')}</span>` : '';
    c.innerHTML = `<div class='ch'><span class='dot' style='background:${col}'></span><b>${it.method}</b>
      <span class='d'>${desc}</span></div><div class='view' id='v${i}'></div>
      <div class='cf'>${pills}${fails}<a href='structures/${it.file}' download>.sdf</a></div>`;
    grid.appendChild(c);
  });
  g.items.forEach((it,i)=>{
    const v = $3Dmol.createViewer(document.getElementById('v'+i), {backgroundAlpha:0});
    apply(v,it); v.zoomTo(); v.render(); viewers.push(v);
  });
  for(let i=0;i<viewers.length;i++) for(let j=0;j<viewers.length;j++) if(i!==j) viewers[i].linkViewer(viewers[j]);
  setSpin();
}
function refresh(){ const g=D.groups[cur]; viewers.forEach((v,i)=>apply(v,g.items[i])); }
function setSpin(){ viewers.forEach((v,i)=>v.spin(opt.spin && i===0 ? 'y' : false)); }
function seg(btn,key,val){ btn.parentNode.querySelectorAll('button').forEach(b=>b.classList.remove('on'));
  btn.classList.add('on'); opt[key]=val; refresh(); }
window.addEventListener('load', ()=>{ const h=decodeURIComponent(location.hash.slice(1));
  show(h==='__metrics'||D.groups[h] ? h : D.order[0]); });
"""


def build_page(out: Path):
    out = Path(out)
    structs = json.loads((out / "structures.json").read_text())
    import re
    sd = out / "structures"
    sd.mkdir(exist_ok=True)
    groups, order = {}, []
    for s in structs:
        s["file"] = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{s['group']}__{s['method']}") + ".sdf"
        (sd / s["file"]).write_text(s["molblock"] + "\n$$$$\n")
        if s["group"] not in groups:
            groups[s["group"]] = {"title": s["title"], "subtitle": s["subtitle"], "kind": s["kind"], "items": []}
            order.append(s["group"])
        groups[s["group"]]["items"].append(s)

    nav = []
    for kind, head in (("val", "Validation molecules"), ("polymer", "Polymers")):
        nav.append(f"<h4>{head}</h4>")
        for gid in order:
            g = groups[gid]
            if g["kind"] == kind:
                nav.append(f"<button data-g='{gid}' onclick=\"show('{gid}')\">{html.escape(g['title'])}"
                           f"<small>{html.escape(g['subtitle'])}</small></button>")
    nav.append("<h4>Results</h4><button data-g='__metrics' onclick=\"show('__metrics')\">Metrics"
               "<small>test and validation tables</small></button>")
    legend = "".join(f"<span><span class='dot' style='background:{c}'></span>{html.escape(m)}</span>"
                     for m, (c, _) in METHOD_STYLE.items())
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>GraphChem3D — example structures and metrics</title>
<script src="https://3Dmol.org/build/3Dmol-min.js"></script><style>{CSS}</style></head><body>
<header><h1>GraphChem3D — example structures and validation metrics</h1>
<p>Final model <b>graphchem3d</b> (distance prior, circular Δφ output, LayerNorm, stereo input) with the default
pipeline (placement + refinement; known stereocentres kept; planarity restraint off unless stated). Example molecules
are from the validation split (fold 1). Drag to rotate, scroll to zoom — all views of a molecule move together. Bonds
drawn are the input graph's bonds.</p></header>
<div class="wrap"><nav>{''.join(nav)}</nav><main>
<div id="mol"><div class="bar"><h2 id="gt"></h2><span class="sub" id="gs"></span>
<div class="seg"><button class="on" onclick="seg(this,'style','bs')">Ball &amp; stick</button>
<button onclick="seg(this,'style','stick')">Sticks</button><button onclick="seg(this,'style','sphere')">Space-filling</button></div>
<label class="tg"><input type="checkbox" checked onchange="opt.h=this.checked;refresh()">Hydrogens</label>
<label class="tg" id="ovl"><input type="checkbox" onchange="opt.overlay=this.checked;refresh()">Overlay DFT</label>
<label class="tg"><input type="checkbox" onchange="opt.spin=this.checked;setSpin()">Spin</label>
<button class="btn" onclick="viewers.forEach(v=>{{v.zoomTo();v.render();}})">Reset view</button></div>
<div class="legend">{legend}</div><div class="grid" id="grid"></div></div>
<div id="metrics" class="hidden"><div class="bar"><h2>Metrics</h2><span class="sub">test and validation
tables; best value per column highlighted</span></div>{''.join(metric_sections())}</div>
</main></div><script>{JS.replace('__DATA__', json.dumps({'groups': groups, 'order': order})).replace('__MSTYLE__', json.dumps(METHOD_STYLE))}</script>
</body></html>"""
    (out / "examples_3d.html").write_text(page)
    print(f"wrote {out / 'examples_3d.html'} ({len(order)} molecules, {len(structs)} structures)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/examples"))
    build_page(ap.parse_args().out)
