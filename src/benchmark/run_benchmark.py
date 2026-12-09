"""
Runtime + quality benchmark on the SAME molecules for every method (R1.17).
Replaces Fig. 6 of the first submission, which timed GraphChem3D and RDKit on disjoint size ranges
and extrapolated fits beyond the measured data.

Molecule set (identical for all methods):
  * `test`:    a size-stratified sample of test-split molecules (DFT available)
  * polymers:  PEG, polyester, polystyrene, PTFE grown to target bond counts
               spanning ~30 → ~2·10^4 bonds, so all methods overlap in size

Methods (src/evaluation/methods.py):
  graphchem3d            GraphChem3D default pipeline: placement + refinement (local, near-linear)
  graphchem3d_placement  placement only (optional)
  graphchem3d_dg         GraphChem3D bounds in ETKDGv3 distance geometry + refinement (optional; drug-sized only)
  graphchem3d_original   the original code (placement only, O(B^2)): for reference, size-capped
  etkdg                  RDKit ETKDGv3, numThreads=1
  etkdg_mmff             ETKDGv3 + MMFF94 (maxIters=2000), numThreads=1

Every call is timed with wall-clock on the same machine, each method in its own child
process with the same thread budget (--threads, default 1), after an untimed warm-up;
GraphChem3D's network runs on --device (run once with cpu and once with cuda; the DG /
refinement parts are CPU in both). A method that times out, runs out of memory or crashes at
size s is not run at larger sizes of that family (recorded as 'skipped_after_timeout').
Peak memory (RSS) is recorded per call. Run on an otherwise idle machine.
Quality per structure: validity checks + MMFF energy/atom after 200 relaxation
steps (+ heavy-atom RMSD to DFT for `test` molecules).

Usage::

    uv run python -m src.benchmark.run_benchmark --checkpoint runs/graphchem3d/checkpoints/best_model.pt \
        --out results/benchmark/cpu --device cpu
"""

import argparse
import json
import multiprocessing as mp
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

TARGET_BONDS = [30, 60, 120, 250, 500, 1000, 2000, 4000, 8000, 16000]
FAMILIES = ["peg", "polyester", "polystyrene", "ptfe"]


def build_polymer(family, target_bonds):
    """Smallest chain of `family` with at least `target_bonds` bonds."""
    import contextlib, io
    from reconstruction.molecules import PEG, PTFE, Polyester, Polystyrene
    builder = {"peg": PEG.create_topology, "polyester": Polyester.create_topology,
               "polystyrene": Polystyrene.create_topology, "ptfe": PTFE.create_topology}[family]
    with contextlib.redirect_stdout(io.StringIO()):
        el, b = builder(1)
        per_unit = max(1, len(b))
        n = max(1, target_bonds // per_unit)
        el, b = builder(n)
        while len(b) < target_bonds:
            n += 1
            el, b = builder(n)
    return el, b


# ---------------- every method in a child process (killable, same harness for all) ----------------
# Fairness (R1.17): each (molecule, method) runs in a fresh child process with the same thread budget
# (OMP/MKL/torch threads and RDKit numThreads = --threads). The child loads the model / libraries and
# runs one untimed warm-up on a small polymer first; then only the reconstruction calls are timed,
# from the molecular graph to the final coordinates, including every phase and any fallback. A child
# that exceeds the timeout is killed (status "timeout"); a MemoryError is reported as "oom". Peak
# resident memory of the child is recorded (after warm-up and at the end).
GC3D_METHODS = ("graphchem3d", "graphchem3d_placement", "graphchem3d_dg", "graphchem3d_original")


def _rss_mb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0      # Linux: kB → MB


def _worker(method, elements, bonds, repeats, ckpt, config, device, threads, q):
    import os
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = str(threads)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    torch.set_num_threads(threads)
    from rdkit.Chem import AllChem
    from src.evaluation.molio import to_rdkit

    run = None
    if method in GC3D_METHODS:
        from src.reconstruction import pipeline as R
        from src.reconstruction.reconstruction import load_trained_model, reconstruct_from_center
        model, vocab, dev = load_trained_model(ckpt, config, device=device)
        mb = int(model.max_bonds)

        def sync():
            if dev.type == "cuda":
                torch.cuda.synchronize()

        def run(el, b):
            if method == "graphchem3d_dg":
                p, info = R.reconstruct_dg(model, el, b, vocab, dev, mb)
                ex = {k: info.get(k) for k in ("t_predict", "t_embed", "t_refine", "dg_status")}
            elif method == "graphchem3d_original":
                g = R.MolGraph.from_bond_dicts(el, b, canonical=False)
                with torch.no_grad():
                    p, *_ = reconstruct_from_center(model, el, b, vocab, dev, mb, R.choose_start_atom(g))
                ex = {}
            else:
                p, info = R.reconstruct(model, el, b, vocab, dev, mb, refine_steps=(method == "graphchem3d"))
                ex = {k: info[k] for k in ("t_graph", "t_predict", "t_place", "t_refine")}
            sync()
            return "ok", p, ex
    else:
        def run(el, b):
            mol = to_rdkit(el, b)
            if mol is None:
                return "sanitize_fail", None, {}
            prm = AllChem.ETKDGv3()
            prm.randomSeed = 42
            prm.numThreads = threads
            if AllChem.EmbedMolecule(mol, prm) != 0:
                # RDKit's documented fallback for large / flexible molecules (both attempts timed)
                prm.useRandomCoords = True
                if AllChem.EmbedMolecule(mol, prm) != 0:
                    return "embed_fail", None, {}
            ex = {}
            if method == "etkdg_mmff":
                ex["mmff_converged"] = AllChem.MMFFOptimizeMolecule(mol, maxIters=2000) == 0
            return "ok", mol.GetConformer().GetPositions(), ex

    try:
        wel, wb = build_polymer("polystyrene", 60)
        run(wel, wb)                                    # warm-up, untimed
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        q.put(("ready", _rss_mb()))
        pos = None
        for _ in range(repeats):
            t = time.perf_counter()
            status, p, ex = run(elements, bonds)
            dt = time.perf_counter() - t
            q.put(("rep", status, dt, ex))
            if status != "ok":
                break
            pos = p
        gpu = (torch.cuda.max_memory_allocated() / 2 ** 20) if (device == "cuda" and torch.cuda.is_available()) else None
        q.put(("done", pos, _rss_mb(), gpu))
    except MemoryError:
        q.put(("error", "oom"))
    except Exception as e:                              # recorded, never silently dropped
        q.put(("error", f"error:{type(e).__name__}:{str(e)[:120]}"))


def run_method(method, elements, bonds, repeats, timeout, ckpt, config, device, threads, load_timeout=600):
    """Returns dict(status, times, pos, extra, rss_ready_mb, rss_peak_mb, gpu_peak_mb)."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_worker, args=(method, elements, bonds, repeats, str(ckpt), str(config),
                                             device, threads, q))
    proc.start()
    res = dict(status="ok", times=[], pos=None, extra={}, rss_ready_mb=np.nan, rss_peak_mb=np.nan,
               gpu_peak_mb=np.nan)

    def get(limit):
        """Next message; raises TimeoutError after `limit` s, ChildProcessError if the child died."""
        import queue
        t_end = time.perf_counter() + limit
        while True:
            try:
                return q.get(timeout=min(5.0, max(0.01, t_end - time.perf_counter())))
            except queue.Empty:
                if not proc.is_alive():
                    try:                                 # it may have exited right after a put
                        return q.get(timeout=1.0)
                    except queue.Empty:
                        raise ChildProcessError
                if time.perf_counter() >= t_end:
                    raise TimeoutError

    try:
        msg = get(load_timeout)
        if msg[0] == "error":
            res["status"] = msg[1]
        else:
            res["rss_ready_mb"] = msg[1]
            while True:
                msg = get(timeout)
                if msg[0] == "rep":
                    _, st, dt, ex = msg
                    res["times"].append(dt)
                    res["extra"] = ex
                    if st != "ok":
                        res["status"] = st
                elif msg[0] == "done":
                    res["pos"], res["rss_peak_mb"], gpu = msg[1], msg[2], msg[3]
                    res["gpu_peak_mb"] = gpu if gpu is not None else np.nan
                    break
                else:
                    res["status"] = msg[1]
                    break
    except TimeoutError:
        res["status"] = "timeout"
        res["times"].append(float(timeout))
    except ChildProcessError:
        res["status"] = "crash"                         # e.g. killed by the OOM killer
    if proc.is_alive():
        proc.kill()
    proc.join()
    if res["status"] == "crash":
        res["status"] = f"crash_exit{proc.exitcode}"
    return res


# ---------------- quality ----------------
def mmff_relaxed_energy_per_atom(elements, bonds, pos, steps=200):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from src.evaluation.molio import to_rdkit
    mol = to_rdkit(elements, bonds, pos)
    if mol is None:
        return np.nan, np.nan
    props = AllChem.MMFFGetMoleculeProperties(mol)
    ff = AllChem.MMFFGetMoleculeForceField(mol, props) if props is not None else None
    if ff is None:
        return np.nan, np.nan
    try:
        e0 = ff.CalcEnergy()
        ff.Minimize(maxIts=steps)
        return e0 / len(elements), ff.CalcEnergy() / len(elements)
    except RuntimeError:          # degenerate geometry: RDKit line search fails
        return np.nan, np.nan


def hardware_info(device):
    import torch
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "cpu": platform.processor(), "torch": torch.__version__, "device": str(device),
            "torch_threads": torch.get_num_threads()}
    try:
        info["cpu_model"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if "model name" in l)
    except Exception:
        pass
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    try:
        info["ram_gb"] = round(int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal"))) / 2 ** 20, 1)
        info["load_avg_at_start"] = open("/proc/loadavg").read().split()[:3]   # should be ≈ 0 (idle machine)
    except Exception:
        pass
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n-test", type=int, default=40, help="size-stratified test molecules")
    ap.add_argument("--families", nargs="*", default=FAMILIES)
    ap.add_argument("--targets", nargs="*", type=int, default=TARGET_BONDS)
    ap.add_argument("--methods", nargs="*",
                    default=["graphchem3d", "etkdg", "etkdg_mmff", "graphchem3d_original"])
    ap.add_argument("--threads", type=int, default=1,
                    help="CPU threads for every method (torch/OMP/MKL and RDKit numThreads)")
    ap.add_argument("--test-only-methods", nargs="*", default=["graphchem3d_dg"],
                    help="run these on the drug-sized test molecules only (graphchem3d_dg is a small-molecule "
                         "option, not the polymer mode; its time is reported next to its quality)")
    ap.add_argument("--original-max-bonds", type=int, default=4000,
                    help="the original code is O(B²): run it up to here only")
    ap.add_argument("--quality-max-atoms", type=int, default=20000,
                    help="skip MMFF quality evaluation above this size (cost)")
    args = ap.parse_args()

    from src.evaluation import validity
    from src.evaluation.molio import heavy_rmsd, iter_split_molecules, to_rdkit

    args.out.mkdir(parents=True, exist_ok=True)
    hw = hardware_info(args.device)
    hw.update(threads_per_method=args.threads, repeats=args.repeats, timeout_s=args.timeout,
              checkpoint=str(args.checkpoint), methods=args.methods)
    (args.out / "hardware.json").write_text(json.dumps(hw, indent=1))

    # ---- molecule set ----
    mols = []
    test = set(json.load(open("splits/split_seed42.json"))["test"])
    allt = list(iter_split_molecules("Database_final", test))
    allt.sort(key=lambda m: len(m[2]))
    idx = np.unique(np.linspace(0, len(allt) - 1, args.n_test).astype(int))
    for i in idx:
        cid, el, b, dft = allt[i]
        mols.append(dict(family="test", name=str(cid), elements=el, bonds=b, dft=dft))
    for fam in args.families:
        for tb in args.targets:
            el, b = build_polymer(fam, tb)
            mols.append(dict(family=fam, name=f"{fam}_{len(b)}", elements=el, bonds=b, dft=None))

    rows, timed_out = [], set()
    out_csv = args.out / "benchmark.csv"
    for m in mols:
        el, b, fam = m["elements"], m["bonds"], m["family"]
        for method in args.methods:
            base = dict(family=fam, name=m["name"], method=method, n_atoms=len(el), n_bonds=len(b))
            if (fam, method) in timed_out and fam != "test":
                rows.append(dict(**base, status="skipped_after_timeout"))
                continue
            if fam != "test" and method in args.test_only_methods:
                continue
            if method == "graphchem3d_original" and len(b) > args.original_max_bonds:   # O(B²) code: reference only
                rows.append(dict(**base, status="not_run_size_cap"))
                continue
            r = run_method(method, el, b, args.repeats, args.timeout, args.checkpoint, args.config,
                           args.device, args.threads)
            t = r["times"]
            row = dict(**base, status=r["status"], time_median_s=float(np.median(t)) if t else np.nan,
                       time_min_s=float(np.min(t)) if t else np.nan,
                       time_max_s=float(np.max(t)) if t else np.nan, repeats=len(t),
                       rss_ready_mb=r["rss_ready_mb"], rss_peak_mb=r["rss_peak_mb"],
                       gpu_peak_mb=r["gpu_peak_mb"], **r["extra"])
            if r["status"] in ("timeout", "oom") or r["status"].startswith("crash"):
                timed_out.add((fam, method))
            pos = r["pos"]
            if r["status"] == "ok" and pos is not None:
                row.update(validity.check(el, b, pos))
                if len(el) <= args.quality_max_atoms:
                    row["mmff_e_per_atom"], row["mmff_e_per_atom_relax200"] = \
                        mmff_relaxed_energy_per_atom(el, b, pos)
                if m["dft"] is not None:
                    ref = to_rdkit(el, b, m["dft"])
                    if ref is not None:
                        row["rmsd_heavy"], row["rmsd_all"] = heavy_rmsd(ref, pos)
            rows.append(row)
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(f"{m['name']:>22} {method:>13} {row['status']:>10} {row.get('time_median_s', float('nan')):9.3f}s "
                  f"peak {row['rss_peak_mb']:8.0f} MB", flush=True)
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
