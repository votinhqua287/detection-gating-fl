"""
Supplementary runs: readiness-based uplink scheduling (A), attribution under the
guarded Rayleigh detector (B), trace-matched composition control (C).

Usage: python scripts/run_followup.py --out RAW_DIR [--workers N] STAGE...
Stages: smoke A_cv A_main B_main B_cv C_cv C_main
A finished run is skipped only if its stored configuration and code hash match,
otherwise the script stops. Failed runs are listed and leave no JSON file.
"""
import argparse, hashlib, json, os, platform, sys, time, traceback
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "persistence")]
import numpy as np

SEV = dict(method="fed_detected", eta0=1/3)
S1 = SEV | dict(stat="cfar", swerling=1)
FLEET = dict(permute="fleet", rho=0.0)
MAIN, CV = range(101, 121), [(f, s) for s in range(201, 206) for f in range(6)]
ARMS = dict(A_blind=SEV, A_ready=SEV | dict(schedule="eligible_uniform"),
            B_inf=S1, B_inf_rho0=S1 | dict(rho=0.0), B_fleet=S1 | FLEET,
            C_trace=SEV | dict(id_swap=True))
STAGES = dict(
    smoke=[(a, None, 101) for a in ARMS] + [("A_blind", 0, 201), ("A_ready", 0, 201)],
    A_cv=[(a, f, s) for f, s in CV for a in ("A_blind", "A_ready")],
    A_main=[(a, None, s) for s in MAIN for a in ("A_blind", "A_ready")],
    B_main=[("B_fleet", None, s) for s in MAIN],
    B_cv=[(a, f, s) for f, s in CV for a in ("B_inf", "B_fleet")],
    C_cv=[("C_trace", f, s) for f, s in CV],
    C_main=[("C_trace", None, s) for s in MAIN])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def code_hash():
    files = ["src/fl/sim.py", "src/fl/dcfed.py", "src/sensing/inclusion.py", "src/data/carrada_dataset.py",
             "src/models/radar_cnn_gn.py", "persistence/run5.py"]
    return hashlib.sha256("".join(sha(ROOT / f) for f in files).encode()).hexdigest()


def run_name(arm, fold, seed):
    return f"{arm}_{'main' if fold is None else f'cv{fold}'}_s{seed}"


def job(a):
    arm, fold, seed, out, code, crop = a
    path = Path(out) / (run_name(arm, fold, seed) + ".json")
    want = dict(arm=arm, fold=fold, seed=seed, kwargs=ARMS[arm], code_sha256=code, crops_sha256=crop)
    if path.exists():
        have = json.loads(path.read_text())
        if have["status"] == "complete" and all(have["run"][k] == json.loads(json.dumps(v)) for k, v in want.items()):
            return path.name, "reused"
        return path.name, "CONFLICT: stored run has another configuration or code version"
    try:
        import torch
        torch.set_num_threads(1)
        from run5 import store
        from src.fl.sim import SimConfig, run_federated
        t0 = time.time()
        r = run_federated(store(stat=ARMS[arm].get("stat", "contrast"), fold=fold), SimConfig(**ARMS[arm]), seed)
        g = r["gate"]
        keep = ("config", "V", "n_params", "final", "f1", "balacc", "recall", "n_trained", "skipped_clients",
                "buf_occ", "admit_ratio", "admit_class", "cand_class", "rounds")
        doc = dict(status="complete", run=want | dict(seconds=round(time.time() - t0, 1), python=platform.python_version(),
                   numpy=np.__version__, torch=torch.__version__, system=platform.platform(), threads=1),
                   ever_detected=[float(g["ever"][(g["y"] == c) & (g["n"] > 0)].mean()) for c in range(3)],
                   **{k: r[k] for k in keep})
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc))
        os.replace(tmp, path)
        return path.name, "done"
    except Exception:
        return path.name, "FAILED: " + traceback.format_exc(limit=3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=list(STAGES))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from src.paths import crops
    a.out.mkdir(parents=True, exist_ok=True)
    crop, code = hashlib.sha256(Path(crops()).read_bytes()).hexdigest(), code_hash()
    todo = list(dict.fromkeys(j for st in a.stages for j in STAGES[st]))
    from multiprocessing import Pool
    bad = 0
    with Pool(a.workers, maxtasksperchild=4) as pool:
        for i, (name, msg) in enumerate(pool.imap_unordered(job, [(*j, str(a.out), code, crop) for j in todo]), 1):
            bad += msg not in ("done", "reused")
            print(f"{i}/{len(todo)} {name} {msg}", flush=True)
    sys.exit(bool(bad))
