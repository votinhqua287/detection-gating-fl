"""
Cross-validation, varying operating factor, and follow-up runs.
Usage: python persistence/run5.py <check|cv|het|rest>   (NP = number of processes, default 4). Fixed before the runs:
cv   : 6 sequence-disjoint folds x 5 seeds, eta=1/3. Unit of inference = fold (seeds averaged inside a fold).
het  : vehicle- and time-varying eta, 20 paired seeds.
rest : corrections under measured persistence (lag 0.5 s), teacher that rejects false alarms, logits for the headroom test.
"""
import os, sys, json
os.environ["OMP_NUM_THREADS"] = "1"
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np
sys.path.insert(0, os.path.dirname(H))
from src.paths import crops; NPZ = crops()
def folds():
    """Sequences grouped by content (car only, pedestrian and cyclist, pedestrian without cyclist, cyclist without pedestrian), shuffled once, dealt so each fold tests all classes."""
    d = np.load(NPZ, allow_pickle=True); s, y = d["seq"].astype(str), d["y"].astype(int) - 1
    n = {q: np.bincount(y[s == q], minlength=3) for q in np.unique(s)}
    G = [[q for q in n if key(n[q])] for key in (lambda v: v[0] == v[1] == 0, lambda v: v[0] > 0 and v[1] > 0,
                                                lambda v: v[0] > 0 and v[1] == 0, lambda v: v[0] == 0 and v[1] > 0)]
    rng = np.random.default_rng(20261221); F = [[] for _ in range(6)]; k = 0
    for g in G:
        for q in rng.permutation(g): F[k % 6].append(str(q)); k += 1
    return F
def store(stat="contrast", fold=None):
    from src.data.carrada_dataset import CarradaSampleStore
    st = CarradaSampleStore(NPZ, stat=stat)
    if fold is not None:
        F = folds(); te, va = F[fold], F[(fold + 1) % 6]
        st._split = np.where(np.isin(st._seq, te), "test", np.where(np.isin(st._seq, va), "val", "train"))
        st._splits = {sp: np.where(st._split == sp)[0] for sp in ("train", "val", "test")}
        x = st._X[st._split == "train"]; st._mu, st._sig = float(x.mean(dtype=np.float64)), float(x.std(dtype=np.float64))
        st._g = st._compute_stat(stat)     # re-referenced to the new training median
    return st
def job(a):
    name, seed, kw, sk = a; out = os.path.join(H, "out", f"{name}_s{seed}.json")
    if os.path.exists(out): return name
    import torch; torch.set_num_threads(1)
    from src.fl.sim import SimConfig, run_federated
    st = store(**sk); r = run_federated(st, SimConfig(stat=sk.get("stat", "contrast"), **kw), seed); g = r["gate"]
    inc = {c: [float(g["ever"][m].mean()), float(1 - g["pmiss"][m].mean())] for c in range(3) for m in [(g["y"] == c) & (g["n"] > 0)]}
    np.savez_compressed(out[:-5] + ".npz", val=r["logits"]["val"], test=r["logits"]["test"])
    json.dump({k: r[k] for k in ("final", "n_trained", "skipped_clients", "buf_occ", "f1", "recall")} | {"inc": inc}, open(out + ".t", "w")); os.replace(out + ".t", out)
    return name
E3 = dict(eta0=1/3); M = {"ce": "fed_detected", "ca": "fed_classbal", "dc": "dcfed", "la": "fed_la"}
ARMS = {k: dict(method=m) for k, m in M.items()} | {"fle": dict(method="fed_detected", permute="fleet", rho=0.0)}
HET = {k: v | dict(eta_het=True) for k, v in ARMS.items()}; HET["fle"] = dict(method="fed_detected", permute="fleet", eta_het=True)
P5 = dict(rho_cls=(.43, .55, .65)); S = range(101, 121)
STAGE = {
  "check": [("chk5_ce", 101, dict(method="fed_detected") | E3, {}), ("chk5_la1", 101, dict(method="fed_la", eta0=1.0), {})]
           + [(f"het_{k}", 101, v, {}) for k, v in HET.items()] + [(f"cv{f}_{k}", 201, E3 | ARMS[k], dict(fold=f)) for f in (0, 3) for k in ("ce", "fle")],
  "cv": [(f"cv{f}_{k}", s, (E3 | v) if k != "full" else v, dict(fold=f)) for s in range(201, 206) for f in range(6) for k, v in (ARMS | {"full": dict(method="fed_full", eta0=1.0)}).items()],
  "het": [(f"het_{k}", s, v, {}) for s in S for k, v in HET.items()],
  "rest": [(f"c05s_{k}", s, dict(method=M[k]) | E3 | P5, {}) for s in S for k in ("ca", "dc", "la")]
        + [(f"rej_{k}", s, dict(method=M[k], eta0=1.0, swerling=1, p_fa=1e-2), dict(stat="cfar")) for s in S for k in ("ce", "ca", "la")]
        + [("logit_ce", s, dict(method="fed_detected") | E3, {}) for s in range(101, 111)],
}
if __name__ == "__main__":
    from multiprocessing import Pool
    for stage in sys.argv[1:]:
        J = STAGE[stage]
        with Pool(int(os.environ.get("NP", 4))) as po:
            for i, n in enumerate(po.imap_unordered(job, J)): print(stage, i + 1, len(J), n, flush=True)
    print("ALL DONE")
