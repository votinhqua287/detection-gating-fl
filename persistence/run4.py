"""Class-specific persistence. rho = (pedestrian, cyclist, car) measured on nuScenes, boxes widened by 0.5 m.
Fixed before the runs: 40 paired seeds, primary contrast = informative - fleet-permuted on macro-F1 and balanced accuracy.
Usage: python run4.py <stage>"""
import os, sys, json
os.environ["OMP_NUM_THREADS"] = "1"
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
sys.path.insert(0, os.path.dirname(H))
from src.paths import crops
RHO = {"c5s": (.23, .41, .51), "c05s": (.43, .55, .65)}   # lag 5 s, lag 0.5 s
G = {"inf": "", "fle": "fleet", "cli": "client"}
B = dict(method="fed_detected", eta0=1/3)
def job(a):
    name, seed, kw = a; out = os.path.join(H, "out", f"{name}_s{seed}.json")
    if os.path.exists(out): return name
    import torch, numpy as np; torch.set_num_threads(1)
    from src.data.carrada_dataset import CarradaSampleStore
    from src.fl.sim import SimConfig, run_federated
    r = run_federated(CarradaSampleStore(crops(), stat="contrast"), SimConfig(**kw), seed)
    g = r["gate"]; x = {}
    if kw["method"] == "fed_detected":
        # detected-at-least-once per class: simulated against Gauss-Hermite quadrature of the copula model
        from scipy.special import ndtr, ndtri
        z, w = np.polynomial.hermite_e.hermegauss(80); w = w / w.sum()
        q = ndtr((ndtri(g["p"])[:, None] - np.sqrt(g["r"])[:, None] * z) / np.sqrt(1 - g["r"])[:, None])
        pi = 1 - ((1 - q) ** g["n"][:, None]) @ w
        for c in range(3):
            m = (g["y"] == c) & (g["n"] > 0)
            x[c] = [int(m.sum()), float(g["p"][m].mean()), float(g["ever"][m].mean()), float(pi[m].mean()), float((pi[m]*(1-pi[m])).sum()**.5/m.sum())]
    json.dump({k: r[k] for k in ("final", "n_trained", "skipped_clients", "buf_occ", "f1")} | {"inc": x}, open(out + ".t", "w")); os.replace(out + ".t", out)
    return name
S1, S2 = range(101, 121), range(121, 141)
STAGE = {
  "check": [(f"chk_u05_{g}", 101, B | dict(rho_cls=(.5, .5, .5), permute=G[g])) for g in G] + [("chk_full", 101, dict(method="fed_full", eta0=1.0))]
           + [(f"{c}_{g}", 101, B | dict(rho_cls=RHO[c], permute=G[g])) for c in RHO for g in G],
  "main": [(f"{c}_{g}", s, B | dict(rho_cls=RHO[c], permute=G[g])) for s in (*S1, *S2) for c in RHO for g in G],
  "ref": [(n, s, k) for s in S2 for n, k in (("r0_inf", B | dict(rho=0.0)), ("r0_fle", B | dict(rho=0.0, permute="fleet")), ("full", dict(method="fed_full", eta0=1.0)))],
}
if __name__ == "__main__":
    from multiprocessing import Pool
    J = STAGE[sys.argv[1]]
    with Pool(int(os.environ.get("NP", 4))) as po:
        for i, n in enumerate(po.imap_unordered(job, J)): print(i + 1, len(J), n, flush=True)
    print("ALL DONE")
