"""rho sweep with permuted-p gates. eta = 1/3, unweighted FedAvg, 20 paired seeds."""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import run_pilot as rp
G = {"inf": "", "cli": "client", "fle": "fleet"}
J = [(f"r{r:g}_{g}", s, dict(method="fed_detected", eta0=1/3, rho=r, permute=G[g]))
     for s in range(101, 121) for r in (0.5, 0.0, 1.0) for g in G if not (g == "inf" and r in (0.0, 1.0) and s > 102)]
if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(int(os.environ.get("NP", 4))) as po:
        for i, n in enumerate(po.imap_unordered(rp.job, J)): print(i + 1, len(J), n, flush=True)
    print("ALL DONE")
