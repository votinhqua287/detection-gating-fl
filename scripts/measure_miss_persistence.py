"""How persistent are radar misses on real targets? (nuScenes, box with lidar points and no radar point)

Persistence is a Gaussian-copula correlation rho between the misses of ONE target at two times,
after a covariate model has explained the miss probability of each frame:
  rho = 0  independent redraw at every encounter
  rho = 1  one draw per target, a missed target stays missed
Run:  python scripts/measure_miss_persistence.py <miss_table.npz> [out.json]
"""
import json
import sys

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

CLS = ("pedestrian", "cyclist", "car")
LAGS = (1, 2, 4, 10, 20)                       # keyframes, 0.5 s apart
RG = np.linspace(0, 0.98, 50)
GX, GW = np.polynomial.legendre.leggauss(12)
rng = np.random.default_rng(0)


def joint_curve(p, q):
    """P(both miss) for every rho on RG, one row per pair (Plackett's identity)."""
    a, b = norm.ppf(np.clip(p, 1e-4, 1 - 1e-4)), norm.ppf(np.clip(q, 1e-4, 1 - 1e-4))
    out = np.empty((len(a), len(RG)))
    acc = norm.cdf(a) * norm.cdf(b)
    out[:, 0] = acc
    for j in range(1, len(RG)):
        h = (RG[j] - RG[j - 1]) / 2
        for x, w in zip(GX, GW):
            r = RG[j - 1] + h * (x + 1)
            s = 1 - r * r
            acc = acc + w * h * np.exp(-(a * a - 2 * r * a * b + b * b) / (2 * s)) / (2 * np.pi * np.sqrt(s))
        out[:, j] = acc
    return out


def rho_of(obs, curve):
    return float(np.interp(obs, curve, RG))     # clipped to [0, 0.98]


def pairs(d, k):
    """Row indices (i, j) of the same target exactly k keyframes apart (tolerance 0.15 s)."""
    o = np.lexsort((d["t"], d["inst"]))
    i, j = o[:-k], o[k:]
    ok = (d["inst"][i] == d["inst"][j]) & (np.abs(d["t"][j] - d["t"][i] - 0.5 * k) < 0.15 * max(1, k / 4))
    return i[ok], j[ok]


def estimate(m, p, d, i, j, cap=40000, boot=400):
    if len(i) > cap:
        s = rng.choice(len(i), cap, replace=False)
        i, j = i[s], j[s]
    # residual products, so an error in p enters only at second order
    C, o = joint_curve(p[i], p[j]) - (p[i] * p[j])[:, None], (m[i] - p[i]) * (m[j] - p[j])
    sc = np.unique(d["scene"][i], return_inverse=True)[1]
    n = sc.max() + 1
    O = np.bincount(sc, o, n)
    S = np.stack([np.bincount(sc, C[:, c], n) for c in range(C.shape[1])], 1)
    est = rho_of(O.sum(), S.sum(0))
    b = []
    for _ in range(boot):
        w = rng.integers(0, n, n)
        b.append(rho_of(O[w].sum(), S[w].sum(0)))
    return est, float(np.quantile(b, .025)), float(np.quantile(b, .975))


def crossfit(X, m, g):
    p = np.empty(len(m))
    for tr, te in GroupKFold(5).split(X, m, g):
        p[te] = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=0).fit(X[tr], m[tr]).predict_proba(X[te])[:, 1]
    return p


def main():
    z = np.load(sys.argv[1])
    full = {k: z[k] for k in z.files}
    res = {}
    for name, sel in {
        "primary (range<=50 m, >=5 lidar pts)": (full["range"] <= 50) & (full["nl"] >= 5),
        "moving only": (full["range"] <= 50) & (full["nl"] >= 5) & (full["moving"] == 1),
        "unoccluded (visibility 80-100%)": (full["range"] <= 50) & (full["nl"] >= 5) & (full["vis"] == 4),
        "range<=25 m": (full["range"] <= 25) & (full["nl"] >= 5),
    }.items():
        d = {k: v[sel] for k, v in full.items()}
        m = (d["nr"] == 0).astype(int)
        X = np.c_[d["cls"], d["range"], np.sin(d["az"]), np.cos(d["az"]), np.cos(2 * d["aspect"]), np.abs(np.sin(d["aspect"])),
                  d["vis"], d["w"], d["l"], d["h"], np.log1p(d["nl"]), d["moving"]]
        p = crossfit(X, m, d["scene"])
        print(f"\n== {name}: {len(m)} boxes, model AUC {roc_auc_score(m, p):.3f}, mean miss {m.mean():.3f} vs predicted {p.mean():.3f}")
        r = res[name] = {}
        if name.startswith("primary"):
            # estimator check: impose a known target-level correlation on the same p and recover it
            _, u = np.unique(d["inst"], return_inverse=True)
            for true in (0.0, 0.3, 0.7):
                lat = np.sqrt(true) * rng.normal(size=u.max() + 1)[u] + np.sqrt(1 - true) * rng.normal(size=len(m))
                i, j = pairs(d, 4)
                e = estimate((lat < norm.ppf(np.clip(p, 1e-4, 1 - 1e-4))).astype(int), p, d, i, j, boot=1)[0]
                print(f"   check: imposed rho {true:.1f}, recovered {e:.2f}")
        for c, cn in enumerate(CLS):
            k = d["cls"] == c
            i, j = pairs(d, 1)
            a = k[i]
            i, j = i[a], j[a]
            q = dict(boxes=int(k.sum()), miss=float(m[k].mean()), predicted=float(p[k].mean()), miss_after_miss=float(m[j][m[i] == 1].mean()),
                     miss_after_hit=float(m[j][m[i] == 0].mean()), rho={})
            for L in LAGS:
                i, j = pairs(d, L)
                a = k[i]
                if a.sum() > 300:
                    q["rho"][f"{L / 2:g}s"] = [round(x, 3) for x in estimate(m, p, d, i[a], j[a])]
            _, u = np.unique(d["inst"][k], return_inverse=True)
            n = np.bincount(u)
            never = np.bincount(u, m[k]) == n
            ind = np.exp(np.bincount(u, np.log(np.clip(p[k], 1e-6, 1))))
            t = n >= 10
            q.update(tracks_ge10=int(t.sum()), never_detected=float(never[t].mean()), never_if_independent=float(ind[t].mean()))
            r[cn] = q
            print(f"{cn:10s} n={q['boxes']:6d} miss={q['miss']:.3f} (model {q['predicted']:.3f}) P(miss|miss)={q['miss_after_miss']:.2f} P(miss|hit)={q['miss_after_hit']:.2f} "
                  f"never seen (>=5 s, {q['tracks_ge10']} tracks) {q['never_detected']:.3f} vs {q['never_if_independent']:.3f} indep | rho",
                  " ".join(f"{a}:{b[0]:.2f}[{b[1]:.2f},{b[2]:.2f}]" for a, b in q["rho"].items()), flush=True)
    if len(sys.argv) > 2:
        json.dump(res, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
