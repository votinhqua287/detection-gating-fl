"""
Analysis: sequence cross-validation, varying operating factor, corrections under persistence, rejecting teacher, gated headroom.
"""
import json, os, sys, numpy as np
from scipy import stats, optimize
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); R = os.path.join(H, "..", "results", "grid", "raw", "")
def j(p): return json.load(open(p)) if os.path.exists(p) else None
def out(n): return lambda s: j(f"{H}/out/{n}_s{s}.json")
def raw(m, e, stat="contrast", suf=""): return lambda s: j(f"{R}{m}_s{s}_st{stat}_e{e:.4g}_a0.5_b256_w10_d0_c0_0_0_pdir_f0_r80{suf}.json")
KEYS = {"F1": lambda x: x["f1"], "BalAcc": lambda x: x["balacc"], "Cyc": lambda x: x["recall"][1], "Min": lambda x: x["min_recall"], "Ped": lambda x: x["recall"][0]}
def d(a, b, k, S):
    r = [(a(s), b(s)) for s in S]; return np.array([100 * (KEYS[k](x["final"]) - KEYS[k](y["final"])) for x, y in r if x and y])
def ci(v):
    if len(v) < 3: return "n<3"
    h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; return f"{v.mean():+.2f}+-{h:.2f}{'*' if abs(v.mean()) > h else ' '}"
def table(name, C, S):
    print(f"== {name}")
    for n, a, b in C: print(f" {n:34s}", " ".join(f"{k} {ci(d(a, b, k, S)):>14s}" for k in KEYS), "n", len(d(a, b, "F1", S)))
S = range(101, 121); ce3, ca3, la3, dc3, full = (raw(m, e) for m, e in (("fed_detected", 1/3), ("fed_classbal", 1/3), ("fed_la", 1/3), ("dcfed", 1/3), ("fed_full", 1.0)))
print("== cross-validation, eta=1/3: unit = fold (mean over 5 seeds), t interval over 6 folds; * excludes zero")
for n, a, b in (("CE - Full (total)", "ce", "full"), ("fleet-permuted - Full (volume)", "fle", "full"), ("CE - fleet-permuted (selection)", "ce", "fle"), ("ClassAvg - CE", "ca", "ce"), ("LA - ClassAvg", "la", "ca"), ("DC - ClassAvg", "dc", "ca")):
    print(f" {n:34s}", end="")
    for k in KEYS:
        F = [d(out(f"cv{f}_{a}"), out(f"cv{f}_{b}"), k, range(201, 206)) for f in range(6)]
        if min(map(len, F)) == 5: print(f" {k} {ci(np.array([x.mean() for x in F])):>14s}", end="")
        if k == "F1" and min(map(len, F)) == 5: per = [round(float(x.mean()), 1) for x in F]
    print(" | F1 per fold", per if min(map(len, F)) == 5 else "incomplete")
h = {k: out(f"het_{k}") for k in ("ce", "fle", "ca", "la", "dc")}
table("vehicle- and time-varying eta", [("CE - Full", h["ce"], full), ("volume", h["fle"], full), ("selection", h["ce"], h["fle"]), ("ClassAvg - CE", h["ca"], h["ce"]), ("LA - ClassAvg", h["la"], h["ca"]), ("DC - ClassAvg", h["dc"], h["ca"])], S)
p = {k: out(f"c05s_{n}") for k, n in (("ce", "inf"), ("ca", "ca"), ("la", "la"), ("dc", "dc"))}
table("corrections under measured persistence, eta=1/3", [("ClassAvg - CE", p["ca"], p["ce"]), ("LA - ClassAvg", p["la"], p["ca"]), ("DC - ClassAvg", p["dc"], p["ca"])], S)
table("  same, independent redraw", [("ClassAvg - CE", ca3, ce3), ("LA - ClassAvg", la3, ca3), ("DC - ClassAvg", dc3, ca3)], S)
for k, m in (("ce", "fed_detected"), ("ca", "fed_classbal"), ("la", "fed_la")):
    base, br = raw(m, 1.0, "cfar", "_S1_C144"), raw(m, 1.0, "cfar", "_S1_F0.01_C144"); no = raw(m, 1.0, "cfar", "_S1")
    table(f"P_FA 1e-2, {k}", [("random label - nominal", br, base), ("teacher rejects - nominal", out(f"rej_{k}"), no), ("rejects - random label", out(f"rej_{k}"), br)], S)
import run5
def f1(y, q): return 100 * np.mean([2 * ((q == c) & (y == c)).sum() / max(1, (q == c).sum() + (y == c).sum()) for c in range(3)])
def headroom(files, st):
    sp = st._splits; g = (st._g - st._g[sp["train"]].mean()) / st._g[sp["train"]].std(); B = lambda i: np.stack([np.ones(len(i)), g[i], g[i] ** 2], 1); r = []
    for f in files:
        z = np.load(f); yv, yt = st._y[sp["val"]], st._y[sp["test"]]; Bv, Bt = B(sp["val"]), B(sp["test"])
        def nll(b, full=True):
            q = z["val"] + Bv @ np.r_[b, np.zeros(3)].reshape(3, 3).T; return np.mean(np.logaddexp.reduce(q, 1) - q[np.arange(len(yv)), yv])
        b = optimize.minimize(nll, np.zeros(6), method="BFGS").x
        bi = optimize.minimize(lambda c: nll(np.array([c[0], 0, 0, c[1], 0, 0])), np.zeros(2), method="BFGS").x   # intercepts only: prior shift, not the return statistic
        a = lambda b: (z["test"] + Bt @ np.r_[b, np.zeros(3)].reshape(3, 3).T).argmax(1)
        r.append([f1(yt, a(b)) - f1(yt, z["test"].argmax(1)), f1(yt, a(b)) - f1(yt, a(np.array([bi[0], 0, 0, bi[1], 0, 0])))])
    return np.array(r)
fs = [f"{H}/out/logit_ce_s{s}.npz" for s in range(101, 111)]
if all(map(os.path.exists, fs)):
    r = headroom(fs, run5.store()); print("== headroom from the gated Fed-CE models, original split: total", ci(r[:, 0]), "| due to the return statistic beyond intercepts", ci(r[:, 1]))
    r = np.array([headroom([f"{H}/out/cv{f}_ce_s{s}.npz" for s in range(201, 206)], run5.store(fold=f)).mean(0) for f in range(6)]); print("   cross-validation folds: total", ci(r[:, 0]), "| beyond intercepts", ci(r[:, 1]))
