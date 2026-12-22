"""Loss decomposition with class-specific measured persistence, 40 paired seeds (eta=1/3, unweighted FedAvg).
Primary family: selection (informative - fleet-permuted) x {c5s, c05s} x {F1, balacc}, Holm-corrected."""
import json, os, numpy as np
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "results", "grid", "raw", "")
def j(p): return json.load(open(p)) if os.path.exists(p) else None
def out(n): return lambda s: j(f"{H}/out/{n}_s{s}.json")
def raw(m, e, n): return lambda s: j(f"{R}{m}_s{s}_stcontrast_e{e:.4g}_a0.5_b256_w10_d0_c0_0_0_pdir_f0_r80.json") if s < 121 else out(n)(s)
SEEDS = {"all40": range(101, 141), "old20": range(101, 121), "new20": range(121, 141)}
full, r0 = raw("fed_full", 1.0, "full"), raw("fed_detected", 1/3, "r0_inf")
def val(f, s, k):
    x = f(s)
    if x is None: return np.nan
    return 100 * (x["final"]["recall"][int(k[1])] if k[0] == "R" else x["final"][k])
def ci(terms, k, seeds):
    d = np.array([sum(c * val(f, s, k) for c, f in terms) for s in seeds]); d = d[~np.isnan(d)]
    if len(d) < 3: return "n<3", np.nan
    h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return f"{d.mean():+.2f}+-{h:.2f}{'*' if abs(d.mean()) > h else ' '}(n={len(d)})", stats.ttest_1samp(d, 0).pvalue
P = {}
for k in ("f1", "balacc", "R0", "R1", "R2"):
    print("==", k)
    for r in ("c5s", "c05s"):
        i, f, c = (out(f"{r}_{g}") for g in ("inf", "fle", "cli"))
        for sn, S in SEEDS.items():
            sel, p = ci([(1, i), (-1, f)], k, S)
            if sn == "all40" and k in ("f1", "balacc"): P[r, k] = p
            print(f" {r:4s} {sn} selection {sel} p={p:.4f}", end="")
            if sn == "all40":
                for n, t in (("total", [(1, i), (-1, full)]), ("volume", [(1, f), (-1, full)]), ("between", [(1, c), (-1, f)]), ("within", [(1, i), (-1, c)]),
                             ("sel minus sel at rho=0", [(1, i), (-1, f), (-1, r0), (1, out("r0_fle"))])): print(f" | {n} {ci(t, k, S)[0]}", end="")
            print()
    print(" rho=0 selection", ci([(1, r0), (-1, out("r0_fle"))], k, SEEDS["all40"])[0])
m, worst = len(P), 0
print("Holm over", m)
for q, (a, p) in enumerate(sorted(P.items(), key=lambda t: t[1])):
    worst = max(worst, min(1, (m - q) * p)); print("  ", a, f"p={p:.4f} holm={worst:.4f}")
for n in ("c5s_inf", "c5s_fle", "c05s_inf", "c05s_fle"):
    x = [y for y in map(out(n), SEEDS["all40"]) if y]
    if x: print(n, len(x), "exposure %.0f" % np.mean([sum(y["n_trained"]) for y in x]), "ever per class", [round(float(np.mean([y["inc"][c][2] for y in x])), 3) for c in "012"], "max |ever-pred| %.3f" % max(abs(np.mean([y["inc"][c][2] - y["inc"][c][3] for y in x])) for c in "012"))
print("Secondary, not Holm-corrected: cost of persistence itself, class-specific rho minus rho=0, same seeds")
for k in ("f1", "balacc", "R0", "R1", "R2"):
    print(" ", k, "rho=0 total", ci([(1, r0), (-1, full)], k, SEEDS["all40"])[0], "|", " | ".join(f"{r} {a} {ci([(1, out(f'{r}_{g}')), (-1, z)], k, SEEDS['all40'])[0]}" for r in ("c5s", "c05s") for a, g, z in (("informative", "inf", r0), ("fleet-perm", "fle", out("r0_fle")))))
