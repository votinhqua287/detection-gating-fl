"""
Writes numbers_v3.tex and tables_v3.tex from the run files. Self-check: asserts the reference deficit -5.8 is reproduced.
"""
import json, os, sys, numpy as np
from scipy import stats
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, ROOT)
from src.paths import OUT as H
os.makedirs(H, exist_ok=True)
P = os.path.join(ROOT, "persistence"); R = os.path.join(ROOT, "results", "grid", "raw")
def j(p): return json.load(open(p))
def out(n): return lambda s: j(f"{P}/out/{n}_s{s}.json")
def raw(m, e, alt=None, stat="contrast", suf=""):
    return lambda s: j(f"{R}/{m}_s{s}_st{stat}_e{e:.4g}_a0.5_b256_w10_d0_c0_0_0_pdir_f0_r80{suf}.json") if s < 121 else out(alt)(s)
KEYS = {"FI": lambda x: x["f1"], "Bal": lambda x: x["balacc"], "Ped": lambda x: x["recall"][0], "Cyc": lambda x: x["recall"][1], "Min": lambda x: x["min_recall"]}
NAME = {"FI": "Macro-F1", "Bal": "Bal.\\ acc.", "Ped": "Ped.\\ recall", "Cyc": "Cyc.\\ recall", "Min": "Worst recall"}
S20, S40 = range(101, 121), range(101, 141)
def diff(a, b, k, S): return np.array([100 * (KEYS[k](a(s)["final"]) - KEYS[k](b(s)["final"])) for s in S])
def stat(v):
    h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; return v.mean(), h, stats.ttest_1samp(v, 0).pvalue
def tex(m, h, star=False, holm=False):
    f = lambda x: f"{x:+.1f}".replace("-0.0", "0.0").replace("+0.0", "0.0")
    return f"${f(m)}\\pm{h:.1f}{('^{\\ast\\dagger}' if holm else '^{\\ast}') if star and abs(m) > h else ''}$"
def folds(a, b, k): return np.array([diff(out(f"cv{f}_{a}"), out(f"cv{f}_{b}"), k, range(201, 206)).mean() for f in range(6)])

full, ce = raw("fed_full", 1.0, "full"), raw("fed_detected", 1/3, "r0_inf")
ca, la, dc = raw("fed_classbal", 1/3), raw("fed_la", 1/3), raw("dcfed", 1/3)
ARM = {  # protocol: arm -> loader; attribution seeds; correction seeds
    "Orig": (dict(ce=ce, fle=out("r0_fle"), full=full, ca=ca, la=la, dc=dc), S40, S20),
    "Pers": (dict(ce=out("c05s_inf"), fle=out("c05s_fle"), full=full, ca=out("c05s_ca"), la=out("c05s_la"), dc=out("c05s_dc")), S40, S20),
    "Het": (dict(ce=out("het_ce"), fle=out("het_fle"), full=full, ca=out("het_ca"), la=out("het_la"), dc=out("het_dc")), S20, S20),
}
CON = {"Tot": ("ce", "full"), "Vol": ("fle", "full"), "Sel": ("ce", "fle"), "CaCe": ("ca", "ce"), "LaCa": ("la", "ca"), "DcCa": ("dc", "ca")}
LAB = {"Tot": "Total: Fed-CE $-$ Fed-Full", "Vol": "Volume: permuted $-$ Fed-Full", "Sel": "Selection: Fed-CE $-$ permuted",
       "CaCe": "Fed-ClassAvg $-$ Fed-CE", "LaCa": "Fed-LA $-$ Fed-ClassAvg", "DcCa": "DC-Fed $-$ Fed-ClassAvg"}
V = {}
for p, (A, Sa, Sc) in ARM.items():
    for c, (a, b) in CON.items():
        for k in KEYS: V[p, c, k] = stat(diff(A[a], A[b], k, Sa if c in ("Tot", "Vol", "Sel") else Sc))
for c, (a, b) in CON.items():
    for k in KEYS: V["Cv", c, k] = stat(folds(a, b, k))
assert abs(stat(diff(ce, full, "FI", S20))[0] + 5.81) < .01, "reference deficit not reproduced"

M = {f"R{p}{c}{k}": tex(*v[:2])[1:-1] for (p, c, k), v in V.items()}
def holm(ps):
    o, w, r = np.argsort(ps), 0, np.empty(len(ps))
    for q, i in enumerate(o): w = max(w, min(1, (len(ps) - q) * ps[i])); r[i] = w
    return r
fam = [("Cv", c, k) for c in CON for k in KEYS]; adj = dict(zip(fam, holm([V[f][2] for f in fam])))
print("Holm over the 30 cross-validated contrasts, adjusted p < 0.05:")
for f in fam:
    if adj[f] < .05: print("  ", f[1:], tex(*V[f][:2]), f"raw {V[f][2]:.4f} adj {adj[f]:.4f}")
fam3 = [("Cv", c, k) for c in ("Vol", "Sel") for k in KEYS]; a3 = dict(zip(fam3, holm([V[f][2] for f in fam3])))
print("Holm over the 10 attribution contrasts:", {f[1] + f[2]: round(a3[f], 4) for f in fam3})
for k in ("FI", "Ped"):
    for p, n, S in (("Orig", "r0", S20), ("Pers", "c05s", S40)):
        A = ARM[p][0]; cl = out(f"{n}_cli")
        M[f"R{p}Btw{k}"] = tex(*stat(diff(cl, A["fle"], k, S))[:2])[1:-1]; M[f"R{p}Wit{k}"] = tex(*stat(diff(A["ce"], cl, k, S))[:2])[1:-1]
        print("between/within", p, k, M[f"R{p}Btw{k}"], M[f"R{p}Wit{k}"])
# buffer oracle, rejecting teacher
bo = out("bufor_sel"); M["RBufCa"] = tex(*stat(diff(bo, ca, "FI", S20))[:2])[1:-1]; M["RBufEnc"] = tex(*stat(diff(bo, raw("oracle_ipw", 1/3), "FI", S20))[:2])[1:-1]
for k, m in (("ce", "fed_detected"), ("ca", "fed_classbal"), ("la", "fed_la")):
    n = k.capitalize(); rj, no, br = out(f"rej_{k}"), raw(m, 1.0, stat="cfar", suf="_S1"), raw(m, 1.0, stat="cfar", suf="_S1_F0.01_C144")
    M[f"RRejNom{n}"] = tex(*stat(diff(rj, no, "FI", S20))[:2])[1:-1]; M[f"RRejRnd{n}"] = tex(*stat(diff(rj, br, "FI", S20))[:2])[1:-1]
expo = lambda f, S: np.mean([np.sum(f(s)["n_trained"]) for s in S]); skip = lambda f, S: np.mean([np.sum(f(s)["skipped_clients"]) for s in S])
for a, f in (("Inf", ce), ("Per", out("r0_fle"))):
    M[f"RExp{a}"] = f"{expo(f, S20):.0f}"; M[f"RSkip{a}"] = f"{skip(f, S20):.0f}"
M["RExpFull"] = f"{expo(full, S20):.0f}"; M["RExpHet"] = f"{expo(out('het_ce'), S20):.0f}"
lv = lambda a, k: 100 * np.mean([KEYS[k](out(f"cv{f}_{a}")(s)["final"]) for f in range(6) for s in range(201, 206)])
for a in ("ce", "fle", "full"): M[f"RCvPed{a.capitalize()}"] = f"{lv(a, 'Ped'):.1f}"; M[f"RCvFI{a.capitalize()}"] = f"{lv(a, 'FI'):.1f}"
# class means of the admission probability and of the fraction detected at least once, main split, eta=1/3, rho=0
sys.path.insert(0, P); import run5; from src.sensing.inclusion import detection_probability_eta
st = run5.store(); tr = st._splits["train"]; pa = detection_probability_eta(1/3, st._g[tr]); pc = np.array([pa[st._y[tr] == c].mean() for c in range(3)])
inc = np.array([[out("logit_ce")(s)["inc"][c] for c in "012"] for s in range(101, 111)]).mean(0)
M["RRatioAdm"] = f"{pc[2] / pc[0]:.1f}"; M["RRatioInc"] = f"{inc[2, 0] / inc[0, 0]:.1f}"
print("admission per class", pc.round(3), "overall", pa.mean().round(3), "ever/predicted per class", inc.round(3).tolist())
# persistence at the 5 s lag, idle client slots
for c, x, y in (("Tot", out("c5s_inf"), full), ("Vol", out("c5s_fle"), full), ("Sel", out("c5s_inf"), out("c5s_fle"))): M[f"RFive{c}FI"] = tex(*stat(diff(x, y, "FI", S40))[:2])[1:-1]
M["RSkipFull"] = f"{skip(full, S20):.0f}"; M["RSkipHet"] = f"{skip(out('het_ce'), S20):.0f}"; M["RSkipInfPct"] = f"{skip(ce, S20) / 6.4:.0f}"
# direct test of volume against selection, D = V - S = 2P - F - I, paired; participation over the original logs
def cvm(a, q): return np.array([np.mean([q(out(f"cv{f}_{a}")(s)) for s in range(201, 206)]) for f in range(6)])
def each(f, S, q): return np.array([q(f(s)) for s in S])
expq = lambda d: float(np.sum(d["n_trained"])); unq = lambda d: d["skipped_clients"] / 6.4; emq = lambda d: float(np.sum(np.array(d["n_trained"]) == 0))
for p, (A, Sa, _) in ARM.items():
    M[f"R{p}VmS"] = tex(*stat(diff(A["fle"], A["full"], "FI", Sa) - diff(A["ce"], A["fle"], "FI", Sa))[:2])[1:-1]
x = folds("fle", "full", "FI") - folds("ce", "fle", "FI"); s3 = stat(x)
M["RCvVmS"] = tex(*s3[:2])[1:-1]; M["RCvVmSLo"], M["RCvVmSHi"] = f"{s3[0] - s3[1]:+.1f}", f"{s3[0] + s3[1]:+.1f}"; M["RCvVmSP"] = f"{s3[2]:.3f}"; M["RCvVmSNeg"] = str(int((x < 0).sum()))
for a, n in (("full", "Full"), ("fle", "Per"), ("ce", "Inf")):
    M[f"RCvExp{n}"] = f"{cvm(a, expq).mean():,.0f}".replace(",", "\\,"); M[f"RCvUpd{n}"] = f"{640 - 6.4 * cvm(a, unq).mean():.0f}"
    M[f"RCvUn{n}"] = f"{cvm(a, unq).mean():.1f}"; M[f"RCvEmp{n}"] = f"{cvm(a, emq).mean():.1f}"; M[f"RCvBal{n}"] = f"{lv(a, 'Bal'):.1f}"; M[f"RCvCyc{n}"] = f"{lv(a, 'Cyc'):.1f}"
M["RCvUnTot"] = tex(*stat(cvm("ce", unq) - cvm("full", unq))[:2])[1:-1]; M["RCvUnSel"] = tex(*stat(cvm("ce", unq) - cvm("fle", unq))[:2])[1:-1]
M["RCvExpSel"] = f"{stat(cvm('ce', expq) - cvm('fle', expq))[0]:+.0f}\\pm{stat(cvm('ce', expq) - cvm('fle', expq))[1]:.0f}"
for a, f in (("Inf", ce), ("Per", out("r0_fle"))): M[f"ROrigExp{a}"] = f"{each(f, S40, expq).mean():,.0f}".replace(",", "\\,"); M[f"ROrigUn{a}"] = f"{each(f, S40, unq).mean():.1f}"
M["ROrigUnSel"] = tex(*stat(each(ce, S40, unq) - each(out("r0_fle"), S40, unq))[:2])[1:-1]
M["RCvDcCePed"] = tex(*stat(folds("dc", "ce", "Ped"))[:2])[1:-1]
for c, k in (("Sel", "Ped"), ("DcCa", "Ped"), ("Tot", "FI"), ("Vol", "FI"), ("CaCe", "FI"), ("Tot", "Ped")): M[f"RHolm{c}{k}"] = f"{adj['Cv', c, k]:.3f}"
# per-fold and window robustness of the selection effect on pedestrian recall
M["RCvSelPedNeg"] = str(int((folds("ce", "fle", "Ped") < 0).sum())); M["RCvVolFINeg"] = str(int((folds("fle", "full", "FI") < 0).sum()))
nu = j(f"{P}/nuscenes_persistence_tol0.5.json")["primary (range<=50 m, >=5 lidar pts)"]
open(f"{H}/numbers_v3.tex", "w").write("% generated by make_attribution_outputs.py\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(M.items())))

L = ["% generated by make_attribution_outputs.py", r"\begin{table*}[t]", r"\centering",
     r"\caption{Loss attribution and correction gains under four protocols (points). The gate operates at $\eta=1/3$ except in the varying protocol, where each vehicle redraws $\eta_k(t)$ from $[1/3,3]$. $^{\ast}$: the unadjusted 95\% interval excludes zero. $^{\dagger}$: Holm-adjusted $p<0.05$ within the 30 cross-validated contrasts, which are the only ones adjusted. Attribution on the main split and under persistent misses uses 40 seeds, the other entries of the first three columns 20 seeds, and the cross-validation six folds.}", r"\label{tab:attribution}",
     r"\renewcommand{\arraystretch}{1.06}", r"\footnotesize", r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{@{}l l c c c c@{}}", r"\toprule",
     r"\textbf{Contrast} & \textbf{Metric} & \textbf{Main split} & \textbf{Persistent misses} & \textbf{Varying} $\bm{\eta_k(t)}$ & \textbf{Six-fold CV} \\", r"\midrule"]
for i, c in enumerate(CON):
    if c == "CaCe": L.append(r"\midrule")
    elif i: L.append(r"\addlinespace[1.5pt]")
    for q, k in enumerate(KEYS): L.append(f"{LAB[c] if q == 0 else ''} & {NAME[k]} & " + " & ".join(tex(*V[p, c, k][:2], star=True, holm=p == "Cv" and adj["Cv", c, k] < .05) for p in ("Orig", "Pers", "Het", "Cv")) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", "", r"\begin{table}[t]", r"\centering",
      r"\caption{Persistence of radar misses measured on nuScenes (latent correlation between keyframes, with 95\% bootstrap interval). Never detected: tracks with at least 10 eligible keyframes, measured and expected under independent misses.}", r"\label{tab:persistence}",
      r"\renewcommand{\arraystretch}{1.08}", r"\footnotesize", r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{@{}l c c c c c@{}}", r"\toprule",
      r" & & \multicolumn{2}{c}{\textbf{Correlation at lag}} & \multicolumn{2}{c}{\textbf{Never det. (\%)}} \\", r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
      r"\textbf{Class} & \textbf{Miss} & 0.5 s & 5 s & Meas. & Indep. \\", r"\midrule"]
for c in ("pedestrian", "cyclist", "car"):
    d = nu[c]; r = lambda q: f"{d['rho'][q][0]:.2f} {{\\scriptsize[{d['rho'][q][1]:.2f}, {d['rho'][q][2]:.2f}]}}"
    L.append(f"{c.capitalize()} & {d['miss']:.2f} & {r('0.5s')} & {r('5s')} & {100*d['never_detected']:.1f} & {100*d['never_if_independent']:.1f}" + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
open(f"{H}/tables_v3.tex", "w").write("\n".join(L))
# participation, cross-validation averages of the original runs
T = [r"\begin{table}[t]", r"\centering", r"\caption{Vehicle participation and accuracy at $\eta=1/3$ in the six-fold cross-validation (averages per run of 80 rounds with 640 invitations). Training exposure counts the local samples of all updates, and a crop counts again in every update that uses it.}",
     r"\label{tab:participation}", r"\renewcommand{\arraystretch}{1.06}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}l r r r@{}}", r"\toprule",
     r"\textbf{Quantity} & \textbf{Fed-Full} & \textbf{Fleet-permuted} & \textbf{Informative} \\", r"\midrule"]
for lab, k in (("Training exposure (samples)", "Exp"), ("Updates returned", "Upd"), (r"Invitations without update (\%)", "Un"), ("Rounds without any update", "Emp"),
               (r"Macro-F1 (\%)", "FI"), (r"Balanced accuracy (\%)", "Bal"), (r"Pedestrian recall (\%)", "Ped"), (r"Cyclist recall (\%)", "Cyc")):
    v = [M[f"RCv{k}{n}"] if k in ("Exp", "Upd", "Un", "Emp", "Bal", "Cyc") else f"{lv(a, k):.1f}" for a, n in (("full", "Full"), ("fle", "Per"), ("ce", "Inf"))]
    if k == "FI": T.append(r"\midrule")
    T.append(f"{lab} & " + " & ".join(v) + r" \\")
open(f"{H}/table_participation.tex", "w").write("\n".join(T + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]))
# complete Holm list for the supplement
fp = lambda p: r"$<$0.001" if p < .001 else f"{p:.3f}"
G = [r"\begin{tabular}{@{}l l r r r r c@{}}", r"\toprule", r"\textbf{Contrast} & \textbf{Metric} & \textbf{Mean} & \textbf{95\% interval} & \textbf{Raw $p$} & \textbf{Holm $p$} & \textbf{Folds $<0$} \\", r"\midrule"]
for i, c in enumerate(CON):
    if i: G.append(r"\addlinespace[2pt]")
    for q, k in enumerate(KEYS):
        m, h, p = V["Cv", c, k]; neg = int((folds(*CON[c], k) < 0).sum())
        G.append(f"{LAB[c] if q == 0 else ''} & {NAME[k]} & ${m:+.2f}$ & $[{m-h:+.2f},\\,{m+h:+.2f}]$ & {fp(p)} & {fp(adj['Cv', c, k])} & {neg}/6" + r" \\")
W = [r"\begin{tabular}{@{}l l r r r r r r@{}}", r"\toprule", r"\textbf{Effect} & \textbf{Metric} & " + " & ".join(rf"\textbf{{Fold {f + 1}}}" for f in range(6)) + r" \\", r"\midrule"]
fv = {(c, k): folds(*CON[c], k) for c in ("Tot", "Vol", "Sel") for k in KEYS}
for k in KEYS: fv["VmS", k] = fv["Vol", k] - fv["Sel", k]
for c, l in (("Tot", "Total"), ("Vol", "Volume $V$"), ("Sel", "Selection $S$"), ("VmS", "$V-S$")):
    for k in ("FI", "Bal", "Ped"): W.append(f"{l if k == 'FI' else ''} & {NAME[k]} & " + " & ".join(f"${x:+.2f}$" for x in fv[c, k]) + r" \\")
open(f"{H}/table_folds.tex", "w").write("\n".join(W + [r"\bottomrule", r"\end{tabular}", ""]))
open(f"{H}/table_holm.tex", "w").write("\n".join(G + [r"\bottomrule", r"\end{tabular}", ""]))
for k in sorted(M): print(k, M[k])
