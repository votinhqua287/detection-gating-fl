"""Analyse the supplementary runs (protocol.md). Reads JSON only, trains nothing.
Usage: python scripts/analyze_followup.py RAW_DIR OUT_DIR
Writes contrasts.csv, arms.csv, folds.csv, cap_pairs.csv, numbers_v4.tex, table_scheduling.tex and table_detector.tex."""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import t as student, ttest_1samp

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
K, M, T, PAYLOAD, CAP = 20, 8, 80, 25699 * 32, 400
SCORES = ("f1", "bal", "ped", "cyc", "car", "worst")
COUNTS = ("exposure", "updates", "unused_pct", "empty", "vehicles", "steps")
KEYS = SCORES + COUNTS
MAIN, SEEDS = range(101, 121), range(201, 206)
GRID = "results/grid/raw/{m}_s{s}_st{st}_e{e}_a0.5_b256_w10_d0_c0_0_0_pdir_f0_r80{x}.json"


def path(arm, fold, s):
    """Stored runs of the paper for F, P, I and the stored Rayleigh runs, new runs otherwise."""
    if arm == "F":
        return ROOT / (GRID.format(m="fed_full", s=s, st="contrast", e=1, x="") if fold is None else f"persistence/out/cv{fold}_full_s{s}.json")
    if arm == "P":
        return ROOT / (f"persistence/out/r0_fle_s{s}.json" if fold is None else f"persistence/out/cv{fold}_fle_s{s}.json")
    if arm == "B_inf" and fold is None:
        return ROOT / GRID.format(m="fed_detected", s=s, st="cfar", e=0.3333, x="_S1")
    return RAW / f"{arm}_{'main' if fold is None else f'cv{fold}'}_s{s}.json"


def scores(f1, bal, rec):
    rec = np.asarray(rec)
    return [100 * x for x in (f1, bal, *rec, rec.min())]


def vector(d):
    n, R = np.array(d["n_trained"], float), d.get("rounds")
    up = M * T - d["skipped_clients"] if not R else sum(len(r["sent"]) for r in R)
    extra = [len({k for r in R for k in r["sent"]}), sum(sum(r["sgd_steps"]) for r in R)] if R else [np.nan] * 2
    return np.array(scores(d["final"]["f1"], d["final"]["balacc"], d["final"]["recall"])
                    + [n.sum(), up, 100 * (1 - up / (M * T)), (n == 0).sum()] + extra)


def capped(d, flag_bits):
    """State after the last complete round whose cumulative uplink bits stay under the cap."""
    u = np.array([len(r["sent"]) for r in d["rounds"]])
    bits = np.cumsum(u * PAYLOAD + K * flag_bits)
    r = int(np.searchsorted(bits, CAP * PAYLOAD, side="right"))     # rounds carried out
    rec = np.array(d["recall"])
    last = scores(d["f1"][r - 1], d["balacc"][r - 1], rec[r - 1])
    tail = slice(max(0, r - 5), r)
    mean5 = scores(np.mean(d["f1"][tail]), np.mean(d["balacc"][tail]), rec[tail].mean(0))
    return np.array(last + mean5 + [r, u[:r].sum(), sum(d["n_trained"][:r]), 100 * bits[r - 1] / (CAP * PAYLOAD),
                                    100 * K * flag_bits * r / bits[r - 1], float(r == T)])


CAPKEYS = SCORES + tuple(k + "_mean5" for k in SCORES) + ("rounds", "updates", "exposure", "bits_pct", "status_pct", "all_rounds")
cache = {}


def arm(name, pro, f=vector):
    key = (name, pro, f)
    if key not in cache:
        get = lambda fold, s: f(json.loads(path(name, fold, s).read_text()))
        cache[key] = np.array([get(None, s) for s in MAIN] if pro == "main" else
                              [np.mean([get(k, s) for s in SEEDS], 0) for k in range(6)])
    return cache[key]


def est(x):
    x = np.asarray(x, float); n = len(x); m = x.mean()
    h = student.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, h, (ttest_1samp(x, 0).pvalue if x.std() > 0 else np.nan)


rows, arms, folds, N = [], [], [], {}


def contrast(tag, pro, d, keys):
    for i, k in enumerate(keys):
        if np.isnan(d[:, i]).any():
            continue
        m, h, p = est(d[:, i])
        rows.append(dict(contrast=tag, protocol=pro, metric=k, n=len(d), mean=m, half95=h, lower95=m - h, upper95=m + h, p_raw=p,
                         negative=int((d[:, i] < 0).sum())))
        if pro == "cv":
            folds.extend(dict(contrast=tag, metric=k, fold=j, value=v) for j, v in enumerate(d[:, i]))


def get(tag, pro, k):
    return next(r for r in rows if (r["contrast"], r["protocol"], r["metric"]) == (tag, pro, k))


def cell(tag, pro, k, dec=1):
    r = get(tag, pro, k); star = r"^{\ast}" if abs(r["mean"]) > r["half95"] else ""
    return rf"${r['mean']:+.{dec}f}\pm{r['half95']:.{dec}f}{star}$"


FLAGS = (1, 32, 128)
blind_cap = lambda d: capped(d, 0)
ready_cap = {b: (lambda d, b=b: capped(d, b)) for b in FLAGS}
for pro in ("cv", "main"):
    v = {a: arm(a, pro) for a in ("F", "P", "A_blind", "A_ready", "B_inf", "B_fleet", "C_trace")}
    for a, x in v.items():
        arms.append(dict(arm=a, protocol=pro, n=len(x), **dict(zip(KEYS, x.mean(0)))))
    F, P, I = v["F"], v["P"], v["A_blind"]
    contrast("ready-blind", pro, v["A_ready"] - I, KEYS)
    contrast("total", pro, I - F, KEYS); contrast("volume", pro, P - F, KEYS); contrast("selection", pro, I - P, KEYS)
    contrast("volume-selection", pro, 2 * P - F - I, KEYS)
    contrast("S1 total", pro, v["B_inf"] - F, KEYS); contrast("S1 volume", pro, v["B_fleet"] - F, KEYS)
    contrast("S1 selection", pro, v["B_inf"] - v["B_fleet"], KEYS); contrast("S1 volume-selection", pro, 2 * v["B_fleet"] - F - v["B_inf"], KEYS)
    # added after the results of B were seen: do the effects differ between the two detectors?
    contrast("selection default-S1", pro, (I - P) - (v["B_inf"] - v["B_fleet"]), KEYS); contrast("volume default-S1", pro, P - v["B_fleet"], KEYS)
    contrast("composition", pro, I - v["C_trace"], KEYS); contrast("trace-fleet", pro, v["C_trace"] - P, KEYS)
    contrast("trace total", pro, v["C_trace"] - F, KEYS)
    b0 = arm("A_blind", pro, blind_cap)
    arms.append(dict(arm="cap A_blind", protocol=pro, n=len(b0), **{}) | {"cap_" + k: x for k, x in zip(CAPKEYS, b0.mean(0))})
    for b in FLAGS:
        r1 = arm("A_ready", pro, ready_cap[b])
        arms.append(dict(arm=f"cap A_ready b={b}", protocol=pro, n=len(r1)) | {"cap_" + k: x for k, x in zip(CAPKEYS, r1.mean(0))})
        contrast(f"cap ready-blind b={b}", pro, r1 - b0, CAPKEYS)
assert np.allclose(arm("A_blind", "cv")[:, :6].mean(0)[0], 46.07, atol=.01)


def table(name, data):
    keys = list(dict.fromkeys(k for r in data for k in r))
    with (OUT / name).open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, keys); w.writeheader(); w.writerows(data)


OUT.mkdir(parents=True, exist_ok=True)
table("contrasts.csv", rows); table("arms.csv", arms); table("folds.csv", folds)
pairs = []
for pro, units in (("cv", [(k, s) for k in range(6) for s in SEEDS]), ("main", [(None, s) for s in MAIN])):
    for k, s in units:
        b0 = blind_cap(json.loads(path("A_blind", k, s).read_text())); rd = json.loads(path("A_ready", k, s).read_text())
        for b in FLAGS:
            pairs.append(dict(protocol=pro, fold=k, seed=s, status_bits=b) | {f"{n}_{c}": x[CAPKEYS.index(c)] for n, x in (("blind", b0), ("ready", ready_cap[b](rd)))
                              for c in ("rounds", "updates", "bits_pct", "status_pct", "all_rounds", "f1", "ped")})
table("cap_pairs.csv", pairs)

# macros: contrast, protocol, metric. Letters only, because TeX names take no digits.
TAG = {"ready-blind": "Sch", "S1 total": "RayTot", "S1 volume": "RayVol", "S1 selection": "RaySel", "S1 volume-selection": "RayVmS", "composition": "Com", "selection default-S1": "DetSel", "volume default-S1": "DetVol",
       "trace-fleet": "Trf", "cap ready-blind b=1": "CapA", "cap ready-blind b=32": "CapB", "cap ready-blind b=128": "CapC"}
MET = dict(f1="FI", bal="Bal", ped="Ped", cyc="Cyc", car="Car", worst="Min", exposure="Exp", updates="Upd", unused_pct="Un", empty="Emp", vehicles="Veh", rounds="Rnd",
           f1_mean5="FIAvg", bal_mean5="BalAvg", ped_mean5="PedAvg", cyc_mean5="CycAvg")
whole = ("exposure", "updates")
fmt = lambda x, k: f"{x:+.0f}" if k in whole else f"{x:+.1f}"
for r in rows:
    if r["contrast"] in TAG and r["metric"] in MET:
        n = "X" + TAG[r["contrast"]] + r["protocol"].capitalize() + MET[r["metric"]]
        N[n] = f"{fmt(r['mean'], r['metric'])}\\pm{fmt(r['half95'], r['metric'])[1:]}"; N[n + "P"] = f"{r['p_raw']:.3f}"; N[n + "Neg"] = str(r["negative"])
LEV = {"A_blind": "Blind", "A_ready": "Ready", "B_inf": "RayInf", "B_fleet": "RayPer", "C_trace": "Trace",
       "cap A_blind": "CapBlind", "cap A_ready b=1": "CapReadyA", "cap A_ready b=32": "CapReadyB", "cap A_ready b=128": "CapReadyC"}
for r in arms:
    if r["arm"] in LEV:
        for k, x in r.items():
            q = k.removeprefix("cap_")
            if q in MET or q in ("status_pct", "all_rounds", "bits_pct"):
                name = MET.get(q) or {"status_pct": "Status", "all_rounds": "Full", "bits_pct": "Bits"}[q]
                N["XL" + LEV[r["arm"]] + r["protocol"].capitalize() + name] = (f"{x:.0f}" if q in whole else f"{x:.2f}" if q in ("status_pct", "all_rounds") else f"{x:.1f}")
# stored runs: pedestrian recall of DC-Fed against Fed-ClassAvg with the guarded Rayleigh detector
ped = lambda m, s: 100 * json.loads((ROOT / GRID.format(m=m, s=s, st="cfar", e=0.3333, x="_S1")).read_text())["final"]["recall"][0]
m, h, _ = est([ped("dcfed", s) - ped("fed_classbal", s) for s in MAIN]); N["XRayDcCaPed"] = f"{m:+.1f}\\pm{h:.1f}"
# where the unused invitations of the original schedule fall (cross-validation)
sent = np.array([[len(r["sent"]) for r in json.loads(path("A_blind", k, s).read_text())["rounds"]] for k in range(6) for s in SEEDS])
N["XUnEarly"], N["XUnLate"] = (f"{100 * (1 - sent[:, i:i + 20].mean() / 8):.1f}" for i in (0, 60))
N["XNever"] = f"{np.mean([20 - len({v for r in json.loads(path('A_blind', k, s).read_text())['rounds'] for v in r['sent']}) for k in range(6) for s in SEEDS]):.1f}"
N["XRoundPed"] = f"{100 * np.mean([np.abs(np.diff(np.array(json.loads(path('A_blind', k, s).read_text())['recall'])[-20:, 0])).mean() for k in range(6) for s in SEEDS]):.0f}"
(OUT / "numbers_v4.tex").write_text("% generated by analyze_followup.py\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(N.items())), encoding="utf-8")


def tabular(head, body, cols, caption, label, sep="3pt"):
    return "\n".join([r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\renewcommand{\arraystretch}{1.06}", r"\footnotesize",
                      rf"\setlength{{\tabcolsep}}{{{sep}}}", rf"\begin{{tabular}}{{@{{}}{cols}@{{}}}}", r"\toprule", head + r" \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def level(a, k, pro="cv"):
    r = next(r for r in arms if r["arm"] == a and r["protocol"] == pro); x = r.get(k, r.get("cap_" + k)); return f"{x:,.0f}".replace(",", r"\,") if k in whole and not a.startswith("cap") else f"{x:.1f}"


SHOW = (("updates", "Updates returned", 0), ("unused_pct", r"Unused opportunities (\%)", 1), ("empty", "Rounds without update", 1), ("exposure", "Training exposure", 0), ("f1", "Macro-F1", 1), ("bal", "Balanced accuracy", 1),
        ("ped", "Pedestrian recall", 1), ("cyc", "Cyclist recall", 1), ("worst", "Worst-class recall", 1))
body = [r"\multicolumn{5}{@{}l}{\textit{Equal number of rounds (80)}} \\"]
body += [f"{lab} & {level('A_blind', k)} & {level('A_ready', k)} & {cell('ready-blind', 'cv', k, d)} & {cell('ready-blind', 'main', k, d)}" + r" \\" for k, lab, d in SHOW]
body += [r"\addlinespace[2pt]", r"\multicolumn{5}{@{}l}{\textit{Common cap on uplink bits (400 model payloads, one status bit)}} \\"]
body += [f"{lab} & {level('cap A_blind', k)} & {level('cap A_ready b=1', k)} & {cell('cap ready-blind b=1', 'cv', k, d)} & {cell('cap ready-blind b=1', 'main', k, d)}" + r" \\"
         for k, lab, d in (("rounds", "Completed rounds", 1), ("updates", "Updates returned", 2), ("f1", "Macro-F1, last round", 1), ("f1_mean5", "Macro-F1, last five", 1), ("bal_mean5", "Balanced acc., last five", 1),
                            ("ped", "Ped. recall, last round", 1), ("ped_mean5", "Ped. recall, last five", 1), ("cyc", "Cyc. recall, last round", 1), ("cyc_mean5", "Cyc. recall, last five", 1))]
(OUT / "table_scheduling.tex").write_text("% generated by analyze_followup.py\n" + tabular(
    r"\textbf{Quantity} & \textbf{Blind} & \textbf{Ready} & \textbf{Difference} & \textbf{Difference}\\ & CV & CV & CV & main split", body, "l r r r r",
    r"Uplink invitations with and without a readiness flag at $\eta=1/3$ (Fed-CE, default detector). Differences are ready minus blind, over six folds and over 20 main-split seeds, with scores in \% and their differences in points. Scores at an equal number of rounds are means of the last five rounds. Under the cap, the last completed round and the mean of the last five completed rounds are given. Paired differences are computed before rounding. $^{\ast}$: the unadjusted 95\% interval excludes zero.",
    "tab:sched"), encoding="utf-8")
body = []
for i, (lab, a, b) in enumerate((("Total", "total", "S1 total"), ("Volume $V$", "volume", "S1 volume"), ("Selection $S$", "selection", "S1 selection"), ("$V-S$", "volume-selection", "S1 volume-selection"),
                                 ("Composition", "composition", None))):
    if i: body.append(r"\addlinespace[1.5pt]")
    for j, (k, m) in enumerate((("f1", "Macro-F1"), ("ped", "Ped. recall"))):
        body.append(f"{lab if j == 0 else ''} & {m} & {cell(a, 'cv', k)} & " + (f"{cell(b, 'cv', k)} & {cell(b, 'main', k)}" if b else "-- & --") + r" \\")
(OUT / "table_detector.tex").write_text("% generated by analyze_followup.py\n" + tabular(
    r"\textbf{Effect} & \textbf{Metric} & \textbf{Default} & \textbf{Rayleigh} & \textbf{Rayleigh}\\ & & CV & CV & main split", body, "l l r r r",
    r"Attribution at $\eta=1/3$ under the default and the guarded Rayleigh detector (points). The cross-validation (CV) uses six folds and the main split 20 seeds. Composition is Fed-CE minus the trace-matched control, which was run with the default detector only. $^{\ast}$: the unadjusted 95\% interval excludes zero.",
    "tab:followup"), encoding="utf-8")
# every follow-up contrast and metric, for the supplement
LABEL = {"ready-blind": "Ready $-$ blind, equal rounds", "S1 total": "Rayleigh: total", "S1 volume": "Rayleigh: volume $V$", "S1 selection": "Rayleigh: selection $S$",
         "S1 volume-selection": "Rayleigh: $V-S$", "selection default-S1": "Selection $S$: default $-$ Rayleigh", "volume default-S1": "Volume $V$: default $-$ Rayleigh", "composition": "Fed-CE $-$ trace-matched", "trace-fleet": "Trace-matched $-$ fleet-permuted"} | {
         f"cap ready-blind b={b}": f"Ready $-$ blind, equal bits, $b={b}$" for b in FLAGS}
MNAME = dict(f1="Macro-F1", bal=r"Bal.\ acc.", ped=r"Ped.\ recall", cyc=r"Cyc.\ recall", car="Car recall", worst="Worst recall", exposure="Exposure", updates="Updates",
             unused_pct=r"Unused (\%)", empty="Empty rounds", vehicles="Contributing vehicles", rounds="Completed rounds", f1_mean5="Macro-F1, last five", bal_mean5=r"Bal.\ acc., last five", ped_mean5=r"Ped.\ recall, last five", cyc_mean5=r"Cyc.\ recall, last five")
body = []
for tag, lab in LABEL.items():
    if body: body.append(r"\addlinespace[2pt]")
    first = True
    for k, m in MNAME.items():
        if {r["protocol"] for r in rows if r["contrast"] == tag and r["metric"] == k} == {"cv", "main"}:   # the stored main runs have no per-vehicle log
            d = 0 if k in whole else 1; c, n = get(tag, "cv", k), get(tag, "main", k)
            body.append(f"{lab if first else ''} & {m} & {cell(tag, 'cv', k, d)} & {c['negative']}/6 & {cell(tag, 'main', k, d)} & {n['negative']}/20" + r" \\"); first = False
(OUT / "table_followup_all.tex").write_text("\n".join([r"\begin{longtable}{@{}l l r c r c@{}}", r"\toprule", r"\textbf{Contrast} & \textbf{Metric} & \textbf{Six folds} & $<0$ & \textbf{Main split} & $<0$ \\", r"\midrule", r"\endhead",
                                          *body, r"\bottomrule", r"\end{longtable}", ""]), encoding="utf-8")
for r in rows:
    if r["protocol"] == "cv" and (r["metric"] in ("f1", "bal", "ped", "cyc", "worst", "unused_pct", "updates", "vehicles", "rounds")) and "=32" not in r["contrast"] and "=128" not in r["contrast"]:
        print(f"{r['contrast']:22s} {r['metric']:10s} {r['mean']:+9.2f} ± {r['half95']:7.2f} p={r['p_raw']:.4f} neg {r['negative']}/6")
