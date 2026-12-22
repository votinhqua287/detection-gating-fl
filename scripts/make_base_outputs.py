"""
Base output generator.

Reads results/grid/raw/*.json and writes into outputs/ (or $OUTPUT_DIR):
  figures S1..S6 (the paper uses S1 and S2),
  numbers_sensors.tex   (macros used in the text),
  tables_rev_main.tex, tables_rev_robust.tex and paired_contrasts.txt
  (extra diagnostics that the paper does not include).

Run:  python scripts/make_base_outputs.py
"""
from __future__ import annotations
import os, sys, json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.paths import crops
RAW = os.path.join(ROOT, "results", "grid", "raw")
# Output directory: $OUTPUT_DIR, else outputs/.
PAPER = os.environ.get("OUTPUT_DIR",
                       os.path.join(ROOT, "outputs"))
os.makedirs(PAPER, exist_ok=True)

S20 = list(range(101, 121))
S10 = list(range(101, 111))
S5 = list(range(101, 106))
ETA_MAIN = [1 / 3, 1.0, 3.0]
ETA_SWEEP = [1 / 3, 8 / 15, 2 / 3, 1.0, 4 / 3, 2.0, 3.0]
COND = {1 / 3: "Sel", 1.0: "Ref", 3.0: "Mild"}

MTAG = dict(fed_detected="Ce", fed_classbal="Ca", ipw_latent="Ipw",
            dcfed="Dc", oracle_ipw="Or", ipw_unclipped="Un",
            fed_full="Ff", central="Cen")
DISPLAY = {"fed_detected": "Fed-CE", "fed_classbal": "Fed-ClassAvg",
           "ipw_latent": "Fed-IPW", "dcfed": "DC-Fed (proposed)",
           "oracle_ipw": "Oracle-IPW", "ipw_unclipped": "IPW-Unclipped",
           "fed_full": "Fed-Full", "central": "Central-Full"}
STYLE = {"fed_detected": dict(color="#c02a2a", ls="--", marker="o"),
         "fed_classbal": dict(color="#b06f00", ls="-.", marker="s"),
         "ipw_latent": dict(color="#7b52ab", ls=":", marker="v"),
         "dcfed": dict(color="#0b5bd3", ls="-", marker="d"),
         "oracle_ipw": dict(color="#0a9396", ls="--", marker="x"),
         "ipw_unclipped": dict(color="#888888", ls=":", marker="+"),
         "fed_full": dict(color="#1a7a3a", ls="-", marker="^"),
         "central": dict(color="#444444", ls=":", marker="")}
# Every figure that reaches the manuscript is typeset in the body face, so a
# reader does not meet two font families on the same page.
TIMES = {"font.family": "serif",
         "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
         "mathtext.fontset": "stix"}
plt.rcParams.update({"font.size": 8.2, "axes.labelsize": 8.6,
                     "legend.fontsize": 6.6, "pdf.fonttype": 42, **TIMES})


def panel_letter(ax, letter, dy=-0.34):
    """Panel label below the x-axis label rather than above the axes, which
    is where this author places it."""
    ax.text(0.5, dy, letter, transform=ax.transAxes, ha="center", va="top",
            fontsize=8.6)


def key(method, seed, stat="contrast", e=1.0, a=0.5, b=256, w=10.0, d=0.0,
        c=(0.0, 0.0, 0.0), part="dir", fresh=0, r=80, min_local=32,
        width=1.0, weight_decay=1e-4, dropout=0.2):
    """Must stay byte-identical to run_main_grid.key(): suffixes appear
    only for non-default values, so keys written before the capacity study
    still name the same file."""
    cb = "_".join(f"{x:g}" for x in c)
    suf = f"_m{min_local}" if min_local != 32 else ""
    if width != 1.0:
        suf += f"_W{width:g}"
    if weight_decay != 1e-4:
        suf += f"_L{weight_decay:g}"
    if dropout != 0.2:
        suf += f"_D{dropout:g}"
    return (f"{method}_s{seed}_st{stat}_e{e:.4g}_a{a:g}_b{b}_w{w:g}"
            f"_d{d:g}_c{cb}_p{part}_f{fresh}_r{r}{suf}")


def load(k):
    p = os.path.join(RAW, k + ".json")
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def finals(method, seeds, **kw):
    out = []
    for s in seeds:
        if method == "central":
            r = load(f"central_s{s}_st{kw.get('stat', 'contrast')}")
        else:
            r = load(key(method, s, **kw))
        if r:
            out.append(r["final"])
    return out


def col(fin, field):
    if field == "cyc":
        return np.array([f["recall"][1] for f in fin])
    if field == "ped":
        return np.array([f["recall"][0] for f in fin])
    if field == "car":
        return np.array([f["recall"][2] for f in fin])
    return np.array([f[field] for f in fin])


def mci(v, conf=0.95):
    v = np.asarray(v, float)
    n = len(v)
    m = float(v.mean())
    if n < 2:
        return m, 0.0
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * v.std(ddof=1) / math.sqrt(n)
    return m, float(h)


def paired(a, b):
    n = min(len(a), len(b))
    return mci(np.asarray(a[:n], float) - np.asarray(b[:n], float))


def fmt(x, dec=1):
    return f"{x:.{dec}f}"


def ci_str(m, h, dec=1):
    return f"{m:+.{dec}f}\\pm{h:.{dec}f}"


def savefig(fig, name, tight=True):
    p = os.path.join(PAPER, name)
    fig.savefig(p, bbox_inches="tight" if tight else None)
    plt.close(fig)
    print("  fig ->", p)


def sweepline(ax, xs, means, st, label, logx=False):
    """House plot style: plain markered line at every simulated point,
    straight segments, no error bars and no smoothing."""
    ax.plot(xs, means, st["ls"], color=st["color"], marker=st["marker"],
            ms=4.2, lw=1.4, label=label)
    if logx:
        ax.set_xscale("log")


def frame(ax, xs, xlabel, ylabel, title=None):
    """Axis limits sit exactly on the smallest and largest swept value, and a
    panel letter goes below the x-axis label."""
    ax.set_xlim(min(xs), max(xs))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    if title:
        panel_letter(ax, title)


FLOW_W = 3.5          # IEEEtran single-column text width, in inches
FLOW_H = 1.78         # taller than the boxes need, to open the routing gaps


def flow_figure():
    """S1: sensor-to-learning flow, drawn here instead of in TikZ so that the
    whole figure set comes from one script and the manuscript needs no TikZ.

    Typeset in Times New Roman at 10 pt to match the manuscript body font. The
    canvas is exactly the column width and the axes fill it, and the file is
    written without a tight bounding box, so \\includegraphics[width=\\linewidth]
    reproduces the figure at 1:1 and the labels really are 10 pt on the page.
    """
    from matplotlib.patches import FancyBboxPatch
    fig = plt.figure(figsize=(FLOW_W, FLOW_H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # columns stop short of the right edge, leaving a routing channel there
    CX = {"l": 0.152, "c": 0.481, "r": 0.810}
    RY = {"t": 0.860, "m": 0.5, "b": 0.140}
    BW, BH = 0.289, 0.222
    FS = 10
    boxes = {
        "eta": (CX["l"], RY["t"], "operating factor\n$\\eta_k(t)$"),
        "det": (CX["c"], RY["t"],
                "detection\n$d_{k,i}\\sim\\mathrm{Bern}(p_{k,i})$"),
        "buf": (CX["r"], RY["t"], "admitted buffer\n$\\mathcal{B}_k(t)$"),
        "cand": (CX["l"], RY["m"],
                 "candidate return\n$g_{k,i}$, $\\mathbf{x}_{k,i}$"),
        "lab": (CX["c"], RY["m"], "label / teacher\n$y_{k,i}$"),
        "est": (CX["r"], RY["m"],
                "admission-time\nestimate $\\widehat{p}^{\\mathrm{adm}}_{k,i}$"),
        "agg": (CX["c"], RY["b"], "FedAvg\n$\\mathbf{w}(t+1)$"),
        "loss": (CX["r"], RY["b"],
                 "corrected loss\n$\\widehat{L}_k(\\mathbf{w};t)$"),
    }
    for x, y0, txt in boxes.values():
        ax.add_patch(FancyBboxPatch(
            (x - BW / 2, y0 - BH / 2), BW, BH,
            boxstyle="round,pad=0.003,rounding_size=0.016",
            linewidth=0.8, edgecolor="#333333", facecolor="white",
            mutation_aspect=1.0, zorder=2))
        ax.text(x, y0, txt, ha="center", va="center", fontsize=FS, zorder=3,
                linespacing=1.2)

    def edge(a, b, side_a, side_b):
        ax_, ay = boxes[a][0], boxes[a][1]
        bx, by = boxes[b][0], boxes[b][1]
        off = {"e": (BW / 2, 0), "w": (-BW / 2, 0),
               "n": (0, BH / 2), "s": (0, -BH / 2), "c": (0, 0)}
        p0 = (ax_ + off[side_a][0], ay + off[side_a][1])
        p1 = (bx + off[side_b][0], by + off[side_b][1])
        ax.annotate("", xy=p1, xytext=p0, zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color="#333333",
                                    linewidth=0.8, shrinkA=0.5, shrinkB=1.0,
                                    mutation_scale=6))

    def elbow(pts):
        """Right-angle route through the given waypoints, arrowhead on the
        last segment. Every edge in this diagram runs either horizontally or
        vertically, so a link that changes both row and column turns instead
        of cutting across the figure."""
        for p, q in zip(pts[:-2], pts[1:-1]):
            ax.plot([p[0], q[0]], [p[1], q[1]], color="#333333", lw=0.8,
                    zorder=1, solid_capstyle="round")
        ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color="#333333",
                                    linewidth=0.8, shrinkA=0, shrinkB=1.0,
                                    mutation_scale=8))

    edge("eta", "det", "e", "w")
    edge("det", "buf", "e", "w")
    # the candidate return and the teacher label both climb a row and shift a
    # column, so each turns through its own horizontal channel rather than
    # running diagonally across the middle row
    gap_lo, gap_hi = RY["m"] + BH / 2, RY["t"] - BH / 2
    ych1 = gap_lo + 0.30 * (gap_hi - gap_lo)
    ych2 = gap_lo + 0.72 * (gap_hi - gap_lo)
    xin1, xin2 = CX["c"] - 0.082, CX["c"] + 0.082
    elbow([(CX["l"], gap_lo), (CX["l"], ych1), (xin1, ych1), (xin1, gap_hi)])
    elbow([(xin2, gap_lo), (xin2, ych2), (CX["r"], ych2), (CX["r"], gap_hi)])
    edge("buf", "est", "s", "n")
    edge("est", "loss", "s", "n")
    edge("loss", "agg", "w", "e")
    # admitted samples bypass the estimator: right-angle route down the margin
    xr = 0.982
    yt, yb = RY["t"], RY["b"]
    ax.plot([CX["r"] + BW / 2, xr], [yt, yt], color="#333333", lw=0.8,
            zorder=1, solid_capstyle="butt")
    ax.plot([xr, xr], [yt, yb], color="#333333", lw=0.8, zorder=1,
            solid_capstyle="butt")
    ax.annotate("", xy=(CX["r"] + BW / 2, yb), xytext=(xr, yb), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color="#333333",
                                linewidth=0.8, shrinkA=0, shrinkB=1.0,
                                mutation_scale=8))
    savefig(fig, "S1_flow.pdf", tight=False)


def main():
    macros = {}
    # Times New Roman applies to the schematic only; the data figures keep the
    # sans-serif face of the rest of the figure set.
    with plt.rc_context({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Nimbus Roman",
                                        "DejaVu Serif"],
                         "mathtext.fontset": "stix"}):
        flow_figure()

    # ---------------- deterministic missingness (statistic = contrast) ------
    from src.data.carrada_dataset import CarradaSampleStore
    from src.sensing.inclusion import detection_probability_eta
    store = CarradaSampleStore(crops())
    tr = store.ids_by_split("train")
    y = np.array([store.label(int(s)) for s in tr])
    g = np.array([store.gain_db(int(s)) for s in tr])
    r = np.array([store.range_m(int(s)) for s in tr])
    p1 = detection_probability_eta(1.0, g)
    macros["SnsAdmitRefFrac"] = fmt(float(p1.mean()), 2)
    macros["SnsAdmitEloFrac"] = fmt(float(
        detection_probability_eta(1 / 3, g).mean()), 2)
    macros["SnsAdmitEhiFrac"] = fmt(float(
        detection_probability_eta(3.0, g).mean()), 2)
    macros["SnsMissRefPct"] = fmt(100 * (1 - float(p1.mean())), 0)
    for c, tag in [(0, "Ped"), (1, "Cyc"), (2, "Car")]:
        macros[f"SnsAdmit{tag}Pct"] = fmt(100 * float(p1[y == c].mean()), 0)
    dq = np.digitize(g, np.quantile(g, np.linspace(0.1, 0.9, 9)))
    dec_p = [float(p1[dq == q].mean()) for q in range(10)]
    macros["SnsAdmitDecileLoPct"] = fmt(100 * dec_p[0], 1)
    macros["SnsAdmitDecileHiPct"] = fmt(100 * dec_p[-1], 0)
    rb = np.digitize(r, [20.0, 35.0])
    rb_p = [float(p1[rb == b].mean()) for b in range(3)]
    for i, tag in enumerate(["Near", "Mid", "Far"]):
        macros[f"SnsAdmit{tag}Pct"] = fmt(100 * rb_p[i], 0)
    macros["SnsRangeCorr"] = fmt(float(np.corrcoef(g, r)[0, 1]), 2)

    # F2: missingness (analytic detector curves)
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 1.86))
    etas = np.array([0.2, 1 / 3, 0.5, 8 / 15, 2 / 3, 1.0, 4 / 3, 2.0, 3.0, 4.0])
    names = ["Pedestrian", "Cyclist", "Car"]
    for c in range(3):
        ax[0].plot(etas, [float(detection_probability_eta(e, g[y == c]).mean())
                          for e in etas], marker="o", ms=3, label=names[c])
    ax[0].plot(etas, [float(detection_probability_eta(e, g).mean())
                      for e in etas], "k--", lw=1.1, label="All classes")
    ax[0].axvline(1.0, color="gray", lw=0.8, ls=":")
    ax[0].set_xscale("log")
    # a tick at every evaluated point, but only the three named operating
    # conditions carry a label, because ten log-spaced labels would collide
    ax[0].set_xticks(etas)
    ax[0].set_xticklabels(["1/3" if abs(e - 1 / 3) < 1e-9 else
                           "1" if e == 1.0 else "3" if e == 3.0 else ""
                           for e in etas])
    ax[0].minorticks_off()
    frame(ax[0], etas, "Detector operating factor $\\eta$",
          "Admission probability", "(a)")
    ax[0].legend()
    ax[1].bar(np.arange(1, 11), dec_p, 0.62, color="#0b5bd3")
    for i, (lab, v) in enumerate(zip(["$<$20 m", "20–35 m", "$>$35 m"],
                                     rb_p)):
        ax[1].annotate(f"{lab}: {v:.2f}", xy=(0.03, 0.93 - 0.085 * i),
                       xycoords="axes fraction", fontsize=6.8)
    ax[1].set_xticks(np.arange(1, 11))
    ax[1].set_xlabel("Return-statistic decile")
    ax[1].set_ylabel("Admission probability at $\\eta=1$")
    ax[1].grid(alpha=0.3, axis="y")
    panel_letter(ax[1], "(b)")

    # (c) what the duplicate-free FIFO buffer leaves of that selection by the
    # time a client trains. Measured by scripts/buffer_selection.py, which
    # replays the admission process exactly and trains nothing.
    bsel = os.path.join(ROOT, "results", "grid", "buffer_selection.json")
    if os.path.exists(bsel):
        rows = {r["label"]: r for r in json.load(open(bsel))}
        labs = ["eta=0.3333", "eta=1", "eta=3"]
        xs = [1 / 3, 1.0, 3.0]
        series = [("tv_decile", "#c02a2a", "o", "-",
                   "Buffer vs partition, decile"),
                  ("buf_admit_lo", "#0a9396", "d", "-.",
                   "Weakest decile, buffer/partition share"),
                  ("coverage", "#0b5bd3", "v", ":", "Partition in buffer"),
                  ("tv_class", "#b06f00", "s", "--",
                   "Buffer vs partition, class")]
        for f, cl, mk, ls, lab in series:
            ys = [rows[l][f]["mean"] for l in labs if l in rows]
            if len(ys) == len(xs):
                ax[2].plot(xs, ys, ls, color=cl, marker=mk, ms=3.6, lw=1.2,
                           label=lab)
        ax[2].set_xscale("log")
        ax[2].set_xlim(min(xs), max(xs))
        ax[2].set_xticks(xs)
        ax[2].set_xticklabels(["1/3", "1", "3"])
        ax[2].minorticks_off()
        ax[2].set_ylim(0.0, 1.30)
        ax[2].set_xlabel("Detector operating factor $\\eta$")
        ax[2].set_ylabel("Fraction")
        ax[2].grid(alpha=0.3)
        ax[2].legend(loc="upper left", fontsize=5.6, framealpha=0.9,
                     handletextpad=0.35, borderpad=0.3)
        panel_letter(ax[2], "(c)")
    fig.tight_layout(pad=0.5)
    fig.subplots_adjust(bottom=0.30)
    savefig(fig, "S2_missingness.pdf")

    # ---------------- main grid ----------------
    M6 = ["fed_detected", "fed_classbal", "ipw_latent", "dcfed",
          "oracle_ipw", "ipw_unclipped"]
    F = {}          # (method, eta) -> finals list
    for e in ETA_MAIN:
        for m in M6:
            F[(m, e)] = finals(m, S20, e=e)
    F[("fed_full", 1.0)] = finals("fed_full", S20)
    F[("central", 1.0)] = finals("central", S20)

    def n_of(m, e):
        return len(F[(m, e)])

    missing = [(m, e, n_of(m, e)) for (m, e) in F if n_of(m, e) < 5]
    if missing:
        print("[warn] sparse cells:", missing)

    # per-method macros at the three conditions
    METRICS = [("f1", "Fone"), ("balacc", "Ba"), ("cyc", "Cyc"),
               ("ped", "Ped"), ("car", "Car"),
               ("min_recall", "Min"), ("balce", "Bce"), ("aeff", "Aeff")]
    DERIVED = ("cyc", "ped", "car")
    for (m, e), fin in F.items():
        if not fin:
            continue
        cond = COND.get(e, "Ref")
        for fld, mt in METRICS:
            if fld not in DERIVED and fld not in fin[0]:
                continue
            vals = col(fin, fld)
            scale = 1.0 if fld == "balce" else 100.0
            mm, hh = mci(scale * vals)
            dec = 3 if fld == "balce" else 1
            macros[f"Sns{mt}{MTAG[m]}{cond}"] = fmt(mm, dec)
            macros[f"Sns{mt}{MTAG[m]}{cond}CI"] = f"{fmt(mm, dec)}\\pm{fmt(hh, dec)}"

    # paired pre-specified contrasts
    CONTRASTS = [("fed_classbal", "fed_detected", "CaCe"),
                 ("ipw_latent", "fed_detected", "IpwCe"),
                 ("dcfed", "fed_detected", "DcCe"),
                 ("dcfed", "fed_classbal", "DcCa"),
                 ("oracle_ipw", "fed_classbal", "OrCa"),
                 ("oracle_ipw", "dcfed", "OrDc"),
                 ("ipw_unclipped", "dcfed", "UnDc")]
    gate_lines = ["# Paired contrasts",
                  "",
                  "Pre-specified primary targets: cyclist recall @ selective"
                  " (eta=1/3), worst-class (min) recall @ selective, latent"
                  " balanced accuracy @ selective. 20 paired seeds, 95% t CI.",
                  ""]
    for e in ETA_MAIN:
        cond = COND[e]
        gate_lines.append(f"## eta = {e:.3g} ({cond})")
        for a, b, tag in CONTRASTS:
            fa, fb = F[(a, e)], F[(b, e)]
            if not fa or not fb:
                continue
            for fld, mt in [("f1", "Fone"), ("balacc", "Ba"), ("cyc", "Cyc"),
                            ("min_recall", "Min"), ("aeff", "Aeff")]:
                dm, dh = paired(100 * col(fa, fld), 100 * col(fb, fld))
                macros[f"SnsD{tag}{mt}{cond}CI"] = ci_str(dm, dh)
                macros[f"SnsD{tag}{mt}{cond}"] = f"{dm:+.1f}"
                concl = "CONCLUSIVE" if abs(dm) > dh else "inconclusive"
                gate_lines.append(
                    f"  {a}-{b} {fld}: {dm:+.2f} +/- {dh:.2f}  [{concl}]")
        gate_lines.append("")
    # gating vs ungated reference
    for e in ETA_MAIN:
        for fld, mt in [("f1", "Fone"), ("cyc", "Cyc"), ("ped", "Ped"),
                        ("min_recall", "Min")]:
            dm, dh = paired(100 * col(F[("fed_detected", e)], fld),
                            100 * col(F[("fed_full", 1.0)], fld))
            macros[f"SnsDCeFf{mt}{COND[e]}CI"] = ci_str(dm, dh)
    macros["SnsCycFf"] = fmt(100 * col(F[("fed_full", 1.0)], "cyc").mean())
    macros["SnsFoneFf"] = fmt(100 * col(F[("fed_full", 1.0)], "f1").mean())
    macros["SnsFoneCen"] = fmt(100 * col(F[("central", 1.0)], "f1").mean())
    # ESS diagnostics
    for m in ("dcfed", "ipw_unclipped", "fed_classbal"):
        fin = F[(m, 1 / 3)]
        if fin:
            macros[f"SnsEss{MTAG[m]}Sel"] = fmt(
                100 * np.mean([f["ess_ratio"] for f in fin]), 0)
    fin = F[("dcfed", 1 / 3)]
    if fin:
        macros["SnsPhatMaeDcSel"] = fmt(
            float(np.mean([f["phat_mae"] for f in fin])), 3)
    fin = F[("ipw_unclipped", 1 / 3)]
    if fin:
        macros["SnsWmaxUnSel"] = fmt(
            float(np.mean([f["w_seen_max"] for f in fin])), 0)

    with open(os.path.join(PAPER, "paired_contrasts.txt"), "w") as fh:
        fh.write("\n".join(gate_lines))
    print("  contrasts -> paired_contrasts.txt")

    # ---------------- F3 learning curves @ selective ----------------
    fig, ax = plt.subplots(figsize=(3.5, 1.85))
    curve_m = ["fed_full", "fed_detected", "fed_classbal", "ipw_latent",
               "dcfed", "oracle_ipw"]
    for m in curve_m:
        e = 1.0 if m == "fed_full" else 1 / 3
        runs = [load(key(m, s, e=e)) if m != "fed_full"
                else load(key(m, s)) for s in S20]
        runs = [x for x in runs if x]
        if not runs:
            continue
        A = np.array([x["f1"] for x in runs])
        mean = 100 * A.mean(0)
        xr = np.arange(1, len(mean) + 1)
        st = STYLE[m]
        ax.plot(xr, mean, st["ls"], color=st["color"], marker=st["marker"],
                markevery=10, ms=3.4, lw=1.3, label=DISPLAY[m])
        ax.set_xlim(1, len(mean))
    if F[("central", 1.0)]:
        cen = float(100 * col(F[("central", 1.0)], "f1").mean())
        ax.axhline(cen, color="#444444", ls=":", lw=1.1, label="Central-Full")
    ax.set_xlabel("FL round")
    ax.set_ylabel("Macro-F1 (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=5.4, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), frameon=False)
    savefig(fig, "S3_curves.pdf")

    # ---------------- F4 eta sweep (macro-F1 only) ----------------
    # Cyclist recall has no monotone dependence on eta at twenty paired seeds,
    # so it is reported in the tables instead of as a sweep curve.
    SW = ["fed_detected", "fed_classbal", "dcfed", "oracle_ipw"]
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    for m in SW:
        xs, mf = [], []
        for e in ETA_SWEEP:
            # 20 paired seeds at every point, so the curve is paired across eta
            # and a step from one operating point to the next is not confounded
            # by a change of seed set.
            fin = finals(m, S20, e=e)
            if not fin:
                continue
            xs.append(e)
            mf.append(mci(100 * col(fin, "f1"))[0])
        sweepline(ax, xs, mf, STYLE[m], DISPLAY[m], logx=True)
    ffm = mci(100 * col(F[("fed_full", 1.0)], "f1"))[0]
    ax.axhline(ffm, color=STYLE["fed_full"]["color"], ls=":", lw=1.1,
               label="Fed-Full (ungated)")
    ax.set_xticks(ETA_SWEEP)
    ax.set_xticklabels(["1/3", "8/15", "2/3", "1", "4/3", "2", "3"])
    ax.minorticks_off()
    frame(ax, ETA_SWEEP, "Detector operating factor $\\eta$",
          "Final macro-F1 (%)")
    ax.legend(fontsize=5.4, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), frameon=False)
    savefig(fig, "S5_energy.pdf")
    # largest adjacent-point drop on the sweep, for the prose
    for m in SW:
        mu = [mci(100 * col(finals(m, S20, e=e), "f1"))[0] for e in ETA_SWEEP]
        macros[f"SnsSweepDrop{MTAG[m]}"] = fmt(
            max(0.0, -min(np.diff(mu))), 1)

    # ---------------- F5 per-class bars @ selective ----------------
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    bar_m = ["fed_full", "fed_detected", "fed_classbal", "ipw_latent",
             "dcfed", "oracle_ipw"]
    width = 0.13
    xs = np.arange(3)
    for j, m in enumerate(bar_m):
        e = 1.0 if m == "fed_full" else 1 / 3
        fin = F[(m, e)]
        if not fin:
            continue
        R = np.array([f["recall"] for f in fin])
        mean = 100 * R.mean(0)
        ax.bar(xs + (j - 2.5) * width, mean, width,
               color=STYLE[m]["color"], label=DISPLAY[m])
    ax.set_xticks(xs)
    ax.set_xticklabels(["Pedestrian", "Cyclist", "Car"])
    ax.set_ylabel("Per-class recall (%)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=5.4, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), frameon=False)
    savefig(fig, "S4_perclass.pdf")

    # ------- F6 calibration bias (a) and weight cap (b), macro-F1 -------
    BIAS = [-4.0, -2.0, 0.0, 2.0, 4.0]
    WM = [2.0, 5.0, 10.0, 20.0]
    XINF = 32.0        # pseudo-abscissa for the uncapped variant
    fig, ax = plt.subplots(1, 2, figsize=(7.05, 2.0))
    for m, pts in [("dcfed", BIAS), ("ipw_unclipped", [-4.0, 0.0, 4.0])]:
        xs, mf = [], []
        for d in pts:
            fin = finals(m, S20 if d == 0.0 else S10, e=1.0, d=d)
            if not fin:
                continue
            xs.append(d)
            mf.append(mci(100 * col(fin, "f1"))[0])
        sweepline(ax[0], xs, mf, STYLE[m], DISPLAY[m])
    for refm, lsty in [("fed_classbal", "-."), ("oracle_ipw", "--"),
                       ("fed_detected", ":")]:
        mm, _ = mci(100 * col(F[(refm, 1.0)], "f1"))
        ax[0].axhline(mm, color=STYLE[refm]["color"], ls=lsty, lw=1.0,
                      label=DISPLAY[refm])
    cb = finals("dcfed", S10, e=1.0, c=(3.0, 3.0, -3.0))
    if cb:
        ax[0].plot([0], [100 * col(cb, "f1").mean()], marker="*", ms=9,
                   ls="", color="#222222", label="Class-dep. bias")
        dm, dh = paired(100 * col(cb, "f1"),
                        100 * col(F[("dcfed", 1.0)][:len(cb)], "f1"))
        macros["SnsDCBiasDcCI"] = ci_str(dm, dh)
    ax[0].set_xticks(BIAS)
    frame(ax[0], BIAS, "Detector calibration bias $\\delta$ (dB)",
          "Final macro-F1 (%)", "(a)")
    ax[0].legend(fontsize=5.6, ncol=2)

    ecol = {1 / 3: "#c02a2a", 1.0: "#0b5bd3"}
    els = {1 / 3: "--", 1.0: "-"}
    for e in [1 / 3, 1.0]:
        xs, mf = [], []
        for w in WM:
            fin = F[("dcfed", e)] if w == 10.0 else finals(
                "dcfed", S10, e=e, w=w)
            if not fin:
                continue
            xs.append(w)
            mf.append(mci(100 * col(fin, "f1"))[0])
        st = dict(color=ecol[e], ls=els[e], marker="o")
        sweepline(ax[1], xs, mf, st,
                  f"DC-Fed, $\\eta={'1/3' if e < 1 else '1'}$", logx=True)
        unc = F[("ipw_unclipped", e)]
        if unc:
            # the uncapped point sits on the frame, so it must not be clipped
            ax[1].plot([XINF], [mci(100 * col(unc, "f1"))[0]], marker="+",
                       ms=8, mew=1.6, color=ecol[e], ls="", clip_on=False)
    ax[1].plot([], [], marker="+", ms=8, color="#666666", ls="",
               label="Unclipped ($\\omega_{\\max}=\\infty$)")
    ax[1].set_xticks(WM + [XINF])
    ax[1].set_xticklabels(["2", "5", "10", "20", "$\\infty$"])
    ax[1].minorticks_off()
    frame(ax[1], WM + [XINF], "Weight cap $\\omega_{\\max}$",
          "Final macro-F1 (%)", "(b)")
    ax[1].legend(fontsize=5.8)
    fig.tight_layout()
    savefig(fig, "S6_mismatch_clip.pdf")

    dcb = finals("dcfed", S10, e=1.0, d=-4.0)
    if dcb:
        f1s = [100 * col(finals("dcfed", S20 if d == 0 else S10, e=1.0, d=d),
                         "f1").mean() for d in BIAS]
        macros["SnsMismatchSpanFone"] = fmt(max(f1s) - min(f1s))
        cycs = [100 * col(finals("dcfed", S20 if d == 0 else S10, e=1.0, d=d),
                          "cyc").mean() for d in BIAS]
        macros["SnsMismatchSpanCyc"] = fmt(max(cycs) - min(cycs))

    # ---------------- main tables ----------------
    def rowset(order, e):
        rows = []
        for m in order:
            fin = F[(m, 1.0)] if m in ("central", "fed_full") else F[(m, e)]
            if not fin:
                continue
            f1m = mci(100 * col(fin, "f1"))[0]
            bam = mci(100 * col(fin, "balacc"))[0]
            bc_str = (f"{mci(col(fin, 'balce'))[0]:.3f}"
                      if "balce" in fin[0] else "--")
            cym = mci(100 * col(fin, "cyc"))[0]
            mnm = mci(100 * col(fin, "min_recall"))[0]
            rows.append(
                f"{DISPLAY[m]} & {f1m:.1f} & {bam:.1f} & {bc_str} & "
                f"{cym:.1f} & {mnm:.1f} \\\\")
        return rows

    GATED = ["fed_detected", "fed_classbal", "ipw_latent", "dcfed",
             "oracle_ipw", "ipw_unclipped"]
    grp = "\\multicolumn{6}{@{}l}{\\textit{%s}} \\\\"
    main = ["\\begin{table}[t]", "\\centering",
            "\\caption{Two-by-two decomposition and references: mean over "
            "twenty paired seeds (\\%). Paired differences with confidence "
            "intervals are given in Table~\\ref{tab:diff}.}",
            "\\label{tab:main}",
            "\\renewcommand{\\arraystretch}{1.1}",
            "\\resizebox{\\columnwidth}{!}{",
            "\\begin{tabular}{@{}l c c c c c@{}}", "\\toprule",
            "\\textbf{Method} & \\textbf{Macro-F1} & \\textbf{Bal. acc.} & "
            "\\textbf{Bal. CE} & \\textbf{Rec. cyc.} & \\textbf{Min. rec.}"
            " \\\\", "\\midrule",
            grp % "Detection-free references, $\\eta=1$"]
    main += rowset(["central", "fed_full"], 1.0)
    main += ["\\midrule", grp % "Selective condition $\\eta=1/3$"]
    main += rowset(GATED, 1 / 3)
    main += ["\\midrule", grp % "Reference condition $\\eta=1$"]
    main += rowset(GATED, 1.0)
    main += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table}", ""]
    tex = ["\n".join(main)]

    # paired-difference table
    dr = ["\\begin{table}[t]\n\\centering",
          "\\caption{Paired differences at the selective condition "
          "$\\eta=1/3$ (percentage points, mean $\\pm$ 95\\% CI over twenty "
          "paired seeds).}",
          "\\label{tab:diff}",
          "\\renewcommand{\\arraystretch}{1.12}",
          "\\resizebox{\\columnwidth}{!}{",
          "\\begin{tabular}{l c c c}\n\\toprule",
          "\\textbf{Contrast} & \\textbf{Macro-F1} & \\textbf{Rec. cyc.} & "
          "\\textbf{Min. rec.} \\\\\n\\midrule"]
    NAME = {"CaCe": "ClassAvg $-$ CE", "IpwCe": "IPW $-$ CE",
            "DcCe": "DC-Fed $-$ CE", "DcCa": "DC-Fed $-$ ClassAvg",
            "OrCa": "Oracle $-$ ClassAvg", "OrDc": "Oracle $-$ DC-Fed",
            "UnDc": "Unclipped $-$ DC-Fed"}
    for a, b, tag in CONTRASTS:
        cells = []
        for fld in ("f1", "cyc", "min_recall"):
            dm, dh = paired(100 * col(F[(a, 1 / 3)], fld),
                            100 * col(F[(b, 1 / 3)], fld))
            cells.append(f"${ci_str(dm, dh)}$")
        dr.append(f"{NAME[tag]} & " + " & ".join(cells) + " \\\\")
    dr += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table}", ""]
    tex.append("\n".join(dr))
    with open(os.path.join(PAPER, "tables_rev_main.tex"), "w") as fh:
        fh.write("\n\n".join(tex))
    print("  tables -> tables_rev_main.tex")

    # ---------------- robustness table ----------------
    rt = ["\\begin{table}[t]\n\\centering",
          "\\caption{Robustness checks (macro-F1 \\% / cyclist recall \\%).}",
          "\\label{tab:robust}",
          "\\renewcommand{\\arraystretch}{1.12}",
          "\\resizebox{\\columnwidth}{!}{",
          "\\begin{tabular}{l l c c}\n\\toprule",
          "\\textbf{Check} & \\textbf{Method} & \\textbf{Macro-F1} & "
          "\\textbf{Rec. cyc.} \\\\\n\\midrule"]

    def rrow(label, m, fin):
        if not fin:
            return None
        f1m, f1h = mci(100 * col(fin, "f1"))
        cym, cyh = mci(100 * col(fin, "cyc"))
        return (f"{label} & {DISPLAY[m]} & ${f1m:.1f}\\pm{f1h:.1f}$ & "
                f"${cym:.1f}\\pm{cyh:.1f}$ \\\\")

    # The fresh-only, buffered and round-budget checks are carried by paired
    # macros in the prose; only the two checks that need a full method
    # breakdown are tabulated, so the table fits the ten-page budget.
    for m in ("fed_detected", "fed_classbal", "dcfed", "fed_full"):
        row = rrow("Sequence clients ($\\eta=1$)", m,
                   finals(m, S10, e=1.0, part="seq"))
        if row:
            rt.append(row)
    rt.append("\\midrule")
    for e in ETA_MAIN:
        for m in ("fed_detected", "fed_classbal", "dcfed"):
            fin = finals(m, S10, stat="peak", e=e)
            row = rrow(f"Peak statistic, $\\eta={'1/3' if e < 1 else ('1' if e == 1 else '3')}$",
                       m, fin)
            if row:
                rt.append(row)
    rt += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table}", ""]
    with open(os.path.join(PAPER, "tables_rev_robust.tex"), "w") as fh:
        fh.write("\n".join(rt))
    print("  tables -> tables_rev_robust.tex")

    # robustness paired-contrast macros (10 seeds each)
    def pmac(name, ma, mb, fld, **kw):
        fa, fb = finals(ma, S10, **kw), finals(mb, S10, **kw)
        if fa and fb:
            dm, dh = paired(100 * col(fa, fld), 100 * col(fb, fld))
            macros[name] = ci_str(dm, dh)

    pmac("SnsDCaCeFoneSeqCI", "fed_classbal", "fed_detected", "f1",
         part="seq")
    pmac("SnsDDcCeFoneSeqCI", "dcfed", "fed_detected", "f1", part="seq")
    pmac("SnsDDcCaFoneSeqCI", "dcfed", "fed_classbal", "f1", part="seq")
    pmac("SnsDFfCeFoneSeqCI", "fed_full", "fed_detected", "f1", part="seq")
    pmac("SnsDCaCeFoneFrCI", "fed_classbal", "fed_detected", "f1",
         fresh=1, min_local=8)
    pmac("SnsDDcCaFoneFrCI", "dcfed", "fed_classbal", "f1",
         fresh=1, min_local=8)
    pmac("SnsDCaCeFoneBeCI", "fed_classbal", "fed_detected", "f1",
         min_local=8)
    pmac("SnsDDcCaFoneBeCI", "dcfed", "fed_classbal", "f1", min_local=8)
    for e2, tag in [(1 / 3, "Sel"), (1.0, "Ref"), (3.0, "Mild")]:
        pmac(f"SnsDCaCeFonePk{tag}CI", "fed_classbal", "fed_detected",
             "f1", stat="peak", e=e2)
        pmac(f"SnsDDcCaFonePk{tag}CI", "dcfed", "fed_classbal", "f1",
             stat="peak", e=e2)
        pmac(f"SnsDDcCaCycPk{tag}CI", "dcfed", "fed_classbal", "cyc",
             stat="peak", e=e2)
    a160 = finals("fed_full", S10, r=160)
    b80 = finals("fed_full", S10)
    if a160 and b80:
        dm, dh = paired(100 * col(a160, "f1"), 100 * col(b80, "f1"))
        macros["SnsDFfLongFoneCI"] = ci_str(dm, dh)
        macros["SnsFoneFfLong"] = fmt(100 * col(a160, "f1").mean())
    # paired calibration-bias shifts vs the unbiased setting (10 seeds)
    for m, mt in [("dcfed", "Dc"), ("ipw_unclipped", "Un")]:
        base = finals(m, S10, e=1.0)
        for d, dt in [(-4.0, "Neg"), (4.0, "Pos")]:
            fb = finals(m, S10, e=1.0, d=d)
            if fb and base:
                dm, dh = paired(100 * col(fb, "f1"), 100 * col(base, "f1"))
                macros[f"SnsD{mt}Bias{dt}FoneCI"] = ci_str(dm, dh)

    # alpha / buffer descriptive macros
    for aval, tag in [(0.1, "AlphaLo"), (100.0, "AlphaHi")]:
        d = finals("dcfed", S5, a=aval)
        c = finals("fed_detected", S5, a=aval)
        if d and c:
            dm, dh = paired(100 * col(d, "f1"), 100 * col(c, "f1"))
            macros[f"SnsDDcCe{tag}CI"] = ci_str(dm, dh)
    for bval, tag in [(64, "BufLo")]:
        d = finals("dcfed", S5, b=bval)
        c = finals("fed_detected", S5, b=bval)
        if d and c:
            dm, dh = paired(100 * col(d, "f1"), 100 * col(c, "f1"))
            macros[f"SnsDDcCe{tag}CI"] = ci_str(dm, dh)

    # placeholder macros
    macros.setdefault("SnsGateSummary", "\\textbf{[GATE-PENDING]}")
    macros.setdefault("SnsAbstractResults", "\\textbf{[ABSTRACT-PENDING]}")
    # data-pending macros (emitted for real once G3/G5/G6 runs exist)
    for pend in ("SnsMismatchSpanFone", "SnsMismatchSpanCyc", "SnsDCBiasDcCI",
                 "SnsDDcCeAlphaLoCI", "SnsDDcCeAlphaHiCI", "SnsDDcCeBufLoCI"):
        macros.setdefault(pend, "\\textbf{XX}")

    with open(os.path.join(PAPER, "numbers_sensors.tex"), "w") as fh:
        fh.write("% numbers_sensors.tex -- generated by make_base_outputs.py\n")
        for k2, v in sorted(macros.items()):
            fh.write(f"\\newcommand{{\\{k2}}}{{{v}}}\n")
    print(f"  macros -> numbers_sensors.tex ({len(macros)})")

    with open(os.path.join(ROOT, "results", "grid", "summary_grid.json"), "w") as fh:
        json.dump({f"{m}@{e:.3g}": {fld: col(fin, fld).tolist()
                                    for fld, _ in METRICS
                                    if fld in DERIVED or fld in fin[0]}
                   for (m, e), fin in F.items() if fin}, fh, indent=1)
    print("  summary -> results/grid/summary_grid.json")


if __name__ == "__main__":
    main()
