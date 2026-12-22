"""
Numbers, tables and figures for the comparison of corrections.

Reads results/grid/ and writes into outputs/ (or --out DIR):

  numbers_v2.tex     macros for the external-baseline comparison, the weight
                     geometry, the clipping dose response, the bias headroom
                     and the capacity sweep
  tables_v2.tex      external baselines against the internal family, and why
                     the weighting correction cannot pay
  V1_mechanism.pdf   effective sample size against macro-F1, the contrast
                     against network width, and the between- and within-class
                     split of the log-weight variance
  V2_baselines.pdf   per-class recall of the corrections
  V3_attribution.pdf paired gains of the class-average and logit-adjustment
                     corrections

Run scripts/make_base_outputs.py first, with the same output folder: macros it
owns are not repeated here.

Run:  python scripts/make_comparison_outputs.py [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
from scipy import stats                  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.paths import crops
RAW = os.path.join(ROOT, "results", "grid", "raw")
REV = os.path.join(ROOT, "results", "grid")

S20 = list(range(101, 121))
# The capacity curve is a shape rather than a single contrast, so grid group
# G23 extends exactly its cells to forty paired seeds. Everything else stays
# at twenty.
S40 = list(range(101, 141))
ETA_MAIN = [1 / 3, 1.0, 3.0]
WIDTHS = [0.5, 1.0, 2.0, 4.0]
HP = {"fed_cb": "cb_beta", "fed_ldam": "ldam_max_margin", "fed_la": "la_tau",
      "fed_gdro": "gdro_lr", "fed_focal": "focal_gamma",
      "ipw_trimmed": "trim_q"}
HP_DEFAULT = {"cb_beta": 0.999, "ldam_max_margin": 0.5, "la_tau": 1.0,
              "gdro_lr": 0.01, "focal_gamma": 2.0, "trim_q": 0.95}
DISPLAY = {"fed_detected": "Fed-CE", "fed_classbal": "Fed-ClassAvg",
           "ipw_latent": "Fed-IPW", "dcfed": "DC-Fed",
           "oracle_ipw": "Oracle-IPW", "ipw_unclipped": "IPW-Unclipped",
           "fed_full": "Fed-Full", "fed_cb": "Fed-CB~\\cite{cui2019classbalanced}",
           "fed_ldam": "Fed-LDAM-DRW~\\cite{cao2019ldam}",
           "fed_la": "Fed-LA~\\cite{menon2021logitadj}",
           "fed_focal": "Fed-Focal~\\cite{lin2017focal}",
           "fed_gdro": "Fed-GroupDRO~\\cite{sagawa2020groupdro}",
           "fed_overlap": "Fed-Overlap~\\cite{li2018overlap}",
           "ipw_trimmed": "IPW-Trimmed~\\cite{ionides2008}"}
# Body face on every figure, so a reader does not meet two font families on
# the same page.
plt.rcParams.update({"font.size": 8.2, "axes.labelsize": 8.6,
                     "legend.fontsize": 6.4, "pdf.fonttype": 42,
                     "font.family": "serif",
                     "font.serif": ["Times New Roman", "Nimbus Roman",
                                    "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

CAPS = [1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]
CAP_INF = 55.0            # plotting position of the uncapped variant
WSWEEP = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
ETA_STYLE = [(1 / 3, "#c02a2a", "o", "-", "$\\eta=1/3$"),
             (1.0, "#0b5bd3", "s", "--", "$\\eta=1$"),
             (3.0, "#1a7a3a", "d", "-.", "$\\eta=3$")]


def panel_letter(ax, letter, dy=-0.42):
    """Panel label below the x-axis label rather than above the axes."""
    ax.text(0.5, dy, letter, transform=ax.transAxes, ha="center", va="top",
            fontsize=8.6)


def sel_hparams():
    p = os.path.join(REV, "baseline_hparams.json")
    return json.load(open(p)) if os.path.exists(p) else {}


SEL = sel_hparams()


def key(method, seed, e=1.0, w=10.0, width=1.0, weight_decay=1e-4,
        dropout=0.2, mcar_p=0.0, part='dir', with_hp=True, stat='contrast',
        swerling=0, p_fa=1e-4, fa_cells=0):
    suf = ""
    if width != 1.0:
        suf += f"_W{width:g}"
    if weight_decay != 1e-4:
        suf += f"_L{weight_decay:g}"
    if dropout != 0.2:
        suf += f"_D{dropout:g}"
    if mcar_p > 0.0:
        suf += f"_M{mcar_p:g}"
    if swerling:
        suf += f"_S{swerling}"
    if p_fa != 1e-4:
        suf += f"_F{p_fa:g}"
    if fa_cells:
        suf += f"_C{fa_cells}"
    hp = HP.get(method)
    if with_hp and hp is not None and method in SEL \
            and SEL[method] != HP_DEFAULT[hp]:
        suf += f"_h{SEL[method]:g}"
    return (f"{method}_s{seed}_st{stat}_e{e:.4g}_a0.5_b256_w{w:g}"
            f"_d0_c0_0_0_p{part}_f0_r80{suf}")


def load(k):
    p = os.path.join(RAW, k + ".json")
    if not os.path.exists(p):
        return None
    try:
        d = json.load(open(p))
        return d if "final" in d else None
    except Exception:
        return None


def runs(method, seeds=None, **kw):
    return [load(key(method, s, **kw)) for s in (seeds or S20)]


def mci(v):
    v = np.asarray([x for x in v if x == x], float)
    n = len(v)
    if n == 0:
        return float("nan"), float("nan"), 0
    if n < 2:
        return float(v.mean()), 0.0, n
    return (float(v.mean()),
            float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)), n)


def fld(r, name):
    if name == "ped":
        return r["final"]["recall"][0]
    if name == "cyc":
        return r["final"]["recall"][1]
    if name == "car":
        return r["final"]["recall"][2]
    return r["final"][name]


def agg(method, name, scale=100.0, **kw):
    got = [r for r in runs(method, **kw) if r]
    if not got:
        return float("nan"), float("nan"), 0
    return mci([fld(r, name) * scale for r in got])


def paired(ma, mb, name, scale=100.0, kwa=None, kwb=None, seeds=None):
    kwa, kwb = kwa or {}, kwb or {}
    d = []
    for ra, rb in zip(runs(ma, seeds=seeds, **kwa),
                      runs(mb, seeds=seeds, **kwb)):
        if ra is None or rb is None:
            continue
        d.append((fld(ra, name) - fld(rb, name)) * scale)
    return mci(d)


_CAP_SEEDS = None


def cap_seeds():
    """Seed set of the capacity cells, forty once G23 has filled every one of
    them. The whole curve moves together, because a panel whose points carry
    different seed counts shows a noise pattern rather than a shape."""
    global _CAP_SEEDS
    if _CAP_SEEDS is None:
        full = all(load(key(m, s, e=e, width=wd)) is not None
                   for m in ("dcfed", "fed_classbal")
                   for e in ETA_MAIN for wd in WSWEEP for s in S40)
        _CAP_SEEDS = S40 if full else S20
    return _CAP_SEEDS


def ci(m, h, dec=1):
    if m != m:
        return "--"
    return f"{m:+.{dec}f}\\pm{h:.{dec}f}"


def conc(m, h):
    return h == h and abs(m) > h


def savefig(fig, out, name):
    p = os.path.join(out, name)
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("  fig ->", p)


# --------------------------------------------------------------------------
def mechanism_figure(out, macros):
    """Four panels, one claim each, all at twenty paired seeds.

    (a) macro-F1 against the weight cap, which is the dose control of the
        correction, with the no-tilt Fed-ClassAvg level marked;
    (b) macro-F1 against the effective sample size the weights actually leave,
        which is the mechanism variable;
    (c) the DC-Fed minus Fed-ClassAvg contrast against network capacity;
    (d) the weight geometry along the operating sweep, all of it training-free.
    """
    # One row, panels pulled together: (a) and (b) share the macro-F1 axis,
    # so (b) drops its tick labels, and a single eta legend serves (a)-(c).
    # That legend sits inside panel (b), in the empty high-ESS corner no
    # curve reaches, so no strip of the figure is spent on it and the panels
    # keep the full height.
    # Axes are placed by hand: (b) sits right against (a) because it has no
    # tick labels of its own, while (c) and (d) keep room for their y-labels.
    fig = plt.figure(figsize=(7.16, 2.12))
    bot, hgt = 0.295, 0.645
    ax = [fig.add_axes([0.062, bot, 0.200, hgt]),
          fig.add_axes([0.272, bot, 0.185, hgt]),
          fig.add_axes([0.540, bot, 0.190, hgt]),
          fig.add_axes([0.800, bot, 0.195, hgt])]

    # ---- (a) and (b): the dose response --------------------------------
    # Only variants of the SAME objective belong on these curves: the
    # class-normalized inverse-probability loss at a series of caps, anchored
    # by Fed-ClassAvg, which applies no tilt at all. The published
    # selection-bias baselines are not class-normalized, so they are a
    # different objective and appear in Table III instead.
    for e, cl, mk, ls, tag in ETA_STYLE:
        xs, f1s, esss = [], [], []
        for w in CAPS:
            got = [r for r in runs("dcfed", e=e, w=w) if r]
            if len(got) < len(S20):
                continue
            xs.append(w)
            f1s.append(mci([r["final"]["f1"] * 100 for r in got])[0])
            esss.append(mci([r["final"]["ess_ratio"] for r in got])[0])
        got = [r for r in runs("ipw_unclipped", e=e) if r]
        if len(got) == len(S20):
            xs.append(CAP_INF)
            f1s.append(mci([r["final"]["f1"] * 100 for r in got])[0])
            esss.append(mci([r["final"]["ess_ratio"] for r in got])[0])
        if not xs:
            continue
        ax[0].plot(xs, f1s, ls, color=cl, marker=mk, ms=3.4, lw=1.2,
                   label=tag)
        ca = agg("fed_classbal", "f1", e=e)[0]
        if ca == ca:
            ax[0].axhline(ca, color=cl, lw=0.7, ls=":", alpha=0.75)
        ax[1].plot(esss, f1s, ls, color=cl, marker=mk, ms=3.4, lw=1.2,
                   label=tag)
        if ca == ca:
            # Fed-ClassAvg is placed at its own logged effective sample size,
            # the same quantity as the DC-Fed points: class normalization
            # alone already spends sample size, so it does not sit at 1.
            got_ca = [r for r in runs("fed_classbal", e=e) if r]
            e_ca = mci([r["final"]["ess_ratio"] for r in got_ca])[0]
            tagk = {1 / 3: "Sel", 1.0: "Ref", 3.0: "Mild"}[e]
            macros["SnsEssClassAvg" + tagk] = f"{e_ca:.2f}"
            ax[1].plot([e_ca], [ca], marker="*", ms=8, color=cl, ls="none",
                       clip_on=False)
            rho = float(stats.spearmanr(np.append(esss, e_ca),
                                        np.append(f1s, ca)).statistic)
            macros["SnsEssRho" + tagk] = f"{rho:+.2f}"
    ax[0].set_xscale("log")
    ticks = CAPS + [CAP_INF]
    ax[0].set_xlim(min(ticks), max(ticks))
    ax[0].set_xticks(ticks)
    ax[0].set_xticklabels([f"{w:g}" if w in (1.5, 3, 7, 15, 30) else ""
                           for w in CAPS] + ["$\\infty$"])
    ax[0].minorticks_off()
    ax[0].set_xlabel("Weight cap $\\omega_{\\max}$")
    ax[0].set_ylabel("Macro-F1 (%)")
    ax[0].grid(alpha=0.3)
    panel_letter(ax[0], "(a)")

    ax[1].set_xlim(0.0, 1.0)
    ax[1].set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax[1].set_xticklabels(["", "0.25", "0.5", "0.75", "1"])
    ax[1].set_xlabel("Effective sample size $\\mathcal{E}$")
    lo = min(ax[0].get_ylim()[0], ax[1].get_ylim()[0])
    hi = max(ax[0].get_ylim()[1], ax[1].get_ylim()[1])
    for a in ax[:2]:
        a.set_ylim(lo, hi)
    ax[1].tick_params(labelleft=False)
    ax[1].grid(alpha=0.3)
    leg = ax[1].legend(loc="lower right", fontsize=6.4, frameon=True,
                       framealpha=0.95, borderpad=0.35, labelspacing=0.28,
                       handletextpad=0.4, handlelength=1.8,
                       borderaxespad=0.3)
    leg.get_frame().set_linewidth(0.5)
    leg.get_frame().set_edgecolor("#999999")
    leg.set_zorder(5)
    panel_letter(ax[1], "(b)")

    # ---- (c) capacity ---------------------------------------------------
    sds = cap_seeds()
    macros["SnsWidthSeeds"] = str(len(sds))
    for e, cl, mk, ls, tag in ETA_STYLE:
        xs, ys = [], []
        for wd in WSWEEP:
            dm, dh, n = paired("dcfed", "fed_classbal", "f1",
                               kwa=dict(e=e, width=wd),
                               kwb=dict(e=e, width=wd), seeds=sds)
            # only complete cells are drawn, so no point rests on a partial
            # seed set
            if n < len(sds):
                continue
            # the parameter count is fixed by the width; runs from before the
            # capacity study did not log it, so take it from any run that did
            npar = 0
            for e2 in ETA_MAIN:
                for r in runs("dcfed", e=e2, width=wd):
                    if r and int(r.get("n_params", 0)) > 0:
                        npar = int(r["n_params"])
                        break
                if npar:
                    break
            if not npar:
                continue
            xs.append(npar)
            ys.append(dm)
        if xs:
            ax[2].plot(xs, ys, ls, color=cl, marker=mk, ms=3.4, lw=1.2,
                       label=tag)
    ax[2].axhline(0.0, color="gray", lw=0.8, ls=":")
    ax[2].set_xscale("log")
    ax[2].set_xlabel("Trainable parameters")
    ax[2].set_ylabel("DC-Fed $-$ ClassAvg (pts)", labelpad=1.5)
    ax[2].grid(alpha=0.3)
    panel_letter(ax[2], "(c)")

    # ---- (d) weight geometry -------------------------------------------
    wg = os.path.join(REV, "weight_geometry.json")
    if os.path.exists(wg):
        # only the plain operating-point rows; the cap and partition controls
        # carry a comma in their label and belong to the table, not the curve
        rows = [r for r in json.load(open(wg))
                if r["label"].startswith("eta=") and "," not in r["label"]]
        xs = np.array([float(r["label"].split("=")[1]) for r in rows])
        o = np.argsort(xs)
        xs = xs[o]
        series = [("ess_within", "#0a9396", "d", "-", "Within-class ESS"),
                  ("rel_tilt", "#7b52ab", "v", "--", "Relative tilt"),
                  ("clip_frac", "#c02a2a", "^", "-.", "Clipped fraction"),
                  ("between_share", "#b06f00", "s", ":",
                   "Between-class share")]
        for fname, cl, mk, ls, lab in series:
            ys = np.array([r[fname]["mean"] for r in rows])[o]
            ax[3].plot(xs, ys, ls, color=cl, marker=mk, ms=3.4, lw=1.2,
                       label=lab)
        ax[3].set_xscale("log")
        ax[3].set_xlim(xs.min(), xs.max())
        ax[3].set_xticks(xs)
        ax[3].set_xticklabels(["1/3" if abs(v - 1 / 3) < 1e-9 else
                               "1" if v == 1.0 else "3" if v == 3.0 else ""
                               for v in xs])
        ax[3].minorticks_off()
        # every curve sits below 0.8, so the axis is extended and the legend
        # takes the empty band above the data instead of covering it. One
        # column keeps the legend box inside the panel, which two columns of
        # these labels are too wide for.
        ax[3].set_ylim(0.0, 1.95)
        ax[3].set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax[3].set_xlabel("Operating factor $\\eta$")
        ax[3].set_ylabel("Fraction", labelpad=1.5)
        ax[3].grid(alpha=0.3)
        leg3 = ax[3].legend(loc="upper center", ncol=1, fontsize=6.0,
                            frameon=True, framealpha=0.95,
                            columnspacing=0.8, handletextpad=0.35,
                            handlelength=1.6, borderaxespad=0.3,
                            borderpad=0.3, labelspacing=0.22)
        leg3.get_frame().set_linewidth(0.5)
        leg3.get_frame().set_edgecolor("#999999")
        leg3.set_zorder(5)
        panel_letter(ax[3], "(d)")
    savefig(fig, out, "V1_mechanism.pdf")


def baseline_figure(out):
    """Per-class recall at the selective condition. One panel carries both
    claims the comparison rests on: gating costs the least-admitted class
    against the ungated reference, and the published threshold correction
    recovers a large part of that loss where reweighting does not."""
    order = [("fed_full", "#1a7a3a"), ("fed_detected", "#c02a2a"),
             ("fed_classbal", "#b06f00"), ("dcfed", "#0b5bd3"),
             ("fed_la", "#7b52ab")]
    labels = ["Pedestrian", "Cyclist", "Car"]
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    wdt = 0.165
    xs = np.arange(3)
    for j, (m, cl) in enumerate(order):
        # Fed-Full is the ungated reference and is only run at eta = 1
        got = [r for r in runs(m, e=1.0 if m == "fed_full" else 1 / 3) if r]
        if not got:
            continue
        vals = [mci([r["final"]["recall"][c] * 100 for r in got])[0]
                for c in range(3)]
        ax.bar(xs + (j - 2) * wdt, vals, wdt * 0.92, color=cl,
               label=DISPLAY[m].split("~")[0])
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Recall (%)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              frameon=False)
    fig.tight_layout(pad=0.4)
    savefig(fig, out, "V2_baselines.pdf")


# --------------------------------------------------------------------------
def baseline_table(macros):
    INT = ["fed_detected", "fed_classbal", "ipw_latent", "dcfed",
           "oracle_ipw", "ipw_unclipped"]
    EXT_C = ["fed_cb", "fed_ldam", "fed_la", "fed_focal", "fed_gdro"]
    EXT_S = ["fed_overlap", "ipw_trimmed"]
    L = ["\\begin{table}[t]", "\\centering",
         "\\caption{Final performance of the compared corrections on the main split "
         "(\\%, mean of twenty paired seeds).}",
         "\\label{tab:baselines}",
         "\\renewcommand{\\arraystretch}{1.08}", "\\footnotesize",
         "\\setlength{\\tabcolsep}{3.1pt}",
         "\\begin{tabular}{@{}l c c c c c c@{}}", "\\toprule",
         "& \\multicolumn{3}{c}{\\textbf{Macro-F1 at} $\\bm{\\eta}$} & "
         "\\multicolumn{3}{c}{\\textbf{Primaries at} $\\bm{\\eta{=}1/3}$} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
         "\\textbf{Method} & $1/3$ & $1$ & $3$ & Cyc. & Min. & Bal. \\\\",
         "\\midrule"]
    grp = "\\multicolumn{7}{@{}l}{\\textit{%s}} \\\\"

    def block(title, methods):
        out = [grp % title]
        for m in methods:
            f1 = [agg(m, "f1", e=e)[0] for e in ETA_MAIN]
            if all(x != x for x in f1):
                continue
            # the three pre-specified primaries, all at the selective
            # condition as METHOD_EVIDENCE_GATE.md fixed them: cyclist recall,
            # worst-class recall and balanced accuracy
            prim = [agg(m, "cyc", e=1 / 3)[0], agg(m, "min_recall", e=1 / 3)[0],
                    agg(m, "balacc", e=1 / 3)[0]]
            out.append(f"{DISPLAY[m]} & "
                       + " & ".join(f"{x:.1f}" if x == x else "--" for x in f1)
                       + " & "
                       + " & ".join(f"{x:.1f}" if x == x else "--"
                                    for x in prim)
                       + " " + chr(92) * 2)
        return out

    L += block("Internal decomposition and references", INT)
    L += ["\\midrule"] + block("External, class-imbalance corrections", EXT_C)
    L += ["\\midrule"] + block("External, selection-bias corrections", EXT_S)
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    # headline macros
    for e, tag in ((1 / 3, "Sel"), (1.0, "Ref"), (3.0, "Mild")):
        dm, dh, _ = paired("fed_la", "fed_classbal", "f1",
                           kwa=dict(e=e), kwb=dict(e=e))
        macros[f"SnsDLaCaFone{tag}CI"] = ci(dm, dh)
        dm, dh, _ = paired("fed_la", "dcfed", "f1",
                           kwa=dict(e=e), kwb=dict(e=e))
        macros[f"SnsDLaDcFone{tag}CI"] = ci(dm, dh)
        dm, dh, _ = paired("fed_la", "fed_classbal", "ped",
                           kwa=dict(e=e), kwb=dict(e=e))
        macros[f"SnsDLaCaPed{tag}CI"] = ci(dm, dh)
        dm, dh, _ = paired("fed_la", "fed_classbal", "min_recall",
                           kwa=dict(e=e), kwb=dict(e=e))
        macros[f"SnsDLaCaMin{tag}CI"] = ci(dm, dh)
        dm, dh, _ = paired("fed_cb", "fed_classbal", "f1",
                           kwa=dict(e=e), kwb=dict(e=e))
        macros[f"SnsDCbCaFone{tag}CI"] = ci(dm, dh)
        dm, dh, _ = paired("fed_overlap", "ipw_latent", "f1",
                           kwa=dict(e=e), kwb=dict(e=e))
        macros[f"SnsDOvIpwFone{tag}CI"] = ci(dm, dh)
        # quantile trimming against untrimmed IPW; the overlap contrast above
        # is a different comparison and must not be quoted for trimming
        dm, dh, _ = paired("ipw_trimmed", "ipw_latent", "f1",
                           kwa=dict(e=e), kwb=dict(e=e))
        macros[f"SnsDTrIpwFone{tag}CI"] = ci(dm, dh)
    for m, tag in (("fed_la", "La"), ("fed_classbal", "Ca"), ("dcfed", "Dc"),
                   ("fed_cb", "Cb"), ("fed_ldam", "Ld"), ("fed_gdro", "Gd"),
                   ("fed_focal", "Fo"), ("fed_overlap", "Ov"),
                   ("ipw_trimmed", "Tr")):
        for e, et in ((1 / 3, "Sel"), (1.0, "Ref"), (3.0, "Mild")):
            v = agg(m, "f1", e=e)[0]
            if v == v:
                macros[f"SnsFone{tag}{et}"] = f"{v:.1f}"
        v = agg(m, "ped", e=1.0)[0]
        if v == v:
            macros[f"SnsPed{tag}Ref"] = f"{v:.1f}"
    if SEL:
        macros["SnsLaTau"] = f"{SEL.get('fed_la', 1.0):g}"
        macros["SnsCbBeta"] = f"{SEL.get('fed_cb', 0.999):g}"
        macros["SnsLdamMargin"] = f"{SEL.get('fed_ldam', 0.5):g}"
        macros["SnsGdroLr"] = f"{SEL.get('fed_gdro', 0.01):g}"
        macros["SnsFocalGamma"] = f"{SEL.get('fed_focal', 2.0):g}"
        macros["SnsTrimQ"] = f"{SEL.get('ipw_trimmed', 0.95):g}"
    return "\n".join(L)


def mechanism_table(macros):
    """Why the weighting correction cannot pay: the dose response with the
    effective sample size it leaves behind, at both operating points."""
    L = ["\\begin{table}[t]", "\\centering",
         "\\caption{Clipping dose response: how much of the "
         "inverse-probability tilt reaches the loss, the effective sample "
         "size it leaves, and the paired macro-F1 difference from "
         "Fed-ClassAvg (twenty paired seeds).}",
         "\\label{tab:dose}",
         "\\renewcommand{\\arraystretch}{1.12}", "\\footnotesize",
         "\\begin{tabular}{@{}l c c c c@{}}", "\\toprule",
         "& \\multicolumn{2}{c}{\\textbf{$\\eta=1/3$}} & "
         "\\multicolumn{2}{c}{\\textbf{$\\eta=1$}} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
         "\\textbf{Variant} & ESS & $-$ ClassAvg & ESS & $-$ ClassAvg \\\\",
         "\\midrule"]
    rows = [("Fed-ClassAvg (no tilt)", "fed_classbal", dict()),
            ("DC-Fed, $\\omega_{\\max}=2$", "dcfed", dict(w=2.0)),
            ("DC-Fed, $\\omega_{\\max}=5$", "dcfed", dict(w=5.0)),
            ("DC-Fed, $\\omega_{\\max}=10$", "dcfed", dict(w=10.0)),
            ("DC-Fed, $\\omega_{\\max}=20$", "dcfed", dict(w=20.0)),
            ("IPW-Unclipped", "ipw_unclipped", dict())]
    for lab, m, kw in rows:
        cells = []
        for e in (1 / 3, 1.0):
            got = [r for r in runs(m, e=e, **kw) if r]
            if not got:
                cells += ["--", "--"]
                continue
            ess = mci([r["final"]["ess_ratio"] for r in got])[0]
            if m == "fed_classbal":
                cells += ["1.000", "ref."]
                continue
            dm, dh, _ = paired(m, "fed_classbal", "f1",
                               kwa=dict(e=e, **kw), kwb=dict(e=e))
            cells += [f"{ess:.3f}",
                      f"$\\bm{{{ci(dm, dh)}}}$" if conc(dm, dh)
                      else f"${ci(dm, dh)}$"]
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    # Effective sample size of the LOCAL WEIGHT VECTOR that the objective
    # actually uses. This is the quantity in the dose-response table and in
    # Fig. 4(a,b); it is not the same as the residual effective sample size of
    # the weight-geometry panel, which measures only the part of the weight
    # that class averaging does not absorb, so the two carry distinct names.
    for lab, m, kw in (("CapTwo", "dcfed", dict(w=2.0)),
                       ("Default", "dcfed", dict(w=10.0)),
                       ("CapTwenty", "dcfed", dict(w=20.0)),
                       ("Un", "ipw_unclipped", dict())):
        for e, et in ((1 / 3, "Sel"), (1.0, "Ref"), (3.0, "Mild")):
            got = [r for r in runs(m, e=e, **kw) if r]
            if got:
                v = mci([r["final"]["ess_ratio"] for r in got])[0]
                macros[f"SnsEssLocal{lab}{et}"] = f"{v:.3f}"

    # weight-geometry and headroom macros
    wg = os.path.join(REV, "weight_geometry.json")
    if os.path.exists(wg):
        rows = {r["label"]: r for r in json.load(open(wg))}
        for lab, tag in (("eta=0.3333", "Sel"), ("eta=1", "Ref"),
                         ("eta=3", "Mild")):
            if lab in rows:
                r = rows[lab]
                macros[f"SnsBetweenShare{tag}"] = \
                    f"{r['between_share']['mean']:.3f}\\pm" \
                    f"{r['between_share']['ci95']:.3f}"
                macros[f"SnsRelTilt{tag}"] = f"{r['rel_tilt']['mean']:.2f}"
                macros[f"SnsEssWithin{tag}"] = \
                    f"{r['ess_within']['mean']:.2f}"
                macros[f"SnsCosDcCa{tag}"] = f"{r['cos_dc_ca']['mean']:.2f}"
        if "eta=1/3, unclipped" in rows:
            macros["SnsEssWithinUn"] = \
                f"{rows['eta=1/3, unclipped']['ess_within']['mean']:.2f}"
            macros["SnsRelTiltUn"] = \
                f"{rows['eta=1/3, unclipped']['rel_tilt']['mean']:.2f}"
        if "eta=1/3, w_max=2" in rows:
            macros["SnsEssWithinCapTwo"] = \
                f"{rows['eta=1/3, w_max=2']['ess_within']['mean']:.2f}"
            macros["SnsRelTiltCapTwo"] = \
                f"{rows['eta=1/3, w_max=2']['rel_tilt']['mean']:.2f}"

    ps = os.path.join(REV, "posterior_stability.json")
    if os.path.exists(ps):
        d = json.load(open(ps))
        t = d.get("T2_transfer")
        if t:
            m, h, n = mci([r["delta_macro_f1"] for r in t])
            macros["SnsHeadroomCI"] = ci(m, h)
            macros["SnsHeadroomSeeds"] = str(n)
            # same seeds with 2 instead of 8 threads (other floating-point order)
            rep = json.load(open(ps.replace(".json", "_threads2.json")))
            m, h, _ = mci([r["delta_macro_f1"] for r in rep["T2_transfer"]])
            macros["SnsHeadroomRepeatCI"] = ci(m, h)
            fr, fh, _ = mci([r["frac_argmax_changed"] * 100 for r in t])
            macros["SnsHeadroomArgmax"] = f"{fr:.1f}\\pm{fh:.1f}"
        # the stored ci95 fields use 1.96; every interval in the paper is a
        # Student-t interval, so recompute them from sd and n
        def tci(block):
            n = int(block["n"])
            return float(stats.t.ppf(0.975, n - 1) * block["sd"]
                         / math.sqrt(n))
        su = d.get("T3_summary", {})
        if "cross" in su and "random_split" in su:
            macros["SnsTvdCross"] = \
                f"{su['cross']['tvd']['mean']:.3f}\\pm" \
                f"{tci(su['cross']['tvd']):.3f}"
            macros["SnsTvdRandom"] = \
                f"{su['random_split']['tvd']['mean']:.3f}\\pm" \
                f"{tci(su['random_split']['tvd']):.3f}"
        cm = d.get("T3_cross_minus_random_tvd")
        if cm:
            macros["SnsTvdDiffCI"] = f"{cm['mean']:+.3f}\\pm{tci(cm):.3f}"
        # likelihood-ratio test of residual label information along the
        # return statistic, reported alongside the out-of-sample headroom
        lr = d.get("T2_lr")
        if lr:
            te = [r for r in lr if r["split"] == "test"]
            va = [r for r in lr if r["split"] == "val"]
            macros["SnsLrTestSig"] = str(sum(r["p"] < 1e-4 for r in te))
            macros["SnsLrValSig"] = str(sum(r["p"] < 0.05 for r in va))
            macros["SnsLrSeeds"] = str(len(te))
            dm, dh, _ = mci([100 * r["delta_macro_f1"] for r in te])
            macros["SnsLrInSampleCI"] = ci(dm, dh)
        st = d.get("T3_setup", {})
        if st:
            macros["SnsStratumHi"] = f"{st['admit_prob_high']:.2f}"
            macros["SnsStratumLo"] = f"{st['admit_prob_low']:.2f}"
            macros["SnsStratumPerClass"] = str(st["per_class"])
    return "\n".join(L)


def capacity_macros(macros):
    # LaTeX command names may contain letters only, so every width is spelled
    # out rather than written as a digit.
    WTAG = {0.5: "Whalf", 1.0: "Wone", 2.0: "Wtwo", 4.0: "Wfour"}
    sds = cap_seeds()
    for e, et in ((1 / 3, "Sel"), (1.0, "Ref")):
        for wd in WIDTHS:
            dm, dh, n = paired("dcfed", "fed_classbal", "f1",
                               kwa=dict(e=e, width=wd),
                               kwb=dict(e=e, width=wd), seeds=sds)
            if n:
                macros[f"SnsDDcCaFone{WTAG[wd]}{et}CI"] = ci(dm, dh)
    for wd in (0.5, 4.0):
        got = [r for r in runs("dcfed", e=1 / 3, width=wd) if r]
        if got:
            macros[f"SnsParams{WTAG[wd]}"] = \
                f"{int(got[0].get('n_params', 0)):,}"
    # the fitted-fraction range is quoted for the runs Fig. 4(c) draws, so it
    # reads the same seed set as the capacity curve
    fits = []
    for e in (1 / 3, 1.0):
        for wd in WIDTHS:
            for r in runs("dcfed", e=e, width=wd, seeds=sds):
                if r and r.get("local_fit"):
                    v = [x for x in r["local_fit"][-5:] if x == x]
                    if v:
                        fits.append(float(np.mean(v)))
    if fits:
        macros["SnsLocalFitLo"] = f"{min(fits):.2f}"
        macros["SnsLocalFitHi"] = f"{max(fits):.2f}"
    for l2, tag in ((1e-3, "Ltwo"), (1e-2, "Lthree")):
        dm, dh, n = paired("dcfed", "fed_classbal", "f1",
                           kwa=dict(e=1 / 3, weight_decay=l2),
                           kwb=dict(e=1 / 3, weight_decay=l2))
        if n:
            macros[f"SnsDDcCaFone{tag}CI"] = ci(dm, dh)
    dm, dh, n = paired("dcfed", "fed_classbal", "f1",
                       kwa=dict(e=1 / 3, dropout=0.5),
                       kwb=dict(e=1 / 3, dropout=0.5))
    if n:
        macros["SnsDDcCaFoneDropCI"] = ci(dm, dh)


MCAR_RATE = {1 / 3: 0.1532, 1.0: 0.4900, 3.0: 0.8606}
ETA_TAG = {1 / 3: "Sel", 1.0: "Ref", 3.0: "Mild"}


def attribution_macros(macros):
    """The two controls that decide what the measured gains are gains against.

    The rate-matched control admits at the mean rate of each operating point
    but independently of class and of measured return, so the difference from
    informative gating is the part of the damage that selection causes rather
    than the plain loss of training data. The ungated control applies the same
    local objectives to the full candidate stream, so a gain that survives it
    was never a correction for gating.
    """
    for e, et in ETA_TAG.items():
        p = MCAR_RATE[e]
        # damage attributable to informativeness at matched admission rate
        dm, dh, n = paired("fed_detected", "fed_detected", "f1",
                           kwa=dict(e=e), kwb=dict(e=e, mcar_p=p))
        if n:
            macros[f"SnsDInfoMcar{et}CI"] = ci(dm, dh)
        # total damage against the ungated reference, for comparison
        dm, dh, n = paired("fed_detected", "fed_full", "f1",
                           kwa=dict(e=e), kwb=dict(e=1.0))
        if n:
            macros[f"SnsDCeFfTotal{et}CI"] = ci(dm, dh)
        # the other half of the decomposition: what the rate-matched gate
        # itself loses against the ungated stream, i.e. the cost of having
        # fewer samples; the two parts add up to the total paired deficit
        dm, dh, n = paired("fed_detected", "fed_full", "f1",
                           kwa=dict(e=e, mcar_p=p), kwb=dict(e=1.0))
        if n:
            macros[f"SnsDMcarFf{et}CI"] = ci(dm, dh)
        for m, tag in (("fed_classbal", "Ca"), ("fed_la", "La"),
                       ("dcfed", "Dc")):
            base = "fed_detected" if m == "fed_classbal" else "fed_classbal"
            dm, dh, n = paired(m, base, "f1",
                               kwa=dict(e=e, mcar_p=p),
                               kwb=dict(e=e, mcar_p=p))
            if n:
                macros[f"SnsD{tag}Mcar{et}CI"] = ci(dm, dh)
        for m, tag in (("fed_detected", "Ce"), ("fed_classbal", "Ca"),
                       ("fed_la", "La")):
            v = agg(m, "f1", e=e, mcar_p=p)[0]
            if v == v:
                macros[f"SnsFone{tag}Mcar{et}"] = f"{v:.1f}"
        macros[f"SnsMcarRate{et}"] = f"{p:.3f}"

    # the ungated control, at the reference condition
    for lab, ma, mb in (("CaCeUng", "fed_full_ca", "fed_full"),
                        ("LaCaUng", "fed_full_la", "fed_full_ca"),
                        ("LaCeUng", "fed_full_la", "fed_full")):
        dm, dh, n = paired(ma, mb, "f1", kwa=dict(e=1.0), kwb=dict(e=1.0))
        if n:
            macros[f"SnsD{lab}FoneCI"] = ci(dm, dh)
        dm, dh, n = paired(ma, mb, "ped", kwa=dict(e=1.0), kwb=dict(e=1.0))
        if n:
            macros[f"SnsD{lab}PedCI"] = ci(dm, dh)
    for m, tag in (("fed_full", "Ff"), ("fed_full_ca", "FfCa"),
                   ("fed_full_la", "FfLa")):
        v = agg(m, "f1", e=1.0)[0]
        if v == v:
            macros[f"SnsFone{tag}"] = f"{v:.1f}"

    # how much of each gated gain is already present with no gate at all
    for tag, gated, ung in (("Ca", "SnsDCaCeFoneRefCI", "SnsDCaCeUngFoneCI"),
                            ("La", "SnsDLaCaFoneRefCI", "SnsDLaCaUngFoneCI")):
        if gated in macros and ung in macros:
            a = float(macros[gated].split("\\pm")[0])
            b = float(macros[ung].split("\\pm")[0])
            if a != 0:
                macros[f"SnsShare{tag}Ung"] = f"{100.0 * b / a:.0f}"


def buffer_macros(macros):
    """What the FIFO buffer leaves of the per-observation selection."""
    p = os.path.join(REV, "buffer_selection.json")
    if not os.path.exists(p):
        return
    rows = {r["label"]: r for r in json.load(open(p))}
    for lab, tag in (("eta=0.3333", "Sel"), ("eta=1", "Ref"),
                     ("eta=3", "Mild")):
        if lab not in rows:
            continue
        r = rows[lab]
        macros[f"SnsBufOcc{tag}"] = f"{r['occupancy']['mean']:.0f}"
        macros[f"SnsBufCov{tag}"] = f"{r['coverage']['mean']:.2f}"
        macros[f"SnsBufTvDec{tag}"] = f"{r['tv_decile']['mean']:.3f}"
        macros[f"SnsBufTvCls{tag}"] = f"{r['tv_class']['mean']:.3f}"
        macros[f"SnsBufLoRatio{tag}"] = f"{r['buf_admit_lo']['mean']:.3f}"
        macros[f"SnsBufEver{tag}"] = f"{r['ever_admitted']['mean']:.2f}"
    if "eta=0.3333" in rows:
        macros["SnsBufPart"] = f"{rows['eta=0.3333']['part_size']['mean']:.0f}"


def attribution_figure(out):
    """Where each correction's gain comes from. The same paired contrast is
    measured under informative gating, under a rate-matched gate that is blind
    to class and to measured return, and with no gate at all. A gain that is
    the same height in all three bars was never a correction for gating."""
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    groups = [("Fed-ClassAvg\n$-$ Fed-CE", "fed_classbal", "fed_detected"),
              ("Fed-LA\n$-$ Fed-ClassAvg", "fed_la", "fed_classbal")]
    regimes = [("Informative", dict(), "#c02a2a"),
               ("Rate-matched", dict(mcar_p=MCAR_RATE[1.0]), "#b06f00"),
               ("No gate", None, "#0b5bd3")]
    UNG = {("fed_classbal", "fed_detected"): ("fed_full_ca", "fed_full"),
           ("fed_la", "fed_classbal"): ("fed_full_la", "fed_full_ca")}
    wdt = 0.24
    xs = np.arange(len(groups))
    for j, (rlab, kw, cl) in enumerate(regimes):
        vals, err = [], []
        for _, ma, mb in groups:
            if kw is None:
                ua, ub = UNG[(ma, mb)]
                dm, dh, n = paired(ua, ub, "f1", kwa=dict(e=1.0),
                                  kwb=dict(e=1.0))
            else:
                dm, dh, n = paired(ma, mb, "f1",
                                  kwa=dict(e=1.0, **kw), kwb=dict(e=1.0, **kw))
            vals.append(dm if n else np.nan)
            err.append(dh if n else np.nan)
        ax.bar(xs + (j - 1) * wdt, vals, wdt * 0.9, color=cl, label=rlab, yerr=err,
               error_kw=dict(elinewidth=0.8, capsize=2.2, ecolor="0.15"))
    ax.set_xticks(xs)
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.4)
    ax.set_ylabel("Paired macro-F1 gain (pts)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              frameon=False, columnspacing=0.9, handletextpad=0.4)
    fig.tight_layout(pad=0.4)
    savefig(fig, out, "V3_attribution.pdf")


PHYS = [("Con", dict(stat="contrast", swerling=0)),
        ("Cfar", dict(stat="cfar", swerling=0)),
        ("Swone", dict(stat="contrast", swerling=1)),
        ("Both", dict(stat="cfar", swerling=1))]
PFA_TAG = {1e-6: "Lo", 1e-4: "Mid", 1e-2: "Hi"}
FA_CELLS = 144


def lvl(m, h, dec=1):
    """A level, which unlike a paired difference carries no sign."""
    if m != m:
        return "--"
    return f"{m:.{dec}f}"


def cistar(m, h, dec=1):
    """Table cell: paired difference in math mode, starred when conclusive."""
    if m != m:
        return "--"
    s = "^{\\ast}" if (h == h and abs(m) > h) else ""
    return f"${m:+.{dec}f}\\pm{h:.{dec}f}{s}$"


PHYS_RAW = {}


def physics_macros(macros):
    """The detector-model sensitivity study. Two idealizations of the first
    detector model are repaired, separately and together: the return statistic
    now averages reference cells in linear power behind a guard band, and the
    target fluctuates (Swerling 1). A third run family raises the false-alarm
    probability, which admits more candidates and buys clutter the teacher
    cannot label."""
    for tag, kw in PHYS:
        for e, et in ((1 / 3, "Sel"), (1.0, "Ref"), (3.0, "Mild")):
            macros[f"SnsPhFoneCe{tag}{et}"] = lvl(
                *agg("fed_detected", "f1", e=e, **kw)[:2])
            r = paired("fed_classbal", "fed_detected", "f1",
                       kwa=dict(e=e, **kw), kwb=dict(e=e, **kw))
            PHYS_RAW[("DCaCe", tag, et)] = r[:2]
            macros[f"SnsPhDCaCe{tag}{et}"] = ci(*r[:2])
            r = paired("dcfed", "fed_classbal", "f1",
                       kwa=dict(e=e, **kw), kwb=dict(e=e, **kw))
            PHYS_RAW[("DDcCa", tag, et)] = r[:2]
            macros[f"SnsPhDDcCa{tag}{et}"] = ci(*r[:2])
            r = paired("oracle_ipw", "fed_classbal", "f1",
                       kwa=dict(e=e, **kw), kwb=dict(e=e, **kw))
            PHYS_RAW[("DOvCa", tag, et)] = r[:2]
            macros[f"SnsPhDOvCa{tag}{et}"] = ci(*r[:2])
            r = paired("fed_la", "fed_classbal", "f1",
                       kwa=dict(e=e, **kw), kwb=dict(e=e, **kw))
            PHYS_RAW[("DLaCa", tag, et)] = r[:2]
            macros[f"SnsPhDLaCa{tag}{et}"] = ci(*r[:2])
            r = paired("fed_detected", "fed_full", "f1",
                       kwa=dict(e=e, **kw), kwb=dict(**kw))
            PHYS_RAW[("DCeFf", tag, et)] = r[:2]
            macros[f"SnsPhDCeFf{tag}{et}"] = ci(*r[:2])
            # what the repair itself does to the gated learner
            if tag != "Con":
                macros[f"SnsPhDCe{tag}{et}"] = ci(
                    *paired("fed_detected", "fed_detected", "f1",
                            kwa=dict(e=e, **kw),
                            kwb=dict(e=e, stat="contrast", swerling=0))[:2])
    # P_FA sweep, corrected statistic and fluctuation model, reference eta
    for pf, tag in PFA_TAG.items():
        kw = dict(stat="cfar", swerling=1, p_fa=pf, fa_cells=FA_CELLS)
        macros[f"SnsFaWin{tag}"] = f"{1.0 - (1.0 - pf) ** FA_CELLS:.4f}"
        for m, mt in (("fed_detected", "Ce"), ("fed_classbal", "Ca"),
                      ("fed_la", "La")):
            macros[f"SnsFaFone{mt}{tag}"] = lvl(*agg(m, "f1", e=1.0, **kw)[:2])
            if pf != 1e-4:
                macros[f"SnsFaD{mt}{tag}"] = ci(
                    *paired(m, m, "f1", kwa=dict(e=1.0, **kw),
                            kwb=dict(e=1.0, stat="cfar", swerling=1,
                                     p_fa=1e-4, fa_cells=FA_CELLS))[:2])
    # lowering the threshold instead of correcting the class prior
    macros["SnsFaDCeHiCaMid"] = ci(*paired(
        "fed_detected", "fed_classbal", "f1",
        kwa=dict(e=1.0, stat="cfar", swerling=1, p_fa=1e-2,
                 fa_cells=FA_CELLS),
        kwb=dict(e=1.0, stat="cfar", swerling=1, p_fa=1e-4,
                 fa_cells=FA_CELLS))[:2])
    # the false-alarm branch at the nominal threshold costs nothing on its own
    macros["SnsFaDBranchCe"] = ci(*paired(
        "fed_detected", "fed_detected", "f1",
        kwa=dict(e=1.0, stat="cfar", swerling=1, p_fa=1e-4,
                 fa_cells=FA_CELLS),
        kwb=dict(e=1.0, stat="cfar", swerling=1))[:2])
    macros["SnsFaCells"] = str(FA_CELLS)

    # Range-cell geometry, read off the annotated ranges rather than quoted
    # from the sensor specification, so the window is stated in meters.
    npz = crops()
    if os.path.exists(npz):
        r = np.sort(np.unique(np.load(npz, allow_pickle=True)["range_m"]
                              .astype(np.float64)))
        d = np.diff(r)
        bin_m = float(np.median(d[d > 1e-9]))
        macros["SnsRangeBin"] = f"{bin_m:.4f}"
        macros["SnsWinRangeSpan"] = f"{32 * bin_m:.2f}"
        macros["SnsCtrRangeSpan"] = f"{12 * bin_m:.2f}"

    # detector geometry and the statistic's own distribution
    p = os.path.join(REV, "detector_physics.json")
    if os.path.exists(p):
        d = json.load(open(p))
        for st, tag in (("contrast", "Con"), ("cfar", "Cfar")):
            if st not in d:
                continue
            macros[f"SnsStatSpan{tag}"] = f"{d[st]['interdecile_db']:.1f}"
            macros[f"SnsStatRangeCorr{tag}"] = f"{d[st]['corr_range']:+.2f}"
            for sw, swt in (("swerling0", "SwZero"), ("swerling1", "SwOne")):
                e = d[st][sw]
                macros[f"SnsAdmitDecLo{tag}{swt}"] = \
                    f"{100.0 * e['decile_lo']:.1f}"
                macros[f"SnsAdmitDecHi{tag}{swt}"] = \
                    f"{100.0 * e['decile_hi']:.1f}"
                macros[f"SnsAdmitRatio{tag}{swt}"] = \
                    f"{e['decile_hi'] / max(e['decile_lo'], 1e-12):.0f}"
                for cond in ("sel", "ref", "mild"):
                    macros[f"SnsAdmitMean{tag}{swt}{cond.capitalize()}"] = \
                        f"{100.0 * e[cond]['mean']:.1f}"

    # what the buffer holds under each detector setting
    p = os.path.join(REV, "buffer_selection_phys.json")
    if os.path.exists(p):
        rows = {r["label"]: r for r in json.load(open(p))}
        LAB = {("Con", "Sel"): "eta=0.3333", ("Cfar", "Sel"):
               "eta=0.3333, cfar", ("Swone", "Sel"): "eta=0.3333, swerling 1",
               ("Both", "Sel"): "eta=0.3333, cfar + swerling 1",
               ("Con", "Ref"): "eta=1", ("Cfar", "Ref"): "eta=1, cfar",
               ("Swone", "Ref"): "eta=1, swerling 1",
               ("Both", "Ref"): "eta=1, cfar + swerling 1",
               ("Mcar", "Sel"): "eta=0.3333, rate-matched",
               ("Mcar", "Ref"): "eta=1, rate-matched",
               ("Mcar", "Mild"): "eta=3, rate-matched",
               ("Fa", "Lo"): "eta=1, cfar + swerling 1, P_FA=1e-06",
               ("Fa", "Mid"): "eta=1, cfar + swerling 1, P_FA=0.0001",
               ("Fa", "Hi"): "eta=1, cfar + swerling 1, P_FA=0.01"}
        for (tag, et), lab in LAB.items():
            if lab not in rows:
                continue
            r = rows[lab]
            macros[f"SnsPhBufCov{tag}{et}"] = f"{r['coverage']['mean']:.2f}"
            macros[f"SnsPhBufEver{tag}{et}"] = \
                f"{r['ever_admitted']['mean']:.2f}"
            macros[f"SnsPhBufTvDec{tag}{et}"] = \
                f"{r['tv_decile']['mean']:.3f}"
            macros[f"SnsPhBufTvCls{tag}{et}"] = f"{r['tv_class']['mean']:.3f}"
            macros[f"SnsPhBufLoRatio{tag}{et}"] = \
                f"{r['buf_admit_lo']['mean']:.3f}"
            macros[f"SnsPhBufFaShare{tag}{et}"] = \
                f"{100.0 * r['fa_share']['mean']:.0f}"
            macros[f"SnsPhBufLabErr{tag}{et}"] = \
                f"{100.0 * r['label_err']['mean']:.0f}"


def audit_macros(macros):
    """Additional contrasts reported in the paper.

    - the pre-specified primaries at the selective condition for logit
      adjustment, including the cyclist recall it loses;
    - the balanced accuracy the detector weights change under the physically
      faithful detector at the selective condition, with the per-class recall
      that produces it;
    - the runs that were made but not reported: logit adjustment under the
      sequence-as-client partition, and the widest network with the strongest
      weight decay;
    - the sequence-partition contrasts over all twenty seeds on disk.
    """
    sel = dict(e=1 / 3)
    for f, tag in (("cyc", "Cyc"), ("min_recall", "Min"), ("balacc", "Bal"),
                   ("ped", "Ped"), ("car", "Car")):
        r = paired("fed_la", "fed_classbal", f, kwa=sel, kwb=sel)
        macros[f"SnsDLaCa{tag}SelCI"] = ci(*r[:2])
    phys = dict(e=1 / 3, stat="cfar", swerling=1)
    for m, mt in (("dcfed", "Dc"), ("oracle_ipw", "Ov")):
        for f, tag in (("balacc", "Bal"), ("car", "Car"), ("cyc", "Cyc"),
                       ("min_recall", "Min"), ("f1", "Fone")):
            r = paired(m, "fed_classbal", f, kwa=phys, kwb=phys)
            macros[f"SnsPhD{mt}Ca{tag}BothSel"] = ci(*r[:2])
    seq = dict(e=1.0, part="seq")
    for ma, mb, tag in (("fed_la", "fed_classbal", "LaCa"),
                        ("fed_classbal", "fed_detected", "CaCe"),
                        ("dcfed", "fed_detected", "DcCe"),
                        ("dcfed", "fed_classbal", "DcCa")):
        r = paired(ma, mb, "f1", kwa=seq, kwb=seq)
        macros[f"SnsD{tag}SeqAllCI"] = ci(*r[:2])
        macros[f"SnsSeqSeeds"] = str(r[2])
    wide = dict(e=1 / 3, width=4.0, weight_decay=1e-2)
    r = paired("dcfed", "fed_classbal", "f1", kwa=wide, kwb=wide)
    macros["SnsDDcCaWideRegCI"] = ci(*r[:2])
    # the realised admission rate of the informative gate, for comparison
    # with the rate-matched control's constant
    macros["SnsWidthCellsNeg"] = str(sum(
        1 for e in ETA_MAIN for wd in WSWEEP
        if paired("dcfed", "fed_classbal", "f1", kwa=dict(e=e, width=wd),
                  kwb=dict(e=e, width=wd), seeds=cap_seeds())[0] < 0))
    macros["SnsWidthCells"] = str(len(ETA_MAIN) * len(WSWEEP))


def volume_macros(macros):
    """Selection at matched volume (G22). Blind gates calibrated to the
    informative buffer's occupancy and coverage at the selective condition,
    read from scripts/analyze_volume_gate.py."""
    p = os.path.join(REV, "volume_gate_results.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    TAG = {"rate-matched": "Mcar", "coverage-matched": "Cov",
           "occupancy-matched": "Occ"}
    FT = {"f1": "", "ped": "Ped", "cyc": "Cyc", "car": "Car",
          "balacc": "Bal", "min_recall": "Min"}
    for lab, tag in TAG.items():
        if lab not in d:
            continue
        r = d[lab]
        macros[f"Sns{tag}BlindP"] = f"{r['p']:.4g}"
        for f, ft in FT.items():
            k = f"CEinf_minus_CEblind_{f}"
            if k in r:
                macros[f"SnsDInfo{tag}{ft}CI"] = ci(r[k][0], r[k][1])
        macros[f"SnsD{tag}FfCI"] = ci(*r["CEblind_minus_Full_f1"][:2])
        macros[f"SnsDCaCe{tag}BlindCI"] = ci(*r["CA_minus_CE_blind_f1"][:2])
        macros[f"SnsDLaCa{tag}BlindCI"] = ci(*r["LA_minus_CA_blind_f1"][:2])
    # buffer volume of each gate at the selective condition
    bs = os.path.join(REV, "buffer_selection_phys.json")
    rows = {r["label"]: r for r in json.load(open(bs))} if os.path.exists(bs) \
        else {}
    if "eta=0.3333, rate-matched" in rows:
        macros["SnsOccMcarSel"] = \
            f"{rows['eta=0.3333, rate-matched']['occupancy']['mean']:.0f}"
    cal = os.path.join(REV, "volume_gate_calibration.json")
    if os.path.exists(cal):
        c = json.load(open(cal))
        macros["SnsOccCovSel"] = f"{c['volume_matched']['occupancy']:.0f}"
        macros["SnsCovCovSel"] = f"{c['volume_matched']['coverage']:.2f}"


def physics_table(macros):
    """Table: the headline contrasts under the first detector model and under
    the physically corrected one, at all three operating conditions.

    Two decimals, because several contrasts clear zero by less than the last
    digit of a one-decimal rendering, and a cell printed as -0.6 +/- 0.6 next
    to a conclusive mark would contradict itself."""
    def cell(m, h):
        if m != m:
            return "--"
        s = "^{\\ast}" if (h == h and abs(m) > h) else ""
        n = 3 if s and f"{abs(m):.2f}" == f"{h:.2f}" else 2   # an interval that barely excludes zero needs the extra digit
        return f"${m:+.{n}f}\\pm{h:.{n}f}{s}$"

    hdr = ("\\begin{table}[t]\n\\centering\n"
           "\\caption{Paired macro-F1 contrasts under both detection models on the main split "
           "(points, seeds 101--120; $^{\\ast}$: unadjusted 95\\% interval excludes zero).}\n"
           "\\label{tab:physics}\n"
           "\\renewcommand{\\arraystretch}{1.05}\n\\footnotesize\n"
           "\\setlength{\\tabcolsep}{4pt}\n"
           "\\begin{tabular}{@{}l c r r@{}}\n\\toprule\n"
           "\\textbf{Contrast} & $\\eta$ & "
           "\\begin{tabular}[b]{@{}c@{}}\\textbf{Default}\\\\"
           "\\textbf{detector}\\end{tabular} & "
           "\\begin{tabular}[b]{@{}c@{}}\\textbf{Guarded}\\\\"
           "\\textbf{Rayleigh}\\end{tabular} \\\\\n"
           "\\midrule\n")
    ROWS = [("ClassAvg $-$ CE", "DCaCe"),
            ("DC-Fed $-$ ClassAvg", "DDcCa"),
            ("Oracle $-$ ClassAvg", "DOvCa"),
            ("LA $-$ ClassAvg", "DLaCa"),
            ("CE $-$ Full", "DCeFf")]
    body = []
    for j, (lab, stem) in enumerate(ROWS):
        for e, et, es in ((1 / 3, "Sel", "$1/3$"), (1.0, "Ref", "$1$"),
                          (3.0, "Mild", "$3$")):
            cells = [cell(*PHYS_RAW.get((stem, tag, et),
                                        (float("nan"), float("nan"))))
                     for tag in ("Con", "Both")]
            name = lab if et == "Sel" else ""
            body.append(f"{name} & {es} & " + " & ".join(cells) + " \\\\")
        if j + 1 < len(ROWS):
            body.append("\\addlinespace[1.5pt]")
    tail = "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return hdr + "\n".join(body) + "\n" + tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("OUTPUT_DIR") or os.path.join(ROOT, "outputs"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    macros = {}

    mechanism_figure(args.out, macros)
    baseline_figure(args.out)
    attribution_figure(args.out)
    attribution_macros(macros)
    buffer_macros(macros)
    physics_macros(macros)
    audit_macros(macros)
    volume_macros(macros)
    tabs = [baseline_table(macros), physics_table(macros)]
    mechanism_table(macros)   # macros only; Fig. 4(a,b) carries the table
    capacity_macros(macros)

    with open(os.path.join(args.out, "tables_v2.tex"), "w",
              encoding="utf-8") as fh:
        fh.write("% tables_v2.tex -- generated by make_comparison_outputs.py\n\n")
        fh.write("\n\n".join(tabs))
    print("  tables -> tables_v2.tex")

    # numbers_sensors.tex is loaded first by the manuscript, so any macro it
    # already defines must not be redefined here. Where both pipelines compute
    # the same quantity the values have to agree; a disagreement is a real
    # inconsistency between them and is reported rather than silently resolved.
    base = os.path.join(args.out, "numbers_sensors.tex")
    existing = {}
    if os.path.exists(base):
        import re
        for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}",
                             open(base, encoding="utf-8").read()):
            existing[m.group(1)] = m.group(2)
    clashes = [k for k in macros if k in existing]
    disagree = [k for k in clashes if existing[k] != macros[k]]
    for k in clashes:
        del macros[k]
    with open(os.path.join(args.out, "numbers_v2.tex"), "w",
              encoding="utf-8") as fh:
        fh.write("% numbers_v2.tex -- generated by make_comparison_outputs.py\n")
        fh.write("% loaded after numbers_sensors.tex; names defined there are\n"
                 "% owned by that file and are not repeated here.\n")
        for k, v in sorted(macros.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(f"  macros -> numbers_v2.tex ({len(macros)}; "
          f"{len(clashes)} already owned by numbers_sensors.tex)")
    for k in disagree:
        print(f"  ! VALUE DISAGREEMENT on {k}: "
              f"numbers_sensors={existing[k]!r} vs v2={macros.get(k)!r}")
    if disagree:
        raise SystemExit("the two pipelines disagree on a shared macro")


if __name__ == "__main__":
    main()
