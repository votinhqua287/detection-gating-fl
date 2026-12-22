"""
Posterior-stability study: is detection-induced missingness ignorable given
the crop?

The federated experiments report that reweighting by the detection
probability changes no primary metric. That is a result about one estimator
on one task. This script asks the prior question -- whether a correction is
needed at all -- with three measurements that involve no federation and no
weighting, so the answer does not depend on the estimator under test.

  T1 structural.   The detection indicator S is drawn from a probability that
                   depends on the crop only through the scalar return
                   statistic g(x), which is itself a deterministic function of
                   the crop. Selection is therefore a randomized function of
                   x alone, so S is conditionally independent of the label
                   given the crop. Reported as the correlation between the
                   return statistic and the residual of the network posterior,
                   which is zero under that independence.

  T2 residual-information test.  A correction can only change the risk
                   minimiser if the learner posterior fails to absorb the
                   selection axis. Fit, on held-out data, a multinomial model
                   whose offset is the trained network logits and whose free
                   features are the return statistic and its square. The
                   likelihood-ratio statistic against the offset-only model
                   measures label information that lies along the selection
                   axis and is NOT already carried by the posterior. Under
                   ignorability plus a well-specified posterior this is
                   chi-square noise.

  T3 stratum transfer.  Train one network on high-return crops only and one on
                   low-return crops only, matched per class for sample size,
                   and compare their posteriors on a common test set. The
                   comparison is against the seed-to-seed spread of two
                   networks trained on the SAME stratum. If a change of
                   stratum moves the posterior no further than a change of
                   seed, the conditional law p(y | x) is stable along the axis
                   that detection selects on, and the missingness is benign
                   covariate shift rather than a shift of the thing being
                   learned.

Run:  python scripts/posterior_stability.py [--seeds 10] [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy.stats import t as t_dist
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.paths import crops

from src.data.carrada_dataset import CarradaSampleStore          # noqa: E402
from src.models.radar_cnn_gn import RadarCNNGN                    # noqa: E402
from src.sensing.inclusion import detection_probability_eta       # noqa: E402
from src.evaluation.metrics import macro_f1, balanced_accuracy    # noqa: E402

OUT = os.path.join(ROOT, "results", "grid", "posterior_stability.json")


# --------------------------------------------------------------------------
# shared training helper (centralized, same recipe as run_centralized)
# --------------------------------------------------------------------------
def train_on(store, ids, seed, epochs=40, lr=0.02, batch_size=64,
             width=1.0, dropout=0.2, device="cpu"):
    torch.manual_seed(seed)
    model = RadarCNNGN(in_ch=store.crop_shape[0], num_classes=store.num_classes,
                       width=width, dropout=dropout).to(device)
    X, Y = store.batch([int(s) for s in ids])
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                          weight_decay=1e-4)
    n = X.shape[0]
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for a in range(0, n, batch_size):
            idx = perm[a:a + batch_size]
            opt.zero_grad()
            loss = F.cross_entropy(model(X[idx].to(device)), Y[idx].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def logits_of(model, X, device="cpu", chunk=512):
    out = []
    for a in range(0, X.shape[0], chunk):
        out.append(model(X[a:a + chunk].to(device)).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def balanced_subsample(labels, ids, per_class, rng):
    keep = []
    for c in np.unique(labels):
        pool = ids[labels == c]
        keep.extend(rng.choice(pool, size=per_class, replace=False).tolist())
    return np.array(sorted(keep), dtype=int)


def softmax_np(z):
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------
# T2: residual-information likelihood-ratio test
# --------------------------------------------------------------------------
def fit_offset_model(offset, feats, y, nc, iters=400):
    """Multinomial logistic with a fixed per-class offset and free weights on
    `feats`. Returns (negative log-likelihood, free-parameter count, fitted
    logits). feats=None fits the offset-only null model, which still spends
    the free per-class intercepts."""
    t_off = torch.tensor(offset, dtype=torch.float64)
    t_y = torch.tensor(y, dtype=torch.long)
    b = torch.zeros(nc, dtype=torch.float64, requires_grad=True)
    params = [b]
    if feats is None:
        t_f, W = None, None
    else:
        t_f = torch.tensor(feats, dtype=torch.float64)
        W = torch.zeros(t_f.shape[1], nc, dtype=torch.float64,
                        requires_grad=True)
        params.append(W)
    opt = torch.optim.LBFGS(params, max_iter=iters,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = t_off + b
        if t_f is not None:
            z = z + t_f @ W
        loss = F.cross_entropy(z, t_y, reduction="mean")
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        z = t_off + b
        if t_f is not None:
            z = z + t_f @ W
        nll = float(F.cross_entropy(z, t_y, reduction="sum"))
        zn = z.numpy().astype(np.float64)
        par = (b.numpy().astype(np.float64),
               None if W is None else W.numpy().astype(np.float64))
    k = (nc - 1) + (0 if feats is None else feats.shape[1] * (nc - 1))
    return nll, k, zn, par


def apply_offset_model(offset, feats, par):
    """Apply parameters fitted on one split to another split."""
    b, W = par
    z = offset + b
    if W is not None and feats is not None:
        z = z + feats @ W
    return z


def chi2_sf(x, df):
    """Upper tail of the chi-square distribution, no SciPy dependency.
    Regularized upper incomplete gamma Q(df/2, x/2), series below a+1 and
    continued fraction above."""
    if x <= 0:
        return 1.0
    a, xx = df / 2.0, x / 2.0
    if xx < a + 1.0:
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(500):
            ap += 1.0
            d *= xx / ap
            s += d
            if abs(d) < abs(s) * 1e-14:
                break
        return 1.0 - s * math.exp(-xx + a * math.log(xx) - math.lgamma(a))
    b, c = xx + 1.0 - a, 1e300
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-14:
            break
    return h * math.exp(-xx + a * math.log(xx) - math.lgamma(a))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    store = CarradaSampleStore(
        crops(), stat="contrast")
    nc = store.num_classes
    tr = store.ids_by_split("train")
    va = store.ids_by_split("val")
    te = store.ids_by_split("test")
    n_all = len(store._y)
    g_all = np.array([store.gain_db(int(i)) for i in range(n_all)])
    y_all = np.array([store.label(int(i)) for i in range(n_all)])

    res = dict(stat="contrast", n_train=len(tr), n_val=len(va), n_test=len(te),
               seeds=args.seeds)
    t0 = time.time()

    # ---------------- reference networks on the full training split --------
    print("[T1/T2] reference networks on the full train split ...", flush=True)
    Xva, Yva = store.batch([int(s) for s in va])
    Xte, Yte = store.batch([int(s) for s in te])
    yva, yte = Yva.numpy(), Yte.numpy()

    lr_stats, t1_corr, ref_perf, transfer = [], [], [], []
    for s in range(args.seeds):
        model = train_on(store, tr, seed=700 + s)
        fitted = {}
        # One standardization for both splits, estimated on validation, so
        # the correction fitted there is applied to the test split unchanged.
        g_va = g_all[va].astype(np.float64)
        g_mu, g_sd = float(g_va.mean()), float(g_va.std() + 1e-12)
        for split, X, y, ids in (("val", Xva, yva, va), ("test", Xte, yte, te)):
            lo = logits_of(model, X)
            g = g_all[ids].astype(np.float64)
            gz = (g - g_mu) / g_sd
            feats = np.stack([gz, gz ** 2], axis=1)
            nll0, k0, z0, p0 = fit_offset_model(lo, None, y, nc)
            nll1, k1, z1, p1 = fit_offset_model(lo, feats, y, nc)
            fitted[split] = dict(lo=lo, feats=feats, y=y, z0=z0,
                                 p0=p0, p1=p1)
            stat = 2.0 * (nll0 - nll1)
            df = k1 - k0
            # Practical effect size: a likelihood-ratio test answers whether
            # the return statistic carries ANY residual label information; the
            # decision rule only changes if that information moves the argmax.
            f0 = macro_f1(y, z0.argmax(1), nc)
            f1c = macro_f1(y, z1.argmax(1), nc)
            lr_stats.append(dict(seed=700 + s, split=split, n=int(len(y)),
                                 nll0=nll0, nll1=nll1, lr_stat=stat, df=df,
                                 p=chi2_sf(stat, df),
                                 delta_nll_per_sample=(nll0 - nll1) / len(y),
                                 macro_f1_offset_only=f0,
                                 macro_f1_with_g=f1c,
                                 delta_macro_f1=f1c - f0,
                                 frac_argmax_changed=float(
                                     np.mean(z0.argmax(1) != z1.argmax(1)))))
            if split == "test":
                post = softmax_np(lo)
                resid = np.eye(nc)[y] - post
                for c in range(nc):
                    t1_corr.append(float(np.corrcoef(resid[:, c], gz)[0, 1]))
                pred = lo.argmax(1)
                ref_perf.append(dict(macro_f1=macro_f1(yte, pred, nc),
                                     bal_acc=balanced_accuracy(yte, pred, nc)))
        # Honest version of the headroom: the correction that uses the return
        # statistic is fitted on the validation split and applied unchanged to
        # the test split, so the gain is out-of-sample. The same-split numbers
        # above are kept as the (optimistic) in-sample reference.
        fv, ft = fitted["val"], fitted["test"]
        zt0 = apply_offset_model(ft["lo"], None, fv["p0"])
        zt1 = apply_offset_model(ft["lo"], ft["feats"], fv["p1"])
        transfer.append(dict(
            seed=700 + s,
            macro_f1_offset_only=macro_f1(ft["y"], zt0.argmax(1), nc) * 100.0,
            macro_f1_with_g=macro_f1(ft["y"], zt1.argmax(1), nc) * 100.0,
            delta_macro_f1=(macro_f1(ft["y"], zt1.argmax(1), nc)
                            - macro_f1(ft["y"], zt0.argmax(1), nc)) * 100.0,
            frac_argmax_changed=float(np.mean(zt0.argmax(1) != zt1.argmax(1)))))
        print(f"   seed {700 + s}: LR(test)={lr_stats[-1]['lr_stat']:.2f} "
              f"p={lr_stats[-1]['p']:.3f}  "
              f"val-fitted g-correction on test: "
              f"{transfer[-1]['delta_macro_f1']:+.2f} F1", flush=True)
    res["T2_lr"] = lr_stats
    res["T2_transfer"] = transfer
    res["T1_resid_corr"] = dict(values=t1_corr,
                                mean_abs=float(np.mean(np.abs(t1_corr))),
                                max_abs=float(np.max(np.abs(t1_corr))))
    res["ref_perf"] = ref_perf

    # ---------------- T3: stratum transfer ---------------------------------
    print("[T3] stratum-transfer networks ...", flush=True)
    g_tr, y_tr = g_all[tr], y_all[tr]
    med = float(np.median(g_tr))
    hi_ids, lo_ids = tr[g_tr >= med], tr[g_tr < med]
    per_class = int(min(min(np.sum(y_all[hi_ids] == c) for c in range(nc)),
                        min(np.sum(y_all[lo_ids] == c) for c in range(nc))))
    rng = np.random.default_rng(4242)
    res["T3_setup"] = dict(
        median_g_db=med, n_high=int(len(hi_ids)), n_low=int(len(lo_ids)),
        per_class=per_class,
        class_counts_high=[int(np.sum(y_all[hi_ids] == c)) for c in range(nc)],
        class_counts_low=[int(np.sum(y_all[lo_ids] == c)) for c in range(nc)],
        admit_prob_high=float(np.mean(
            detection_probability_eta(1.0, g_all[hi_ids]))),
        admit_prob_low=float(np.mean(
            detection_probability_eta(1.0, g_all[lo_ids]))))
    print("   " + json.dumps(res["T3_setup"]), flush=True)

    def posteriors_on(sub, seed):
        m = train_on(store, sub, seed=seed)
        lo = logits_of(m, Xte)
        pred = lo.argmax(1)
        return softmax_np(lo), dict(macro_f1=macro_f1(yte, pred, nc),
                                    bal_acc=balanced_accuracy(yte, pred, nc))

    def posteriors(ids, seed):
        return posteriors_on(balanced_subsample(y_all[ids], ids, per_class,
                                                rng), seed)

    def disjoint_balanced_pair(pool, k, rnd):
        """Two disjoint class-balanced sets of k samples per class, drawn from
        the same pool. This is the null the stratum split is measured against:
        same sizes, same class balance, disjoint training data, and the ONLY
        difference from the stratum comparison is that the split is random
        instead of aligned with the detector return statistic."""
        a, b = [], []
        for c in range(nc):
            cand = rnd.permutation(pool[y_all[pool] == c])
            a.extend(cand[:k].tolist())
            b.extend(cand[k:2 * k].tolist())
        return (np.array(sorted(a), dtype=int), np.array(sorted(b), dtype=int))

    pool_ok = all(np.sum(y_all[tr] == c) >= 2 * per_class for c in range(nc))
    res["T3_setup"]["random_control_feasible"] = bool(pool_ok)
    res["T3_setup"]["train_class_counts"] = [int(np.sum(y_all[tr] == c))
                                             for c in range(nc)]

    def sym_kl(p, q):
        p = np.clip(p, 1e-9, 1.0)
        q = np.clip(q, 1e-9, 1.0)
        return float(np.mean(np.sum(p * np.log(p / q) + q * np.log(q / p),
                                    axis=1)))

    def tvd(p, q):
        return float(np.mean(0.5 * np.abs(p - q).sum(axis=1)))

    cross, within_hi, within_lo, rand, perf = [], [], [], [], []
    for s in range(args.seeds):
        pH1, mH1 = posteriors(hi_ids, 800 + 2 * s)
        pH2, mH2 = posteriors(hi_ids, 801 + 2 * s)
        pL1, mL1 = posteriors(lo_ids, 900 + 2 * s)
        pL2, mL2 = posteriors(lo_ids, 901 + 2 * s)
        cross.append(dict(sym_kl=sym_kl(pH1, pL1), tvd=tvd(pH1, pL1)))
        within_hi.append(dict(sym_kl=sym_kl(pH1, pH2), tvd=tvd(pH1, pH2)))
        within_lo.append(dict(sym_kl=sym_kl(pL1, pL2), tvd=tvd(pL1, pL2)))
        row = dict(high=mH1, high2=mH2, low=mL1, low2=mL2)
        rtxt = ""
        if pool_ok:
            rA, rB = disjoint_balanced_pair(tr, per_class, rng)
            pR1, mR1 = posteriors_on(rA, 1000 + 2 * s)
            pR2, mR2 = posteriors_on(rB, 1001 + 2 * s)
            rand.append(dict(sym_kl=sym_kl(pR1, pR2), tvd=tvd(pR1, pR2)))
            row.update(rand_a=mR1, rand_b=mR2)
            rtxt = f"  random-split TVD={rand[-1]['tvd']:.4f}"
        perf.append(row)
        print(f"   seed pair {s}: cross TVD={cross[-1]['tvd']:.4f}{rtxt}  "
              f"within-high TVD={within_hi[-1]['tvd']:.4f}  "
              f"within-low TVD={within_lo[-1]['tvd']:.4f}", flush=True)
    res["T3"] = dict(cross=cross, within_high=within_hi, within_low=within_lo,
                     random_split=rand, perf=perf)

    def sm(rows, f):
        v = np.array([r[f] for r in rows], float)
        sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        ci = (float(t_dist.ppf(0.975, len(v) - 1)) * sd / np.sqrt(len(v))
              if len(v) > 1 else float("nan"))
        return dict(mean=float(v.mean()), sd=sd, ci95=float(ci), n=len(v))

    res["T3_summary"] = {k: {f: sm(rows, f) for f in ("sym_kl", "tvd")}
                         for k, rows in (("cross", cross),
                                         ("within_high", within_hi),
                                         ("within_low", within_lo),
                                         ("random_split", rand))
                         if rows}
    if rand:
        # The headline of T3: how far the stratum split moves the posterior
        # relative to a random split of the same size and class balance.
        d = np.array([c["tvd"] for c in cross]) - \
            np.array([r["tvd"] for r in rand])
        sd = float(d.std(ddof=1)) if len(d) > 1 else float("nan")
        res["T3_cross_minus_random_tvd"] = dict(
            mean=float(d.mean()), sd=sd,
            ci95=float(t_dist.ppf(0.975, len(d) - 1) * sd / np.sqrt(len(d)))
            if len(d) > 1
            else float("nan"), n=int(len(d)))
    res["runtime_s"] = time.time() - t0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", args.out, f"({res['runtime_s'] / 60:.1f} min)")


if __name__ == "__main__":
    main()
