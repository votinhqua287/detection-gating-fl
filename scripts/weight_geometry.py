"""
Weight geometry: how much correction is left for the detection probability
once the loss is already class-averaged?

This is an arithmetic diagnostic, not an experiment. It trains nothing. It
replays the admission process of the federated simulation exactly -- the
candidate streams, the detection draws, and the duplicate-free buffers are
all keyed by (seed, round, client) and never depend on the model -- and then
looks at the weight vectors the compared objectives would have applied to
each buffer.

The decomposition. Write omega_i = min(w_max, 1 / p_hat_i) for the clipped
inverse-probability weight of buffered sample i, and split the variance of
log omega inside a client buffer into a between-class part and a within-class
part. Class averaging equalises total mass per class, so it already absorbs
the between-class part of that variation, exactly and by construction. What a
detector-probability correction adds on top of class averaging is the
within-class part and nothing else. If the between-class share is large, the
two objectives are numerically close before a single gradient step is taken,
and no amount of training data or network capacity can make them differ --
the null is then a property of the weights, not of the learner.

The script reports, per operating point:
  between_share      between-class share of Var(log omega), mean over the
                     client-rounds that actually trained
  cos_dc_ca          cosine similarity between the DC-Fed weight vector and
                     the Fed-ClassAvg weight vector on the same buffer
  rel_tilt           mean |w_DC / w_CA - 1|, the relative reweighting that
                     survives class averaging
  ess_within         effective sample size of the within-class residual
                     weights, as a fraction of buffer size
  clip_frac          fraction of buffered samples whose weight is clipped

Being training-free, the diagnostic transfers to any dataset and any detector
for which admission probabilities can be estimated, which is the sense in
which it is a general statement rather than a fact about this task.

Run:  python scripts/weight_geometry.py [--seeds 20] [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.paths import crops

from src.data.carrada_dataset import CarradaSampleStore              # noqa: E402
from src.sensing.inclusion import (detection_probability_eta,        # noqa: E402
                                   estimated_probability_eta,
                                   clipped_weight, effective_sample_size)
from src.fl.sim import (SimConfig, EpochStream, BufferW,             # noqa: E402
                        dirichlet_partition, sequence_partition,
                        class_normalized)
from src.fl.dcfed import self_normalize                              # noqa: E402

OUT = os.path.join(ROOT, "results", "grid", "weight_geometry.json")
ETA = [1 / 3, 8 / 15, 2 / 3, 1.0, 4 / 3, 2.0, 3.0]


def var_decomposition(log_w, y):
    """Between-class share of the variance of log omega inside one buffer.
    Returns nan when the buffer holds a single class or has no spread, since
    the split is undefined there."""
    v_tot = float(np.var(log_w))
    if v_tot <= 1e-12:
        return float("nan")
    present = np.unique(y)
    if len(present) < 2:
        return float("nan")
    n = len(log_w)
    v_within = 0.0
    for c in present:
        m = y == c
        v_within += m.sum() / n * float(np.var(log_w[m]))
    return float(1.0 - v_within / v_tot)


def within_class_residual(omega, y):
    """omega divided by its own class mean: the part of the weight that class
    averaging does NOT absorb."""
    r = np.ones_like(omega, dtype=np.float64)
    for c in np.unique(y):
        m = y == c
        mu = omega[m].mean()
        if mu > 0:
            r[m] = omega[m] / mu
    return r


def replay(store, cfg: SimConfig, seed: int, w_max: float):
    """Replay admission for one (seed, cfg) and measure the weight geometry of
    every buffer that would have trained. Mirrors run_federated exactly up to
    the point where local training begins."""
    nc = store.num_classes
    train_ids = store.ids_by_split("train")
    n_all = len(store._y)
    y_all = np.array([store.label(i) for i in range(n_all)])
    g_all = np.array([store.gain_db(i) for i in range(n_all)])
    y_tr = y_all[train_ids]

    rng_part = np.random.default_rng([seed, 555])
    if cfg.partition == "sequence":
        parts = sequence_partition(store, train_ids)
    else:
        parts = dirichlet_partition(y_tr, train_ids, cfg.num_clients,
                                    cfg.dirichlet_alpha, rng_part)
    V = len(parts)
    m = min(cfg.clients_per_round, V)
    streams = [EpochStream(parts[k], seed, k) for k in range(V)]
    buffers = [BufferW(cfg.buffer_cap) for _ in range(V)]
    cbias = np.asarray(cfg.class_bias_db, float)

    rows = []
    for t in range(cfg.num_rounds):
        for k in range(V):
            if len(parts[k]) == 0:
                continue
            cand = streams[k].take(cfg.cand_per_round)
            if len(cand) == 0:
                continue
            g = g_all[cand]
            yc = y_all[cand]
            p_true = detection_probability_eta(cfg.eta0, g)
            rk = np.random.default_rng([seed, 1000 + t, k])
            eps = rk.normal(0.0, cfg.sigma_g_db, size=len(cand))
            p_hat = estimated_probability_eta(cfg.eta0, g, eps,
                                              cfg.bias_db + cbias[yc])
            u = rk.random(len(cand))
            det = u < p_true
            buffers[k].add(cand[det], p_true[det], p_hat[det])

        rs = np.random.default_rng([seed, 900, t])
        participants = rs.choice(V, size=m, replace=False)
        for k in participants:
            buf = buffers[int(k)]
            ids = np.array(buf.ids, dtype=int)
            if len(ids) < cfg.min_local:
                continue
            if len(ids) > cfg.max_local:
                rt = np.random.default_rng([seed, 2000 + t, int(k)])
                sub = rt.choice(len(ids), size=cfg.max_local, replace=False)
                ids = ids[sub]
                pt_all, ph_all = buf.probs()
                ph = ph_all[sub]
            else:
                _, ph = buf.probs()
            y = y_all[ids]
            omega = clipped_weight(ph, w_max)
            w_dc = self_normalize(class_normalized(omega, y))
            w_ca = self_normalize(class_normalized(np.ones(len(y)), y))
            res = within_class_residual(omega, y)
            cos = float(np.dot(w_dc, w_ca) /
                        (np.linalg.norm(w_dc) * np.linalg.norm(w_ca) + 1e-12))
            rows.append(dict(
                n=int(len(y)),
                between_share=var_decomposition(np.log(omega), y),
                cos_dc_ca=cos,
                rel_tilt=float(np.mean(np.abs(w_dc / np.maximum(w_ca, 1e-12)
                                              - 1.0))),
                ess_within=float(effective_sample_size(self_normalize(res))
                                 / len(res)),
                ess_full=float(effective_sample_size(w_dc) / len(w_dc)),
                clip_frac=float(np.mean(1.0 / np.maximum(ph, 1e-12) > w_max)),
                n_classes=int(len(np.unique(y)))))
    return rows


def mci(v, conf=0.95):
    v = np.asarray([x for x in v if x == x], float)
    if len(v) == 0:
        return float("nan"), float("nan")
    if len(v) < 2:
        return float(v.mean()), 0.0
    h = float(stats.t.ppf(0.5 + conf / 2, len(v) - 1)
              * v.std(ddof=1) / math.sqrt(len(v)))
    return float(v.mean()), h


FIELDS = ["between_share", "cos_dc_ca", "rel_tilt", "ess_within", "ess_full",
          "clip_frac"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--w-max", type=float, default=10.0)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    seeds = list(range(101, 101 + args.seeds))

    store = CarradaSampleStore(
        crops(), stat="contrast")

    conditions = [dict(label=f"eta={e:.4g}", eta0=e) for e in ETA]
    conditions.append(dict(label="eta=1, sequence partition", eta0=1.0,
                           partition="sequence"))
    conditions.append(dict(label="eta=1/3, w_max=2", eta0=1 / 3, w_max=2.0))
    conditions.append(dict(label="eta=1/3, unclipped", eta0=1 / 3,
                           w_max=1e9))

    out = []
    for cond in conditions:
        kw = {k: v for k, v in cond.items() if k not in ("label", "w_max")}
        wmax = cond.get("w_max", args.w_max)
        per_seed = {f: [] for f in FIELDS}
        n_rows = 0
        for s in seeds:
            rows = replay(store, SimConfig(**kw), s, wmax)
            n_rows += len(rows)
            for f in FIELDS:
                v = [r[f] for r in rows if r[f] == r[f]]
                if v:
                    per_seed[f].append(float(np.mean(v)))
        entry = dict(label=cond["label"], w_max=wmax,
                     n_client_rounds=n_rows, seeds=len(seeds))
        for f in FIELDS:
            mu, h = mci(per_seed[f])
            entry[f] = dict(mean=mu, ci95=h)
        out.append(entry)
        print(f"{cond['label']:28s} between_share={entry['between_share']['mean']:.3f}"
              f"±{entry['between_share']['ci95']:.3f}"
              f"  cos={entry['cos_dc_ca']['mean']:.4f}"
              f"  rel_tilt={entry['rel_tilt']['mean']:.3f}"
              f"  ess_within={entry['ess_within']['mean']:.3f}"
              f"  clip={entry['clip_frac']['mean']:.3f}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
