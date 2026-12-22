"""
How much of the detection-induced selection actually reaches the loss?

The admission probabilities reported in the results are per-observation: they
say how likely a candidate is to be detected on any one pass. The learner does
not train on one pass. It trains on a duplicate-free FIFO buffer that a client
fills over many without-replacement replays of its own partition, so a target
missed on one pass can be admitted on a later one, and the quantity that
matters for the objective is the composition of the buffer at training time,
not the composition of a single round's detections.

This script measures that. It replays the admission process exactly, using the
same classes and the same keyed random draws as the simulation, and at every
round in which a client trains it compares the buffer against that client's
own candidate partition along the two axes the selection acts on: the class
and the contrast decile. It trains nothing.

Reported per operating point:
  occupancy        mean buffer size at training time, against the cap
  coverage         fraction of a client's partition present in its buffer
  tv_class         total-variation distance between the buffer class marginal
                   and the partition class marginal
  tv_decile        the same along contrast deciles
  buf_admit_lo     buffer share of the weakest partition decile, divided by the
                   partition share, so 1.0 means the weakest returns are as
                   well represented in the buffer as in the partition
  ever_admitted    fraction of partition members admitted at least once

Run:  python scripts/buffer_selection.py [--seeds 20]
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
from src.sensing.inclusion import (DP,                               # noqa: E402
                                   detection_probability_eta,
                                   estimated_probability_eta)
from src.fl.sim import (SimConfig, EpochStream, BufferW,             # noqa: E402
                        dirichlet_partition, sequence_partition)

OUT = os.path.join(ROOT, "results", "grid", "buffer_selection.json")
ETA = [1 / 3, 1.0, 3.0]


def tvd(p, q):
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    ps = p.sum()
    qs = q.sum()
    if ps <= 0 or qs <= 0:
        return float("nan")
    return float(0.5 * np.abs(p / ps - q / qs).sum())


def replay(store, cfg: SimConfig, seed: int, dec_edges):
    nc = store.num_classes
    dp = DP.with_(Pfa=cfg.p_fa, swerling=cfg.swerling)
    p_fa_win = (1.0 - (1.0 - cfg.p_fa) ** cfg.fa_cells) if cfg.fa_cells else 0.0
    train_ids = store.ids_by_split("train")
    n_all = len(store._y)
    y_all = np.array([store.label(i) for i in range(n_all)])
    g_all = np.array([store.gain_db(i) for i in range(n_all)])
    d_all = np.digitize(g_all, dec_edges)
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
    ever = [set() for _ in range(V)]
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
            rk = np.random.default_rng([seed, 1000 + t, k])
            eps = rk.normal(0.0, cfg.sigma_g_db, size=len(cand))
            p_true = detection_probability_eta(cfg.eta0, g, dp)
            _ = estimated_probability_eta(cfg.eta0, g, eps,
                                          cfg.bias_db + cbias[yc], dp)
            if cfg.mcar_p > 0.0:
                # rate-matched control, as in sim.py: the same expected
                # admission rate, independent of class and return
                p_true = np.full(len(cand), cfg.mcar_p)
            u = rk.random(len(cand))
            det = u < p_true
            fa = ((rk.random(len(cand)) < p_fa_win) & (~det)) if p_fa_win > 0                 else np.zeros(len(cand), bool)
            yfa = np.full(len(cand), -1, dtype=np.int64)
            if fa.any():
                yfa[fa] = rk.integers(0, nc, size=int(fa.sum()))
            adm = det | fa
            buffers[k].add(cand[adm], p_true[adm], p_true[adm], yfa[adm])
            ever[k].update(int(i) for i in cand[adm])

        rs = np.random.default_rng([seed, 900, t])
        participants = rs.choice(V, size=m, replace=False)
        for k in participants:
            k = int(k)
            ids = np.array(buffers[k].ids, dtype=int)
            if len(ids) < cfg.min_local:
                continue
            part = parts[k]
            yb = y_all[ids].copy()
            yfa_buf = buffers[k].fa_labels()
            m_fa = yfa_buf >= 0
            if m_fa.any():
                yb[m_fa] = yfa_buf[m_fa]
            bc = np.bincount(yb, minlength=nc).astype(float)
            pc = np.bincount(y_all[part], minlength=nc).astype(float)
            bd = np.bincount(d_all[ids], minlength=10).astype(float)
            pd_ = np.bincount(d_all[part], minlength=10).astype(float)
            lo_ratio = float("nan")
            if pd_[0] > 0 and pd_.sum() > 0 and bd.sum() > 0:
                lo_ratio = (bd[0] / bd.sum()) / (pd_[0] / pd_.sum())
            rows.append(dict(
                occupancy=int(len(ids)),
                part_size=int(len(part)),
                coverage=float(len(set(ids.tolist()) & set(part.tolist()))
                               / max(1, len(part))),
                tv_class=tvd(bc, pc),
                tv_decile=tvd(bd, pd_),
                buf_admit_lo=lo_ratio,
                fa_share=float(m_fa.mean()) if len(ids) else float("nan"),
                label_err=float((yb != y_all[ids]).mean()) if len(ids)
                else float("nan"),
                ever_admitted=float(len(ever[k]) / max(1, len(part)))))
    return rows


FIELDS = ["occupancy", "part_size", "coverage", "tv_class", "tv_decile",
          "buf_admit_lo", "fa_share", "label_err", "ever_admitted"]


def mci(v):
    v = np.asarray([x for x in v if x == x], float)
    n = len(v)
    if n == 0:
        return float("nan"), float("nan")
    if n < 2:
        return float(v.mean()), 0.0
    return (float(v.mean()),
            float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    seeds = list(range(101, 101 + args.seeds))

    stores = {st: CarradaSampleStore(
        crops(), stat=st)
        for st in ("contrast", "cfar")}
    edges = {}
    for st, sto in stores.items():
        tr = sto.ids_by_split("train")
        g_tr = np.array([sto.gain_db(int(s)) for s in tr])
        edges[st] = np.quantile(g_tr, np.linspace(0.1, 0.9, 9))

    conds = [dict(label=f"eta={e:.4g}", eta0=e) for e in ETA]
    # the rate-matched control at the mean admission rate of each condition
    for e, pm in zip(ETA, (0.1532, 0.4900, 0.8606)):
        conds.append(dict(label=f"eta={e:.4g}, rate-matched", eta0=e,
                          mcar_p=pm))
    conds.append(dict(label="eta=1/3, sequence partition", eta0=1 / 3,
                      partition="sequence"))
    conds.append(dict(label="eta=1/3, buffer 64", eta0=1 / 3, buffer_cap=64))
    # corrected detector physics: guard-cell linear-power statistic and a
    # Rayleigh-fluctuating target, one factor at a time and then both
    for e in ETA:
        conds.append(dict(label=f"eta={e:.4g}, cfar", eta0=e, stat="cfar"))
        conds.append(dict(label=f"eta={e:.4g}, swerling 1", eta0=e,
                          swerling=1))
        conds.append(dict(label=f"eta={e:.4g}, cfar + swerling 1", eta0=e,
                          stat="cfar", swerling=1))
    for pf in (1e-6, 1e-2):
        conds.append(dict(label=f"eta=1, cfar + swerling 1, P_FA={pf:g}",
                          eta0=1.0, stat="cfar", swerling=1, p_fa=pf,
                          fa_cells=144))
    conds.append(dict(label="eta=1, cfar + swerling 1, P_FA=0.0001",
                      eta0=1.0, stat="cfar", swerling=1, p_fa=1e-4,
                      fa_cells=144))

    out = []
    for cond in conds:
        kw = {k: v for k, v in cond.items() if k != "label"}
        st = kw.pop("stat", "contrast")
        store, dec_edges = stores[st], edges[st]
        per_seed = {f: [] for f in FIELDS}
        n_rows = 0
        for s in seeds:
            rows = replay(store, SimConfig(stat=st, **kw), s, dec_edges)
            n_rows += len(rows)
            for f in FIELDS:
                v = [r[f] for r in rows if r[f] == r[f]]
                if v:
                    per_seed[f].append(float(np.mean(v)))
        entry = dict(label=cond["label"], seeds=len(seeds),
                     n_client_rounds=n_rows)
        for f in FIELDS:
            mu, h = mci(per_seed[f])
            entry[f] = dict(mean=mu, ci95=h)
        out.append(entry)
        print(f"{cond['label']:30s} occ={entry['occupancy']['mean']:6.1f}"
              f"  part={entry['part_size']['mean']:6.1f}"
              f"  coverage={entry['coverage']['mean']:.3f}"
              f"  ever={entry['ever_admitted']['mean']:.3f}"
              f"  tv_class={entry['tv_class']['mean']:.3f}"
              f"  tv_decile={entry['tv_decile']['mean']:.3f}"
              f"  lo_ratio={entry['buf_admit_lo']['mean']:.3f}"
              f"  fa={entry['fa_share']['mean']:.3f}"
              f"  lab_err={entry['label_err']['mean']:.3f}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
