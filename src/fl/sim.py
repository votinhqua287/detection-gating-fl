"""
Fixed-participation federated simulation.

  - the sensing control is the dimensionless operating factor eta (eta=1
    reference); the detector uses per-pulse SNR + coherent integration;
  - the detector return statistic is selectable via cfg.stat (store-level);
  - candidate streams are without-replacement epoch replays per client; a
    client buffer never holds the same crop id twice (re-admission refreshes
    recency and the admission-time probability estimate);
  - admission-time probabilities are stored with each buffered sample and never
    recomputed; optional fresh-only training (cfg.fresh_only) isolates the
    detection-selection stage from FIFO replay;
  - 2x2 objective decomposition: CE (fed_detected), ClassAvg (fed_classbal),
    IPW (ipw_latent), ClassAvg+IPW (dcfed);
  - single clipping control omega = min(w_max, 1/p_hat);
  - cfg.partition='sequence' uses each training recording sequence as a
    natural client.

Paired traces: partition, candidate epochs, detection draws, participation,
and initialization are keyed by (seed, round, client) and are identical for
every compared method within a seed.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np
import torch

from src.sensing.inclusion import (
    DP, detection_probability_eta, estimated_probability_eta,
    clipped_weight, effective_sample_size)
from src.fl.dcfed import (local_train_weighted, fedavg, predict,
                          per_class_ce, self_normalize)
from src.models.radar_cnn_gn import RadarCNNGN
from src.evaluation.metrics import (
    macro_f1, balanced_accuracy, accuracy, per_class_recall)

FED_METHODS = ("fed_full", "fed_detected", "fed_classbal", "fed_focal",
               "ipw_latent", "dcfed", "oracle_ipw", "ipw_unclipped",
               # external baselines: published class-imbalance and
               # selection-bias corrections, each implemented in its published
               # form rather than crossed with class averaging, so that the
               # comparison is with the method as its authors defined it
               "fed_cb", "fed_ldam", "fed_la", "fed_gdro",
               "fed_overlap", "ipw_trimmed",
               # ungated controls: the same local objective applied to the
               # full candidate stream, which separates a gain that answers
               # detection gating from a gain that the dataset's own class
               # prior would have produced anyway
               "fed_full_ca", "fed_full_la")

# methods that see every candidate instead of only the detected ones
UNGATED = ("fed_full", "fed_full_ca", "fed_full_la")


@dataclass
class SimConfig:
    method: str = "dcfed"
    num_clients: int = 20
    clients_per_round: int = 8
    num_rounds: int = 80
    cand_per_round: int = 24
    buffer_cap: int = 256
    min_local: int = 32
    max_local: int = 256
    eta0: float = 1.0                 # detector operating factor (eta=1 ref)
    dirichlet_alpha: float = 0.5
    partition: str = "dirichlet"      # 'dirichlet' | 'sequence'
    lr: float = 0.05
    local_epochs: int = 2
    batch_size: int = 32
    width: float = 1.0                # model capacity multiplier (channels)
    dropout: float = 0.2              # head dropout, regularization sweep
    weight_decay: float = 1e-4        # local L2 penalty, regularization sweep
    w_max: float = 10.0               # single clipping control
    sigma_g_db: float = 1.0
    bias_db: float = 0.0
    class_bias_db: tuple = (0.0, 0.0, 0.0)
    focal_gamma: float = 2.0
    cb_beta: float = 0.999            # Cui effective-number reweighting
    la_tau: float = 1.0               # logit-adjustment temperature
    ldam_max_margin: float = 0.5      # LDAM largest per-class margin
    drw_frac: float = 0.6             # LDAM-DRW deferral point, as a fraction
    gdro_lr: float = 0.01             # group-DRO exponentiated-gradient step
    trim_q: float = 0.95              # IPW trimming quantile of omega
    swerling: int = 0                 # 0 non-fluctuating, 1 Rayleigh target
    p_fa: float = 1e-4                # detector false-alarm probability
    fa_cells: int = 0                 # >0: cells tested per candidate window,
                                      # which turns on the false-alarm branch
    mcar_p: float = 0.0               # >0: admit at this constant rate instead
                                      # of the measured-return probability, the
                                      # rate-matched control that separates
                                      # informative selection from the plain
                                      # loss of training data
    fresh_only: bool = False          # ablation: train on O_k(t) only
    stat: str = "contrast"            # detector return statistic
    device: str = "cpu"
    tail_rounds: int = 5
    persist: bool = False
    blind_client: bool = False
    rho: float = -1.0      # >=0: Gaussian-copula persistence of the detection draw
    rho_cls: tuple = ()    # one rho per class; overrides rho, travels with p when permuted
    eta_het: bool = False  # each vehicle redraws eta every 20 rounds, log-uniform on [1/3, 3]
    permute: str = ''      # '' informative | 'client' | 'fleet': who receives which p
    buf_oracle: bool = False
    schedule: str = "uniform"  # 'uniform': invite m vehicles blindly | 'eligible_uniform': vehicles first report readiness
    id_swap: bool = False  # train on a fixed within-vehicle bijection of the buffered crop ids (trace-matched control)


def eligible_uniform(invited, eligible, m, rng):
    """Grant up to m uplink slots among vehicles that report enough samples.
    Ready vehicles of the blind invitation keep their place and order, spare
    slots are filled uniformly from the other ready vehicles, so the granted
    set is uniform over the ready ones."""
    ready = set(int(k) for k in eligible)
    keep = [int(k) for k in invited if int(k) in ready]
    pool = np.array(sorted(ready - set(keep)), dtype=int)
    n = min(m - len(keep), len(pool))
    fill = rng.choice(pool, size=n, replace=False).tolist() if n > 0 else []
    return np.array(keep + fill, dtype=int)


def dirichlet_partition(labels, ids, V, alpha, rng):
    parts = [[] for _ in range(V)]
    for c in np.unique(labels):
        cid = rng.permutation(ids[labels == c])
        prop = rng.dirichlet(alpha * np.ones(V))
        cuts = (np.cumsum(prop)[:-1] * len(cid)).astype(int)
        for v, chunk in enumerate(np.split(cid, cuts)):
            parts[v].extend(chunk.tolist())
    return [np.array(sorted(p), dtype=int) for p in parts]


def sequence_partition(store, ids):
    """R13: one client per training recording sequence (natural non-IID)."""
    seqs = sorted({store.seq_name(int(s)) for s in ids})
    by = {sq: [] for sq in seqs}
    for s in ids:
        by[store.seq_name(int(s))].append(int(s))
    return [np.array(sorted(by[sq]), dtype=int) for sq in seqs]


class EpochStream:
    """Without-replacement candidate replay: a client cycles through a
    fresh permutation of its partition each epoch; keyed rng per epoch keeps
    the stream identical across compared methods."""

    def __init__(self, part: np.ndarray, seed: int, client: int):
        self.part = part
        self.seed = seed
        self.client = client
        self.epoch = 0
        self.pos = 0
        self._perm = self._new_perm()

    def _new_perm(self):
        rng = np.random.default_rng([self.seed, 3000 + self.client, self.epoch])
        return rng.permutation(self.part)

    def take(self, n: int) -> np.ndarray:
        out = []
        while n > 0 and len(self.part) > 0:
            avail = len(self._perm) - self.pos
            k = min(n, avail)
            out.append(self._perm[self.pos:self.pos + k])
            self.pos += k
            n -= k
            if self.pos >= len(self._perm):
                self.epoch += 1
                self.pos = 0
                self._perm = self._new_perm()
        return np.concatenate(out) if out else np.array([], dtype=int)


class BufferW:
    """FIFO buffer of unique sample ids with admission-time (p_true, p_hat).
    Re-admission moves the id to the newest slot and refreshes its
    admission-time probabilities (physical re-observation)."""

    def __init__(self, cap: int):
        self.cap = cap
        self._order: list[int] = []
        self._pt: dict[int, float] = {}
        self._ph: dict[int, float] = {}
        self._yfa: dict[int, int] = {}

    def add(self, ids, pt, ph, yfa=None):
        if yfa is None:
            yfa = [-1] * len(ids)
        for i, a, b, yf in zip(ids, pt, ph, yfa):
            i = int(i)
            if i in self._pt:
                self._order.remove(i)
            self._order.append(i)
            self._pt[i] = float(a)
            self._ph[i] = float(b)
            self._yfa[i] = int(yf)
        while len(self._order) > self.cap:
            old = self._order.pop(0)
            del self._pt[old]
            del self._ph[old]
            del self._yfa[old]

    def fa_labels(self):
        return np.array([self._yfa[i] for i in self._order], dtype=np.int64)

    @property
    def ids(self):
        return list(self._order)

    def probs(self):
        ids = self._order
        return (np.array([self._pt[i] for i in ids]),
                np.array([self._ph[i] for i in ids]))

    def __len__(self):
        return len(self._order)


def class_normalized(omega: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Equal-mass-per-present-class normalization of the weights (the
    omega==1 case is the inverse-buffer-frequency class-average loss)."""
    w = np.zeros_like(omega, dtype=np.float64)
    present = np.unique(y)
    for c in present:
        mask = y == c
        s = omega[mask].sum()
        w[mask] = omega[mask] / s if s > 0 else 1.0 / mask.sum()
    return w * (len(y) / len(present))


def method_weights(method: str, y, pt, ph, cfg: SimConfig, num_classes: int,
                   t: int = 0):
    """Per-sample weights and, for the baselines that are not reweighting
    schemes, the extra terms the local trainer needs. `t` is the federated
    round index, which only the deferred-reweighting schedule of LDAM-DRW
    looks at."""
    n = len(y)
    extra = dict(focal=0.0, logit_offset=None, ldam_margin=None, gdro_lr=0.0)
    counts = np.array([max(1, int((y == c).sum())) for c in range(num_classes)],
                      float)
    if method in ("fed_full", "fed_detected"):
        w = np.ones(n)
    elif method == "fed_full_ca":
        w = class_normalized(np.ones(n), y)
    elif method == "fed_full_la":
        pri = counts / counts.sum()
        extra["logit_offset"] = cfg.la_tau * np.log(np.maximum(pri, 1e-12))
        w = np.ones(n)
    elif method == "fed_classbal":
        w = class_normalized(np.ones(n), y)
    elif method == "fed_focal":
        w = np.ones(n)
        extra["focal"] = cfg.focal_gamma
    elif method == "ipw_latent":
        w = clipped_weight(ph, cfg.w_max)
    elif method == "dcfed":
        w = class_normalized(clipped_weight(ph, cfg.w_max), y)
    elif method == "oracle_ipw":
        w = class_normalized(clipped_weight(pt, cfg.w_max), y)
    elif method == "ipw_unclipped":
        w = class_normalized(1.0 / np.maximum(ph, 1e-3), y)
    elif method == "fed_cb":
        # Cui et al., class-balanced loss by effective number of samples:
        # E_c = (1 - beta^{n_c}) / (1 - beta), weight proportional to 1/E_c.
        # beta -> 0 recovers plain CE and beta -> 1 recovers inverse frequency,
        # so this baseline spans the gap between Fed-CE and Fed-ClassAvg.
        b = cfg.cb_beta
        eff = (1.0 - np.power(b, counts)) / max(1e-12, 1.0 - b)
        cw = 1.0 / np.maximum(eff, 1e-12)
        cw = cw / cw.sum() * num_classes
        w = cw[y]
    elif method == "fed_ldam":
        # LDAM with deferred reweighting. The margin is the published
        # C / n_c^{1/4}, rescaled so the largest per-class margin equals
        # cfg.ldam_max_margin; the linear head here is not cosine-normalized,
        # so the published scale factor s=30 does not transfer and is omitted.
        m = 1.0 / np.power(counts, 0.25)
        m = m / m.max() * cfg.ldam_max_margin
        extra["ldam_margin"] = m
        if t >= int(cfg.drw_frac * cfg.num_rounds):
            w = class_normalized(np.ones(n), y)
        else:
            w = np.ones(n)
    elif method == "fed_la":
        # Menon et al. logit adjustment: add tau * log(prior) to the logits
        # during training, which moves the decision threshold rather than
        # reweighting the loss.
        pri = counts / counts.sum()
        extra["logit_offset"] = cfg.la_tau * np.log(np.maximum(pri, 1e-12))
        w = np.ones(n)
    elif method == "fed_gdro":
        # Sagawa et al. group DRO with the classes as groups.
        extra["gdro_lr"] = cfg.gdro_lr
        w = np.ones(n)
    elif method == "fed_overlap":
        # Li et al. overlap weights h(p) = 1 - p. The standard minimum-variance
        # answer to inverse-probability weighting: samples the detector was
        # almost certain to admit carry least, and no weight can blow up.
        w = np.maximum(1.0 - np.asarray(ph, float), 1e-6)
    elif method == "ipw_trimmed":
        # Crump et al. trimming: cap the inverse-probability weight at an
        # empirical quantile of its own distribution instead of at a fixed
        # constant, so the cap adapts to the buffer.
        om = 1.0 / np.maximum(ph, 1e-3)
        w = np.minimum(om, float(np.quantile(om, cfg.trim_q))) if n else om
    else:
        raise ValueError(method)
    return w, extra


def run_federated(store, cfg: SimConfig, seed: int) -> dict:
    assert cfg.method in FED_METHODS, cfg.method
    device = cfg.device
    nc = store.num_classes

    train_ids = store.ids_by_split("train")
    N_all = len(store._y)
    y_all = np.array([store.label(i) for i in range(N_all)])
    g_all = np.array([store.gain_db(i) for i in range(N_all)])
    r_all = np.array([store.range_m(i) for i in range(N_all)])
    y_tr = y_all[train_ids]
    gq = np.quantile(g_all[train_ids], [0.25, 0.5, 0.75])
    rbins = np.array([20.0, 35.0])

    dp = DP.with_(Pfa=cfg.p_fa, swerling=cfg.swerling)
    # probability that at least one of the tested cells in a candidate window
    # raises a false alarm
    p_fa_win = (1.0 - (1.0 - cfg.p_fa) ** cfg.fa_cells) if cfg.fa_cells else 0.0

    rng_part = np.random.default_rng([seed, 555])
    if cfg.partition == "sequence":
        parts = sequence_partition(store, train_ids)
    else:
        parts = dirichlet_partition(y_tr, train_ids, cfg.num_clients,
                                    cfg.dirichlet_alpha, rng_part)
    V = len(parts)
    m = min(cfg.clients_per_round, V)

    torch.manual_seed(seed)
    model = RadarCNNGN(in_ch=store.crop_shape[0], num_classes=nc,
                       width=cfg.width, dropout=cfg.dropout).to(device)
    n_params = sum(q.numel() for q in model.parameters() if q.requires_grad)

    test_ids = store.ids_by_split("test")
    Xte, Yte = store.batch([int(s) for s in test_ids])
    # The validation split is evaluated alongside the test split so that any
    # hyperparameter of a compared method can be selected without ever looking
    # at the test numbers. Evaluation runs the model in eval mode and draws no
    # random numbers, so adding it leaves every paired trace unchanged.
    val_ids = store.ids_by_split("val")
    Xva, Yva = store.batch([int(s) for s in val_ids])
    Yva_np = Yva.numpy()
    Yte_np = Yte.numpy()
    pd_te_ref = detection_probability_eta(1.0, g_all[test_ids], dp)

    streams = [EpochStream(parts[k], seed, k) for k in range(V)]
    buffers = [BufferW(cfg.buffer_cap) for _ in range(V)]
    cbias = np.asarray(cfg.class_bias_db, float)
    u_fix = np.random.default_rng([seed, 7777]).random(N_all)
    seen_n = np.zeros(N_all)
    blind_set = np.zeros(N_all, bool)
    from scipy.special import ndtr, ndtri
    a_fix = ndtri(u_fix)
    p_gate = detection_probability_eta(cfg.eta0, g_all, dp)
    r_gate = np.asarray(cfg.rho_cls, float)[y_all] if cfg.rho_cls else np.full(N_all, max(cfg.rho, 0.0))
    ever = np.zeros(N_all, bool)
    assert cfg.schedule in ("uniform", "eligible_uniform"), cfg.schedule
    assert cfg.schedule == "uniform" or not cfg.fresh_only, "readiness is defined on the buffer"
    swap = np.arange(N_all)
    if cfg.id_swap:
        for k_, pk in enumerate(parts):
            pk = np.asarray(pk, int)
            swap[pk] = np.random.default_rng([seed, 8500, k_]).permutation(pk)
    g_gate = g_all.copy()   # under permutation the whole return statistic changes hands
    pmiss = np.ones(N_all)
    if cfg.permute:
        rp_ = np.random.default_rng([seed, 9999])
        groups = [np.asarray(q_, int) for q_ in parts] if cfg.permute == 'client' else [np.concatenate([np.asarray(q_, int) for q_ in parts])]
        for gr in groups:
            pm_ = rp_.permutation(gr)
            p_gate[gr], r_gate[gr], g_gate[gr] = p_gate[pm_], r_gate[pm_], g_gate[pm_]
    if cfg.blind_client:
        for k_ in range(V):
            pk = np.asarray(parts[k_], int)
            n_ = int((u_fix[pk] < detection_probability_eta(cfg.eta0, g_all[pk], dp)).sum())
            blind_set[np.random.default_rng([seed, 8888, k_]).permutation(pk)[:n_]] = True

    log = dict(config=asdict(cfg), seed=seed, V=V,
               f1=[], balacc=[], acc=[], recall=[], balce=[],
               admit_ratio=[], buf_occ=[], ess_ratio=[], w_max_seen=[],
               cand_class=np.zeros(nc), admit_class=np.zeros(nc),
               cand_gq=np.zeros(4), admit_gq=np.zeros(4),
               cand_rb=np.zeros(3), admit_rb=np.zeros(3),
               phat_abs_err=[], n_trained=[], skipped_clients=0,
               local_fit=[], n_params=n_params, fa_admitted=0,
               val_f1=[], val_balacc=[], rounds=[])

    for t in range(cfg.num_rounds):
        adm_t, cand_t = 0, 0
        fresh: dict[int, tuple] = {}
        for k in range(V):
            if len(parts[k]) == 0:
                continue
            cand = streams[k].take(cfg.cand_per_round)
            if len(cand) == 0:
                continue
            np.add.at(seen_n, cand, 1)
            g = g_all[cand]
            r = r_all[cand]
            yc = y_all[cand]
            rk = np.random.default_rng([seed, 1000 + t, k])
            eps = rk.normal(0.0, cfg.sigma_g_db, size=len(cand))
            bias = cfg.bias_db + cbias[yc]
            if cfg.mcar_p > 0.0:
                # Rate-matched control: admission keeps the same expected rate
                # but no longer depends on the class or the measured return,
                # so whatever damage survives is the cost of having fewer
                # samples rather than of having a selected sample.
                p_true = np.full(len(cand), cfg.mcar_p)
                p_hat = np.full(len(cand), cfg.mcar_p)
            else:
                p_true = detection_probability_eta(cfg.eta0, g, dp)
                p_hat = estimated_probability_eta(cfg.eta0, g, eps, bias, dp)
            if cfg.eta_het:
                eta_k = float(np.exp(np.random.default_rng([seed, 6000, t // 20, k]).uniform(-np.log(3), np.log(3))))
                p_true = detection_probability_eta(eta_k, g_gate[cand], dp)
                p_hat = estimated_probability_eta(eta_k, g, eps, bias, dp)
            u = rk.random(len(cand))
            if cfg.rho >= 0 or cfg.rho_cls:
                rc = r_gate[cand]
                u = ndtr(np.sqrt(rc) * a_fix[cand] + np.sqrt(1 - rc) * ndtri(u))
                p_true = p_gate[cand]
            if cfg.persist:
                u = u_fix[cand]
            det = blind_set[cand] if cfg.blind_client else u < p_true
            ever[cand[det]] = True
            np.multiply.at(pmiss, cand, 1.0 - p_true)
            # False-alarm branch: a window the detector fired on because of
            # clutter still enters the buffer, but the external teacher has no
            # true target to label, so the sample arrives with a label drawn at
            # random. Raising P_FA therefore buys samples and pays in labels.
            fa = (rk.random(len(cand)) < p_fa_win) & (~det) if p_fa_win > 0                 else np.zeros(len(cand), bool)
            yfa = np.full(len(cand), -1, dtype=np.int64)
            if fa.any():
                yfa[fa] = rk.integers(0, nc, size=int(fa.sum()))
            adm = det | fa
            mask = np.ones(len(cand), bool) if cfg.method in UNGATED else adm
            buffers[k].add(cand[mask], p_true[mask], p_hat[mask], yfa[mask])
            fresh[k] = (cand[mask], p_true[mask], p_hat[mask])
            log["fa_admitted"] += int(fa.sum())
            adm_t += int(det.sum())
            cand_t += len(cand)
            for c in range(nc):
                mc = yc == c
                log["cand_class"][c] += mc.sum()
                log["admit_class"][c] += det[mc].sum()
            qidx = np.digitize(g, gq)
            for q in range(4):
                mq = qidx == q
                log["cand_gq"][q] += mq.sum()
                log["admit_gq"][q] += det[mq].sum()
            bidx = np.digitize(r, rbins)
            for b in range(3):
                mb = bidx == b
                log["cand_rb"][b] += mb.sum()
                log["admit_rb"][b] += det[mb].sum()
            if det.any():
                log["phat_abs_err"].append(
                    float(np.abs(p_hat[det] - p_true[det]).mean()))

        rs = np.random.default_rng([seed, 900, t])
        participants = rs.choice(V, size=m, replace=False)
        invited = participants.tolist()
        elig = [k for k in range(V) if len(buffers[k]) >= cfg.min_local]
        if cfg.schedule == "eligible_uniform":
            participants = eligible_uniform(participants, elig, m, np.random.default_rng([seed, 950, t]))
        sent, steps = [], []

        states, counts, ess_l, wmax_l, ntr = [], [], [], [], []
        fit_l = []
        for k in participants:
            if cfg.fresh_only:
                ids, pt, ph = fresh.get(int(k), (np.array([], int),
                                                 np.array([]), np.array([])))
            else:
                buf = buffers[k]
                ids = np.array(buf.ids, dtype=int)
                pt, ph = buf.probs() if len(buf) else (np.array([]),
                                                       np.array([]))
                yfa_buf = buf.fa_labels() if len(buf) else np.array([], int)
            if cfg.fresh_only:
                yfa_buf = np.full(len(ids), -1, dtype=np.int64)
            if len(ids) < cfg.min_local:
                log["skipped_clients"] += 1
                continue
            if len(ids) > cfg.max_local:
                rt = np.random.default_rng([seed, 2000 + t, int(k)])
                sub = rt.choice(len(ids), size=cfg.max_local, replace=False)
                ids, pt, ph = ids[sub], pt[sub], ph[sub]
                yfa_buf = yfa_buf[sub]
            xb, yb = store.batch(swap[ids].tolist())
            if p_fa_win > 0.0 and (yfa_buf >= 0).any():
                yb = yb.clone()
                m_fa = yfa_buf >= 0
                yb[torch.from_numpy(m_fa)] = torch.from_numpy(
                    yfa_buf[m_fa]).to(yb.dtype)
            if cfg.buf_oracle:
                pt = 1.0 - (1.0 - pt) ** seen_n[ids]
                log.setdefault('pi_mean', []).append(float(pt.mean()))
            w, ex = method_weights(cfg.method, yb.numpy(), pt, ph, cfg, nc, t)
            st, fit = local_train_weighted(model, xb, yb, w, cfg.local_epochs,
                                           cfg.lr, cfg.batch_size, device,
                                           focal_gamma=ex["focal"],
                                           weight_decay=cfg.weight_decay,
                                           seed=seed + 131 * t + int(k),
                                           return_fit=True,
                                           logit_offset=ex["logit_offset"],
                                           ldam_margin=ex["ldam_margin"],
                                           gdro_lr=ex["gdro_lr"],
                                           num_classes=nc)
            fit_l.append(fit)
            states.append(st)
            counts.append(len(ids))
            wn = self_normalize(w)
            ess_l.append(effective_sample_size(wn) / len(wn))
            wmax_l.append(float(wn.max()))
            ntr.append(len(ids))
            sent.append(int(k))
            steps.append(cfg.local_epochs * -(-len(ids) // cfg.batch_size))

        if states:
            fedavg(model, states, counts)
        log["rounds"].append(dict(eligible=elig, invited=invited, granted=[int(k) for k in participants],
                                  sent=sent, n=list(ntr), sgd_steps=steps))

        pred, ce_c = per_class_ce(model, Xte, Yte, device)
        log["f1"].append(macro_f1(Yte_np, pred, nc))
        log["balacc"].append(balanced_accuracy(Yte_np, pred, nc))
        log["acc"].append(accuracy(Yte_np, pred))
        log["recall"].append(per_class_recall(Yte_np, pred, nc).tolist())
        log["balce"].append(float(np.mean(ce_c)))
        log["admit_ratio"].append(adm_t / max(1, cand_t))
        log["buf_occ"].append(float(np.mean([len(b) for b in buffers])))
        log["ess_ratio"].append(float(np.mean(ess_l)) if ess_l else np.nan)
        log["w_max_seen"].append(float(np.max(wmax_l)) if wmax_l else np.nan)
        log["n_trained"].append(int(np.sum(ntr)))
        log["local_fit"].append(float(np.mean(fit_l)) if fit_l else np.nan)
        pv = predict(model, Xva, device)
        log["val_f1"].append(macro_f1(Yva_np, pv, nc))
        log["val_balacc"].append(balanced_accuracy(Yva_np, pv, nc))

    T = cfg.tail_rounds
    pred, ce_c = per_class_ce(model, Xte, Yte, device)
    g_te = g_all[test_ids]
    r_te = r_all[test_ids]
    qi_te = np.digitize(g_te, gq)
    bi_te = np.digitize(r_te, rbins)
    strat_gain = [dict(n=int((qi_te == q).sum()),
                       balacc=balanced_accuracy(Yte_np[qi_te == q],
                                                pred[qi_te == q], nc)
                       if (qi_te == q).any() else float("nan"))
                  for q in range(4)]
    strat_range = [dict(n=int((bi_te == b).sum()),
                        balacc=balanced_accuracy(Yte_np[bi_te == b],
                                                 pred[bi_te == b], nc)
                        if (bi_te == b).any() else float("nan"))
                   for b in range(3)]
    rec_tail = np.mean(np.array(log["recall"][-T:]), axis=0)
    log["strat_gain"] = strat_gain
    log["strat_range"] = strat_range
    log["final"] = dict(
        f1=float(np.mean(log["f1"][-T:])),
        balacc=float(np.mean(log["balacc"][-T:])),
        acc=float(np.mean(log["acc"][-T:])),
        balce=float(np.mean(log["balce"][-T:])),
        recall=rec_tail.tolist(),
        min_recall=float(rec_tail.min()),
        aeff=float(np.mean(pd_te_ref * (pred == Yte_np))),
        admit_ratio=float(np.mean(log["admit_ratio"])),
        phat_mae=float(np.mean(log["phat_abs_err"]))
        if log["phat_abs_err"] else 0.0,
        ess_ratio=float(np.nanmean(log["ess_ratio"])),
        w_seen_max=float(np.nanmax(log["w_max_seen"]))
        if log["w_max_seen"] else 0.0,
        val_f1=float(np.mean(log["val_f1"][-T:])),
        val_balacc=float(np.mean(log["val_balacc"][-T:])),
    )
    for key in ("cand_class", "admit_class", "cand_gq", "admit_gq",
                "cand_rb", "admit_rb"):
        log[key] = log[key].tolist()
    with torch.no_grad():
        model.eval(); log['logits'] = {n_: model(x_.to(device)).cpu().numpy() for n_, x_ in (('val', Xva), ('test', Xte))}
    log['gate'] = dict(pmiss=pmiss, y=y_all, p=p_gate, r=r_gate, n=seen_n, ever=ever)
    return log


def run_centralized(store, seed: int, epochs: int = 40, lr: float = 0.02,
                    batch_size: int = 64, device: str = "cpu",
                    tail: int = 5, width: float = 1.0,
                    dropout: float = 0.2) -> dict:
    torch.manual_seed(seed)
    nc = store.num_classes
    model = RadarCNNGN(in_ch=store.crop_shape[0], num_classes=nc,
                       width=width, dropout=dropout).to(device)
    tr = store.ids_by_split("train")
    Xtr, Ytr = store.batch([int(s) for s in tr])
    te = store.ids_by_split("test")
    Xte, Yte = store.batch([int(s) for s in te])
    Yte_np = Yte.numpy()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                          weight_decay=1e-4)
    import torch.nn.functional as Fn
    f1s, bas, accs, recs = [], [], [], []
    n = Xtr.shape[0]
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for a in range(0, n, batch_size):
            idx = perm[a:a + batch_size]
            opt.zero_grad()
            loss = Fn.cross_entropy(model(Xtr[idx].to(device)),
                                    Ytr[idx].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        pred = predict(model, Xte, device)
        f1s.append(macro_f1(Yte_np, pred, nc))
        bas.append(balanced_accuracy(Yte_np, pred, nc))
        accs.append(accuracy(Yte_np, pred))
        recs.append(per_class_recall(Yte_np, pred, nc).tolist())
    rec_tail = np.mean(np.array(recs[-tail:]), axis=0)
    return dict(seed=seed, f1=f1s, balacc=bas, acc=accs, recall=recs,
                final=dict(f1=float(np.mean(f1s[-tail:])),
                           balacc=float(np.mean(bas[-tail:])),
                           acc=float(np.mean(accs[-tail:])),
                           recall=rec_tail.tolist(),
                           min_recall=float(rec_tail.min())))
