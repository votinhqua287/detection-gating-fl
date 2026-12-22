"""
Main experiment grid.

Groups (priority order):
  G1 main comparison: 2x2 {CE, ClassAvg, IPW, DC-Fed} + Oracle + Unclipped
     at eta in {1/3, 1, 3}, 20 paired seeds; Fed-Full + Central 20 seeds.
  G2 eta sweep: 7 points x {CE, ClassAvg, DC-Fed, Oracle} x 10 seeds.
  G3 calibration bias: dcfed delta {-4,-2,+2,+4} x10; unclipped {-4,+4} x10;
     class-dependent bias x10.
  G4 clip sweep: dcfed w_max {2,5,20} x eta {1/3,1} x 10.
  G5 alpha sweep: {0.1,0.2,1,10,100} x {CE, ClassAvg, DC-Fed} x 5.
  G6 buffer: {64,128,512} x {CE, DC-Fed} x 5.
  G7 fresh-only: {CE, ClassAvg, DC-Fed, Oracle} x 10 (reference eta).
  G8 sequence-as-client: {CE, ClassAvg, DC-Fed, fed_full} x 10.
  G9 Fed-Full convergence: rounds {120,160} x 10.
  G10 alternative statistic (peak): {CE, ClassAvg, DC-Fed} x eta {1/3,1,3} x 10.
  G11 capacity: width {0.5,2,4} x 2x2 x eta {1/3,1} x 20 paired seeds.
  G12 regularization: weight_decay {1e-3,1e-2} and dropout {0.5} x 2x2
      x eta=1/3 x 20 paired seeds.
  G13 capacity x regularization: width 4 with weight_decay 1e-2 x 2x2
      x eta=1/3 x 20 paired seeds.
  G14 clip dose response at 20 paired seeds: dcfed w_max {2,5,20} and
      ipw_unclipped x eta {1/3,1}.
  G15A external-baseline hyperparameter selection on the validation split:
      each baseline's grid x 5 seeds at the reference eta.
  G19 corrected physics: linear-power guard-cell statistic + Swerling-1
      target, main comparison at 20 paired seeds.
  G20 one physics factor at a time (statistic alone, fluctuation alone).
  G21 P_FA sweep with the false-alarm branch.
  G18 rate-matched (MCAR) control: {CE, ClassAvg, DC-Fed, LA} at the mean
      admission rate of each eta, drawn independently of class and return.
  G17 controls: {ClassAvg, LA} on the ungated stream, and the
      baseline comparison under the sequence-as-client partition.
  G16 dense mechanism sweeps: dcfed w_max {1.5..30} x eta {1/3,1,3} and
      {dcfed, ClassAvg} x width {0.5..4} x eta {1/3,1,3}, 20 paired seeds.
  G15 external baselines at the selected hyperparameter: {CB, LDAM-DRW, LA,
      GroupDRO, Focal, Overlap, Trimmed-IPW} x eta {1/3,1,3} x 20 seeds.
  G23 capacity curve at forty paired seeds: the G16 width cells with seeds
      121-140, so the mechanism figure's capacity panel reads a shape rather
      than seed noise.

Run:  python scripts/run_main_grid.py [--workers N] [G1 G2 ...]
"""
from __future__ import annotations
import os, sys, json, time, hashlib, argparse

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from src.paths import crops
RAW = os.path.join(ROOT, 'results', 'grid', 'raw')
MAN = os.path.join(ROOT, 'results', 'grid', 'manifests')

S20 = list(range(101, 121))
S10 = list(range(101, 111))
S5 = list(range(101, 106))
S40X = list(range(121, 141))      # the second twenty seeds, G23 only
ETA_MAIN = [1 / 3, 1.0, 3.0]
ETA_SWEEP = [1 / 3, 8 / 15, 2 / 3, 1.0, 4 / 3, 2.0, 3.0]
M22 = ['fed_detected', 'fed_classbal', 'ipw_latent', 'dcfed']
MREF = M22 + ['oracle_ipw', 'ipw_unclipped']
MSWEEP = ['fed_detected', 'fed_classbal', 'dcfed', 'oracle_ipw']
# mean admission rate of each main operating condition, used by the
# rate-matched control in G18
MCAR_RATES = [0.1532, 0.4900, 0.8606]
# cells tested inside a candidate's own target window; a false alarm further
# away would not be associated with this target
FA_CELLS = 144
PHYS_METHODS = ['fed_detected', 'fed_classbal', 'ipw_latent', 'dcfed',
                'oracle_ipw', 'fed_la']
WIDTHS = [0.5, 2.0, 4.0]          # channel multipliers around the 1.0 default
ETA_CAP = [1 / 3, 1.0]            # severe gating first, then the reference

# External baselines. Each carries at most one hyperparameter, so the key needs
# only one generic slot for it; HP names that field per method and HP_DEFAULT
# gives the value that leaves the key unsuffixed.
BASELINES = ['fed_cb', 'fed_ldam', 'fed_la', 'fed_gdro', 'fed_focal',
             'fed_overlap', 'ipw_trimmed']
HP = {'fed_cb': 'cb_beta', 'fed_ldam': 'ldam_max_margin', 'fed_la': 'la_tau',
      'fed_gdro': 'gdro_lr', 'fed_focal': 'focal_gamma',
      'ipw_trimmed': 'trim_q'}
HP_DEFAULT = {'cb_beta': 0.999, 'ldam_max_margin': 0.5, 'la_tau': 1.0,
              'gdro_lr': 0.01, 'focal_gamma': 2.0, 'trim_q': 0.95}
HP_GRID = {'fed_cb': [0.99, 0.999, 0.9999],
           'fed_ldam': [0.3, 0.5, 0.7],
           'fed_la': [0.5, 1.0, 1.5],
           'fed_gdro': [0.003, 0.01, 0.03],
           'fed_focal': [1.0, 2.0, 3.0],
           'ipw_trimmed': [0.9, 0.95, 0.99]}
HPARAM_FILE = os.path.join(ROOT, 'results', 'grid', 'baseline_hparams.json')


def selected_hparams():
    """Hyperparameters chosen on the validation split by
    scripts/select_baseline_hparams.py. Falls back to the published defaults
    until that selection has been run, so the grid is never blocked."""
    if os.path.exists(HPARAM_FILE):
        with open(HPARAM_FILE) as fh:
            return json.load(fh)
    return {}


def code_version():
    h = hashlib.sha256()
    for f in ['src/sensing/inclusion.py', 'src/fl/dcfed.py', 'src/fl/sim.py',
              'src/models/radar_cnn_gn.py', 'src/data/carrada_dataset.py']:
        h.update(open(os.path.join(ROOT, f), 'rb').read())
    return h.hexdigest()[:12]


CODE_VERSION = code_version()


def key(cfg, seed):
    c = cfg
    cb = '_'.join(f'{x:g}' for x in c['class_bias_db'])
    # Suffixes appear only for non-default values, so every key written before
    # the capacity study still names the same file.
    suf = ''
    ml = c.get('min_local', 32)
    if ml != 32:
        suf += f'_m{ml}'
    if c.get('width', 1.0) != 1.0:
        suf += f"_W{c['width']:g}"
    if c.get('weight_decay', 1e-4) != 1e-4:
        suf += f"_L{c['weight_decay']:g}"
    if c.get('dropout', 0.2) != 0.2:
        suf += f"_D{c['dropout']:g}"
    if c.get('mcar_p', 0.0) > 0.0:
        suf += f"_M{c['mcar_p']:g}"
    if c.get('swerling', 0) != 0:
        suf += f"_S{c['swerling']}"
    if c.get('p_fa', 1e-4) != 1e-4:
        suf += f"_F{c['p_fa']:g}"
    if c.get('fa_cells', 0) != 0:
        suf += f"_C{c['fa_cells']}"
    hp = HP.get(c['method'])
    if hp is not None and c.get(hp, HP_DEFAULT[hp]) != HP_DEFAULT[hp]:
        suf += f"_h{c[hp]:g}"
    return (f"{c['method']}_s{seed}_st{c['stat']}_e{c['eta0']:.4g}"
            f"_a{c['dirichlet_alpha']:g}_b{c['buffer_cap']}_w{c['w_max']:g}"
            f"_d{c['bias_db']:g}_c{cb}"
            f"_p{c['partition'][:3]}_f{int(c['fresh_only'])}"
            f"_r{c['num_rounds']}{suf}")


def fed_job(seed, method, **kw):
    cfg = dict(method=method, num_clients=20, clients_per_round=8,
               num_rounds=80, cand_per_round=24, buffer_cap=256,
               eta0=1.0, dirichlet_alpha=0.5, partition='dirichlet',
               w_max=10.0, sigma_g_db=1.0, bias_db=0.0,
               class_bias_db=(0.0, 0.0, 0.0), fresh_only=False,
               stat='contrast')
    cfg.update(kw)
    return dict(kind='fed', key=key(cfg, seed), seed=seed, cfg=cfg)


def central_job(seed, stat='contrast'):
    return dict(kind='central', key=f'central_s{seed}_st{stat}', seed=seed,
                cfg=dict(stat=stat))


def build_jobs(which):
    jobs = []
    if 'G1' in which:
        for e in ETA_MAIN:
            for mth in MREF:
                for s in S20:
                    jobs.append(fed_job(s, mth, eta0=e))
        for s in S20:
            jobs.append(fed_job(s, 'fed_full'))
            jobs.append(central_job(s))
    if 'G2' in which:
        # 20 paired seeds at EVERY sweep point: the curve is then paired across
        # eta as well as across methods, so a change from one operating point
        # to the next is not confounded by a change of seed set.
        for e in ETA_SWEEP:
            for mth in MSWEEP:
                for s in S20:
                    jobs.append(fed_job(s, mth, eta0=e))
    if 'G3' in which:
        for d in [-4.0, -2.0, 2.0, 4.0]:
            for s in S10:
                jobs.append(fed_job(s, 'dcfed', bias_db=d))
        for d in [-4.0, 4.0]:
            for s in S10:
                jobs.append(fed_job(s, 'ipw_unclipped', bias_db=d))
        for s in S10:
            jobs.append(fed_job(s, 'dcfed', class_bias_db=(3.0, 3.0, -3.0)))
    if 'G4' in which:
        for w in [2.0, 5.0, 20.0]:
            for e in [1 / 3, 1.0]:
                for s in S10:
                    jobs.append(fed_job(s, 'dcfed', w_max=w, eta0=e))
    if 'G5' in which:
        for a in [0.1, 0.2, 1.0, 10.0, 100.0]:
            for mth in ['fed_detected', 'fed_classbal', 'dcfed']:
                for s in S5:
                    jobs.append(fed_job(s, mth, dirichlet_alpha=a))
    if 'G6' in which:
        for bc in [64, 128, 512]:
            for mth in ['fed_detected', 'dcfed']:
                for s in S5:
                    jobs.append(fed_job(s, mth, buffer_cap=bc))
    if 'G7' in which:
        for mth in ['fed_detected', 'fed_classbal', 'dcfed', 'oracle_ipw']:
            for s in S10:
                jobs.append(fed_job(s, mth, fresh_only=True))
        # matched pair at min_local=8: fresh-only never reaches the default
        # 32-sample minimum (24 candidates/round), so the estimator comparison
        # needs a training minimum both variants can satisfy.
        for mth in ['fed_detected', 'fed_classbal', 'dcfed', 'oracle_ipw']:
            for s in S10:
                jobs.append(fed_job(s, mth, fresh_only=True, min_local=8))
                jobs.append(fed_job(s, mth, min_local=8))
    if 'G8' in which:
        for mth in ['fed_detected', 'fed_classbal', 'dcfed', 'fed_full']:
            for s in S10:
                jobs.append(fed_job(s, mth, partition='sequence'))
    if 'G9' in which:
        for r in [120, 160]:
            for s in S10:
                jobs.append(fed_job(s, 'fed_full', num_rounds=r))
    if 'G10' in which:
        for e in ETA_MAIN:
            for mth in ['fed_detected', 'fed_classbal', 'dcfed']:
                for s in S10:
                    jobs.append(fed_job(s, mth, eta0=e, stat='peak'))
    if 'G11' in which:
        # Capacity sweep. Importance weighting stops changing the solution once
        # a network can drive its own training objective to zero error, because
        # every reweighting of a zero-error objective shares a minimiser. The
        # default network is one point on that axis; these are the others.
        # Width 1.0 is already covered at both eta by G1.
        for wd in WIDTHS:
            for e in ETA_CAP:
                for mth in M22:
                    for s in S20:
                        jobs.append(fed_job(s, mth, eta0=e, width=wd))
    if 'G12' in which:
        # Regularization sweep at the default width: stronger L2 or dropout
        # keeps the local objective away from interpolation, which is the
        # condition under which a weighted objective can still be steered.
        for l2 in [1e-3, 1e-2]:
            for mth in M22:
                for s in S20:
                    jobs.append(fed_job(s, mth, eta0=ETA_CAP[0],
                                        weight_decay=l2))
        for dr in [0.5]:
            for mth in M22:
                for s in S20:
                    jobs.append(fed_job(s, mth, eta0=ETA_CAP[0], dropout=dr))
    if 'G19' in which:
        # The physically corrected model: cell averaging in linear power with a
        # guard band, and a Rayleigh-fluctuating target. This is the main
        # comparison re-run under the detector a radar engineer would accept.
        for mth in PHYS_METHODS:
            for e in ETA_MAIN:
                for s_ in S20:
                    jobs.append(fed_job(s_, mth, eta0=e, stat='cfar',
                                        swerling=1))
        for s_ in S20:
            jobs.append(fed_job(s_, 'fed_full', stat='cfar', swerling=1))
    if 'G20' in which:
        # One factor at a time, so the two physics fixes can be separated.
        for mth in ['fed_detected', 'fed_classbal', 'dcfed']:
            for e in [1 / 3, 1.0]:
                for s_ in S20:
                    jobs.append(fed_job(s_, mth, eta0=e, stat='cfar'))
                    jobs.append(fed_job(s_, mth, eta0=e, swerling=1))
    if 'G21' in which:
        # Lowering the detection threshold is the response a radar engineer
        # controls, so it is evaluated as a third family beside reweighting
        # and threshold adjustment. Raising P_FA admits more targets and also
        # admits clutter the teacher cannot label, which the false-alarm
        # branch injects at the rate the window implies.
        for pfa in [1e-6, 1e-4, 1e-2]:
            for mth in ['fed_detected', 'fed_classbal', 'fed_la']:
                for s_ in S20:
                    jobs.append(fed_job(s_, mth, stat='cfar', swerling=1,
                                        p_fa=pfa, fa_cells=FA_CELLS))
    if 'G22' in which:
        # Volume-matched blind gate. The rate-matched control of G18 admits at
        # the informative gate's rate, but because the informative gate keeps
        # re-admitting the same strong returns into a duplicate-free buffer, a
        # blind gate at that rate reaches more distinct targets. This control
        # instead uses the blind rate whose buffer coverage matches the
        # informative gate (scripts/calibrate_volume_gate.py), so its
        # difference from informative gating is selection at equal volume.
        cal = os.path.join(ROOT, 'results', 'grid',
                           'volume_gate_calibration.json')
        # No single blind rate matches the informative gate on both buffer
        # coverage and buffer occupancy, so the two rates that match each one
        # bracket the volume-matched comparison. DC-Fed is omitted because a
        # constant admission probability makes it identical to Fed-ClassAvg.
        if os.path.exists(cal):
            c = json.load(open(cal))
            for p_star in (c['volume_matched_p'], c['occupancy_matched_p']):
                for mth in ['fed_detected', 'fed_classbal', 'fed_la']:
                    for s_ in S20:
                        jobs.append(fed_job(s_, mth, eta0=ETA_MAIN[0],
                                            mcar_p=p_star))
    if 'G18' in which:
        # Rate-matched control. Admission keeps the mean rate of each operating
        # condition but is drawn independently of class and of measured return,
        # so the difference from the informative-gating runs is the part of the
        # damage, and of each correction's gain, that selection actually causes
        # rather than the loss of training data.
        for e, pm in zip(ETA_MAIN, MCAR_RATES):
            for mth in ['fed_detected', 'fed_classbal', 'dcfed', 'fed_la']:
                for s_ in S20:
                    jobs.append(fed_job(s_, mth, eta0=e, mcar_p=pm))
    if 'G17' in which:
        # Controls. (i) The threshold and class corrections applied to
        # the UNGATED stream, which separates a gain that answers detection
        # gating from a gain the dataset's own class prior would have produced
        # anyway. (ii) The published-baseline comparison under the natural
        # sequence-as-client partition, where the class-average advantage of
        # the Dirichlet partition is known not to transfer.
        for mth in ['fed_full_ca', 'fed_full_la']:
            for s_ in S20:
                jobs.append(fed_job(s_, mth))
        for mth in ['fed_la', 'fed_cb', 'fed_ldam', 'fed_full_la']:
            for s_ in S20:
                jobs.append(fed_job(s_, mth, partition='sequence'))
        for mth in ['fed_detected', 'fed_classbal', 'dcfed', 'fed_full']:
            for s_ in S20:
                jobs.append(fed_job(s_, mth, partition='sequence'))
    if 'G16' in which:
        # Denser mechanism sweeps. The dose response and the capacity contrast
        # both carry mechanism claims, so they are swept finely enough that a
        # reader can see the shape rather than infer it from four points.
        for w in [1.5, 2.0, 3.0, 5.0, 7.0, 15.0, 20.0, 30.0]:
            for e in ETA_MAIN:
                for s_ in S20:
                    jobs.append(fed_job(s_, 'dcfed', w_max=w, eta0=e))
        for wd in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]:
            for mth in ['dcfed', 'fed_classbal']:
                for e in ETA_MAIN:
                    for s_ in S20:
                        jobs.append(fed_job(s_, mth, eta0=e, width=wd))
    if 'G23' in which:
        # The capacity contrast is read off a curve, and twenty paired seeds
        # leave sampling noise of the same size as the effect, so the same
        # cells as G16 are extended to forty paired seeds. Nothing else in the
        # grid moves to forty, because every other claim is a single contrast
        # with its own interval rather than a shape.
        for wd in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]:
            for mth in ['dcfed', 'fed_classbal']:
                for e in ETA_MAIN:
                    for s_ in S40X:
                        jobs.append(fed_job(s_, mth, eta0=e, width=wd))
    if 'G15A' in which:
        # Stage one: pick each baseline's hyperparameter on the VALIDATION
        # split, at the reference operating point and five seeds. Selecting on
        # validation keeps the test numbers untouched by tuning, which is the
        # comparison an external-baseline table requires.
        for mth, vals in HP_GRID.items():
            for v in vals:
                for s_ in S5:
                    jobs.append(fed_job(s_, mth, **{HP[mth]: v}))
    if 'G15' in which:
        # Stage two: the baselines as published, at the validation-selected
        # hyperparameter, on the three main operating points at twenty paired
        # seeds, so they sit in the same paired design as everything else.
        sel = selected_hparams()
        for mth in BASELINES:
            kw = {}
            hp = HP.get(mth)
            if hp is not None and mth in sel:
                kw[hp] = sel[mth]
            for e in ETA_MAIN:
                for s_ in S20:
                    jobs.append(fed_job(s_, mth, eta0=e, **kw))
    if 'G14' in which:
        # The clipping cap turned out to be the dose control of the whole
        # study: it sets how much of the inverse-probability tilt actually
        # reaches the loss, and the effective sample size falls monotonically
        # as it loosens. G4 measured it at ten seeds, which is not enough for
        # a curve that now carries the mechanism claim, so every cap is taken
        # to the same twenty paired seeds as the main conditions.
        for w in [2.0, 5.0, 20.0]:
            for e in [1 / 3, 1.0]:
                for s in S20:
                    jobs.append(fed_job(s, 'dcfed', w_max=w, eta0=e))
        for e in [1 / 3, 1.0]:
            for s in S20:
                jobs.append(fed_job(s, 'ipw_unclipped', eta0=e))
    if 'G13' in which:
        # Interaction: the regime where reweighting is reported to survive is
        # high capacity WITH strong regularization, not either alone.
        for mth in M22:
            for s in S20:
                jobs.append(fed_job(s, mth, eta0=ETA_CAP[0], width=4.0,
                                    weight_decay=1e-2))
    seen, out = set(), []
    for j in jobs:
        if j['key'] not in seen:
            seen.add(j['key'])
            out.append(j)
    return out


def is_complete(path):
    """A run counts as done only if its JSON parses and carries a 'final'
    block. An abrupt shutdown can leave a truncated file behind even though
    results are written atomically, so the resume path validates instead of
    merely checking existence."""
    if not os.path.exists(path):
        return False
    try:
        with open(path) as fh:
            return 'final' in json.load(fh)
    except Exception:
        return False


def sweep_corrupt(jobs):
    """Delete unreadable result files so their runs are re-queued."""
    removed = []
    for j in jobs:
        p = os.path.join(RAW, j['key'] + '.json')
        if os.path.exists(p) and not is_complete(p):
            os.remove(p)
            removed.append(j['key'])
    # Only stale temporaries are swept. A concurrently running grid writes
    # its results through a .tmp file in this same directory, so deleting
    # every .tmp unconditionally would destroy another process's in-flight
    # write.
    now = time.time()
    for f in os.listdir(RAW):
        if not f.endswith('.tmp'):
            continue
        p = os.path.join(RAW, f)
        try:
            if now - os.path.getmtime(p) < 3600:
                continue
            os.remove(p)
        except OSError:
            continue
        removed.append(f)
    return removed


def worker(job):
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    from src.data.carrada_dataset import CarradaSampleStore
    from src.fl.sim import SimConfig, run_federated, run_centralized
    out_path = os.path.join(RAW, job['key'] + '.json')
    if is_complete(out_path):
        return job['key'], 0.0, 'skip'
    t0 = time.time()
    store = CarradaSampleStore(
        crops(),
        stat=job['cfg'].get('stat', 'contrast'))
    if job['kind'] == 'central':
        log = run_centralized(store, job['seed'])
    else:
        cfg = dict(job['cfg'])
        cfg['class_bias_db'] = tuple(cfg['class_bias_db'])
        log = run_federated(store, SimConfig(**cfg), job['seed'])
    dt = time.time() - t0
    log['runtime_s'] = dt
    log['code_version'] = CODE_VERSION
    tmp = out_path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(log, fh)
    os.replace(tmp, out_path)
    with open(os.path.join(MAN, 'manifest.jsonl'), 'a') as fh:
        fh.write(json.dumps(dict(key=job['key'], kind=job['kind'],
                                 seed=job['seed'], cfg=job['cfg'],
                                 code_version=CODE_VERSION, runtime_s=dt,
                                 finished=time.strftime('%Y-%m-%d %H:%M:%S')))
                 + '\n')
    return job['key'], dt, 'done'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('groups', nargs='*', default=None)
    ap.add_argument('--workers', type=int, default=14)
    args = ap.parse_args()
    which = args.groups or ['G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8',
                            'G9', 'G10', 'G11', 'G12', 'G13', 'G14',
                            'G15A', 'G15', 'G16', 'G17', 'G18', 'G19', 'G20', 'G21', 'G22']
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(MAN, exist_ok=True)
    jobs = build_jobs(which)
    dropped = sweep_corrupt(jobs)
    if dropped:
        print(f'[grid] removed {len(dropped)} incomplete/corrupt file(s) '
              f'from an interrupted run: {dropped[:3]}...', flush=True)
    pending = [j for j in jobs
            if not is_complete(os.path.join(RAW, j['key'] + '.json'))]
    print(f'[grid] {len(jobs)} unique, {len(pending)} to do '
          f'(code {CODE_VERSION}, workers {args.workers})', flush=True)
    if not pending:
        return
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(args.workers) as pool:
        for i, (k, dt, st) in enumerate(pool.imap_unordered(worker, pending)):
            el = time.time() - t0
            eta = el / (i + 1) * (len(pending) - i - 1)
            print(f'[{i+1}/{len(pending)}] {st} {k} ({dt:.0f}s) '
                  f'elapsed {el/60:.1f}m eta {eta/60:.0f}m', flush=True)
    print(f'[grid] done in {(time.time()-t0)/60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
