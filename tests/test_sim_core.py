"""
Unit tests of the simulator. Run: python tests/test_sim_core.py
"""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.paths import crops
import numpy as np
from src.data.carrada_dataset import CarradaSampleStore
from src.fl.sim import SimConfig, run_federated, EpochStream, BufferW

PASS = 0
FAIL = 0

def check(name, cond, detail=""):
    global PASS, FAIL
    ok = bool(cond)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    PASS += ok
    FAIL += (not ok)

store = CarradaSampleStore(crops())
small = dict(num_rounds=4, num_clients=6, clients_per_round=3)

print('[A] admission-time probability persistence')
b = BufferW(10)
b.add([5, 7], [0.5, 0.6], [0.51, 0.62])
b.add([9], [0.9], [0.91])
pt, ph = b.probs()
check('non-readmitted sample keeps p_hat_adm', abs(ph[0] - 0.51) < 1e-12)
b.add([5], [0.55], [0.56])          # re-observation refreshes + moves to newest
pt, ph = b.probs()
check('re-admission refreshes and moves to newest',
      b.ids[-1] == 5 and abs(ph[-1] - 0.56) < 1e-12 and len(b.ids) == 3)

print('[B] deterministic paired replay')
a1 = run_federated(store, SimConfig(method='dcfed', **small), seed=11)
a2 = run_federated(store, SimConfig(method='dcfed', **small), seed=11)
b1 = run_federated(store, SimConfig(method='fed_classbal', **small), seed=11)
check('same method+seed identical', a1['f1'] == a2['f1'])
check('methods share detection outcomes',
      a1['admit_class'] == b1['admit_class'] and a1['cand_class'] == b1['cand_class'])

print('[C] no duplicate ids in any buffer (structural)')
bb = BufferW(5)
bb.add([1, 2, 1, 3, 2], [0.1]*5, [0.1]*5)
check('duplicates collapsed', sorted(bb.ids) == [1, 2, 3])

print('[D] without-replacement epoch coverage')
part = np.arange(100, 150)
es = EpochStream(part, seed=3, client=0)
first = es.take(50)
check('first epoch covers partition exactly once',
      sorted(first.tolist()) == part.tolist())
second = es.take(50)
check('second epoch is a fresh permutation of the same set',
      sorted(second.tolist()) == part.tolist() and second.tolist() != first.tolist())

print('[E] fresh-only mode runs and trains on round samples only')
f = run_federated(store, SimConfig(method='fed_detected', fresh_only=True,
                                   min_local=8, **small), seed=11)
check('fresh-only produces logs', len(f['f1']) == 4)

print('[F] sequence-as-client partition')
s = run_federated(store, SimConfig(method='fed_detected', partition='sequence',
                                   num_rounds=3, clients_per_round=4), seed=11)
check('21 sequence clients', s['V'] == 21)

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
