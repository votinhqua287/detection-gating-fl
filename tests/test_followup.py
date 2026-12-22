"""Tests of the supplementary schedule and controls. Run: python tests/test_followup.py
Uses random tensors only (no dataset), so the scores it produces are meaningless."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch
from src.data.sample_store import SampleStore
from src.fl.sim import SimConfig, run_federated, eligible_uniform, dirichlet_partition

torch.set_num_threads(1)


class Toy(SampleStore):
    num_classes, crop_shape = 3, (1, 8, 8)

    def __init__(self, n=2400):
        r = np.random.default_rng(1)
        self._y, self._g = r.choice(3, n, p=[.4, .35, .25]), r.normal(0, 6, n)
        self._x = torch.tensor(r.normal(self._y[:, None, None, None], 1.0, (n, 1, 8, 8)), dtype=torch.float32)
        self._sp = np.array(["train"] * (n - 200) + ["val"] * 100 + ["test"] * 100)

    def label(self, i): return int(self._y[i])
    def range_m(self, i): return 25.0
    def gain_db(self, i): return float(self._g[i])
    def tensor(self, i): return self._x[i]
    def ids_by_split(self, s): return np.where(self._sp == s)[0]
    def batch(self, ids): return self._x[ids], torch.tensor(self._y[ids], dtype=torch.long)


def test_grants():
    for trial in range(200):
        r = np.random.default_rng(trial)
        inv = r.choice(20, 8, replace=False)
        for n in (0, 1, 7, 8, 9, 20):
            el = r.choice(20, n, replace=False)
            g = eligible_uniform(inv, el, 8, np.random.default_rng([trial, 950, n]))
            assert len(g) == min(8, n) == len(set(g.tolist())) and set(g.tolist()) <= set(el.tolist())
            kept = [k for k in inv if k in set(el.tolist())]
            assert g[:len(kept)].tolist() == kept
            if n == 20:
                assert g.tolist() == inv.tolist()


def test_grants_uniform():
    el, hits, n = [1, 2, 3, 5, 8, 9, 11, 12, 15, 17, 19], np.zeros(20), 20000
    for i in range(n):
        inv = np.random.default_rng([i, 900]).choice(20, 8, replace=False)
        hits[eligible_uniform(inv, el, 8, np.random.default_rng([i, 950]))] += 1
    assert abs(hits[el] / n - 8 / 11).max() < 4 * np.sqrt(8 / 11 * 3 / 11 / n), hits / n


def sim(**kw):
    return run_federated(Toy(), SimConfig(**{"num_rounds": 10, "cand_per_round": 24, "eta0": 0.5, "method": "fed_detected", **kw}), 7)


BASE = sim()
# the fixture must contain short vehicles, senders and spare slots, otherwise the tests below check nothing
assert any(0 < len(q["sent"]) < 8 < len(q["eligible"]) < 20 for q in BASE["rounds"]), "fixture is vacuous"


def test_schedules_share_everything_before_selection():
    new = sim(schedule="eligible_uniform")
    assert new["buf_occ"] == BASE["buf_occ"] and new["admit_ratio"] == BASE["admit_ratio"]
    assert np.array_equal(new["gate"]["ever"], BASE["gate"]["ever"])
    for a, b in zip(BASE["rounds"], new["rounds"]):
        assert a["eligible"] == b["eligible"] and a["invited"] == b["invited"]
        assert len(b["sent"]) == min(8, len(b["eligible"])) >= len(a["sent"])
        assert a["sent"] == [k for k in a["invited"] if k in a["eligible"]]
    assert sum(new["n_trained"]) > sum(BASE["n_trained"]) and new["f1"] != BASE["f1"]
    for r in (BASE, new):
        assert [sum(q["n"]) for q in r["rounds"]] == r["n_trained"]
    assert BASE["skipped_clients"] == sum(8 - len(q["sent"]) for q in BASE["rounds"])


def test_empty_round_keeps_model():
    lead = next(t for t, q in enumerate(BASE["rounds"]) if q["sent"])
    assert lead >= 1 and len({tuple(x) for x in BASE["recall"][:lead]}) == 1
    assert BASE["recall"][lead] != BASE["recall"][0] or BASE["balce"][lead] != BASE["balce"][0]
    assert len(set(BASE["balce"][:lead])) == 1


def test_all_ready_reproduces_blind_schedule():
    a, b = sim(min_local=0), sim(min_local=0, schedule="eligible_uniform")
    assert a["f1"] == b["f1"] and a["n_trained"] == b["n_trained"]


def test_trace_matched_control():
    c = sim(id_swap=True)
    assert c["rounds"] == BASE["rounds"] and c["buf_occ"] == BASE["buf_occ"]
    assert np.array_equal(c["gate"]["ever"], BASE["gate"]["ever"]) and c["f1"] != BASE["f1"]


def test_fleet_permutation_reaches_the_gate():
    s = Toy(); tr = s.ids_by_split("train")
    p0, p1 = BASE["gate"]["p"], sim(permute="fleet", rho=0.0)["gate"]
    assert np.array_equal(np.sort(p0[tr]), np.sort(p1["p"][tr])) and (p0[tr] != p1["p"][tr]).mean() > .9
    hit = p1["n"] > 0
    lo, hi = np.quantile(p1["p"][hit], [.3, .7])
    assert p1["ever"][hit & (p1["p"] >= hi)].mean() > p1["ever"][hit & (p1["p"] <= lo)].mean() + .2
    a = sim(rho=0.0)
    assert np.array_equal(a["gate"]["ever"], BASE["gate"]["ever"]) and a["f1"] == BASE["f1"]


def test_weights_and_repeat():
    for q in BASE["rounds"]:
        if q["sent"]:
            assert abs((np.array(q["n"]) / sum(q["n"])).sum() - 1) < 1e-12
        assert q["sgd_steps"] == [2 * int(np.ceil(n / 32)) for n in q["n"]]
    assert sim()["f1"] == BASE["f1"]


if __name__ == "__main__":
    T = [(k, f) for k, f in list(globals().items()) if k.startswith("test_")]
    for k, f in T:
        f(); print("ok", k)
    print(f"{len(T)} passed")
