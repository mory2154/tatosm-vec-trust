"""Unit tests: run with  python -m pytest -q tests/"""
import sys, os
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scipy.optimize import milp, LinearConstraint, Bounds

from tatosm import Config, World, run, make_policies, SyntheticHighway
from tatosm.trust import Evidence, MFTAM, BetaReputation
from tatosm.sim import _lsa


def test_direct_trust_hand_computed():
    cfg = Config(n_windows=3, beta_decay=0.5, rho_fail=2.0)
    ev = Evidence(1, 1, 3)
    # window h=0 (most recent): 3 succ, 1 fail -> tau = 3/(3+2) = 0.6
    # window h=1: 1 succ, 0 fail -> tau = 1 ; window h=2: nothing
    ev.own_s[0, 0, 0], ev.own_f[0, 0, 0] = 3, 1
    ev.own_s[1, 0, 0] = 1
    dt, l, has = MFTAM(cfg)._direct(ev.own_s, ev.own_f)
    expect = (0.5 * 0.6 + 0.25 * 1.0) / (0.5 + 0.25)
    assert dt[0, 0] == pytest.approx(expect)
    assert l[0, 0] == 5


def test_indirect_trust_excludes_self_and_filters_liars():
    cfg = Config(n_windows=1, cred_kappa=4.0, alpha_theta=100.0)  # alpha ~ 0 -> G ~ IT
    ev = Evidence(4, 2, 1)
    # three honest recommenders see server 0 good and server 1 good,
    # one liar reports both bad
    for m in range(3):
        ev.rep_s[0, m, :] = 5
    ev.rep_f[0, 3, :] = 5
    G_cred = MFTAM(cfg).matrix(ev, np.array([0]))
    G_nocred = MFTAM(cfg, use_cred=False).matrix(ev, np.array([0]))
    # requester 0 excluded: remaining = 2 honest (1.0) + liar (0.0)
    assert G_nocred[0, 0] == pytest.approx(2 / 3, abs=1e-3)
    assert G_cred[0, 0] > 0.95  # liar's credibility exp(-4*1) is tiny


def test_beta_reputation_formula():
    cfg = Config(n_windows=1)
    ev = Evidence(1, 1, 1)
    ev.rep_s[0, 0, 0], ev.rep_f[0, 0, 0] = 8, 2
    assert BetaReputation(cfg).matrix(ev, np.array([0]))[0, 0] == pytest.approx(9 / 12)


def _milp_opt(C, cap, big):
    n, m = C.shape
    # variables x_ij (n*m) + u_i (n) unserved
    c = np.concatenate([C.ravel(), np.full(n, big)])
    A1 = np.zeros((n, n * m + n)); A2 = np.zeros((m, n * m + n))
    for i in range(n):
        A1[i, i * m:(i + 1) * m] = 1; A1[i, n * m + i] = 1
    for j in range(m):
        A2[j, j:n * m:m] = 1
    res = milp(c, constraints=[LinearConstraint(A1, 1, 1), LinearConstraint(A2, 0, cap)],
               integrality=np.ones_like(c), bounds=Bounds(0, 1))
    return res.fun


def test_lsa_matches_milp_on_random_instances():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n, m = rng.integers(1, 9), rng.integers(1, 7)
        C = rng.uniform(0, 3, (n, m))
        C[rng.random((n, m)) < 0.2] = 45.0  # some infeasible pairs
        cap = rng.integers(0, 4, m)
        big = 40.0
        out = _lsa(C, cap, np.arange(m), big)
        val = sum(C[i, j] if j >= 0 else big for i, j in enumerate(out))
        assert np.bincount(out[out >= 0], minlength=m).max(initial=0) <= cap.max()
        for j in range(m):
            assert (out == j).sum() <= cap[j]
        assert val == pytest.approx(_milp_opt(C, cap, big), abs=1e-6)


def test_reproducible_and_common_random_numbers():
    cfg = Config(n_slots=60, frac_blackhole=0.2, frac_onoff=0.2)
    def once():
        mob = SyntheticHighway(cfg, np.random.default_rng(3), cfg.n_requesters + cfg.n_servers)
        w = World(cfg, mob, 3)
        return [run(w, p, 3)["success_rate"] for p in make_policies(cfg, ["TATOSM", "Random"])]
    assert once() == once()
