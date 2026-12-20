"""Slotted VEC simulator with RSU brokers, malicious service vehicles and
pluggable (trust model, server-selection) policies.

Per slot t:
  1. vehicles move (mobility provider);
  2. each task vehicle generates a task with prob. p_task and attaches to the
     nearest RSU within range;
  3. each RSU (broker) builds the cost of every (task, server) pair:
        T_ij = k/r_ij + w/f_j + c k/r_ji           (delay)
        E_ij = P_tx k/r_ij + P_rx c k/r_ji + kappa w f_j^2   (energy)
        cost = beta T/Dmax + gamma E/E_ref + delta (1 - G_ij)
            + M 1[T_ij > Dmax  or  predicted V2V link break before T_ij]
     and the policy assigns tasks (each server j accepts at most `cores_j`
     tasks per slot);
  4. outcomes are drawn: an attacking server drops the task; an honest one
     fails with prob. p_honest_fail; otherwise the task succeeds iff the
     realised delay meets the deadline and the V2V link still exists;
  5. requesters report feedback to the broker (dishonest reporters lie);
     every `window` slots a new trust window starts.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import Config
from .trust import (Evidence, MFTAM, KongMFT, GlobalMFT, SubjectiveLogic, BetaReputation,
                    NoTrust)
from .twik import twik_select

INF = 1e9


# ------------------------------------------------------------------ channel
def rate(cfg, d):
    d = np.maximum(d, 1.0)
    snr = cfg.p_tx_v2v * cfg.g0 * d ** (-cfg.pathloss_exp) / cfg.noise
    return cfg.bandwidth * np.log2(1.0 + snr)


def link_ok(cfg, p_i, v_i, p_j, v_j, T):
    """V2V link still within range after T seconds (constant velocity)."""
    d_T = np.linalg.norm((p_i + v_i * T[..., None]) - (p_j + v_j * T[..., None]), axis=-1)
    return d_T <= cfg.v2v_range


# ------------------------------------------------------------------ policies
class Policy:
    """A policy = a trust model + a selection rule."""

    def __init__(self, name, trust, selector, **kw):
        self.name, self.trust, self.selector, self.kw = name, trust, selector, kw
        self.ucb_n = None


def make_policies(cfg, names=None):
    P = {
        # proposed
        "TATOSM": Policy("TATOSM", MFTAM(cfg), "twik", mobility=True),
        # ablations
        "TATOSM w/o TWIK": Policy("TATOSM w/o TWIK", MFTAM(cfg), "assign"),
        "TATOSM w/o mobility": Policy("TATOSM w/o mobility", MFTAM(cfg), "twik", mobility=False),
        "TATOSM w/o credibility": Policy("TATOSM w/o credibility", MFTAM(cfg, use_cred=False), "twik", mobility=True),
        "TATOSM w/o decay": Policy("TATOSM w/o decay", MFTAM(cfg, use_decay=False), "twik", mobility=True),
        "TATOSM w/o asym. penalty": Policy("TATOSM w/o asym. penalty", MFTAM(cfg, use_asym=False), "twik", mobility=True),
        "TATOSM pair-credibility": Policy("TATOSM pair-credibility", MFTAM(cfg, cred_mode="pair"), "twik", mobility=True),
        "TATOSM constant fusion": Policy("TATOSM constant fusion", MFTAM(cfg, fusion="constant"), "twik", mobility=True),
        "TATOSM direct only": Policy("TATOSM direct only", MFTAM(cfg, fusion="direct"), "twik", mobility=True),
        "TATOSM indirect only": Policy("TATOSM indirect only", MFTAM(cfg, fusion="indirect"), "twik", mobility=True),
        # published trust models, same assignment solver
        "Kong TWK-means": Policy("Kong TWK-means", KongMFT(cfg), "twik", mobility=False, threshold=False),
        "Subjective logic": Policy("Subjective logic", SubjectiveLogic(cfg), "assign"),
        "Beta reputation": Policy("Beta reputation", BetaReputation(cfg), "assign"),
        # learning-based, trust-agnostic
        "UCB bandit": Policy("UCB bandit", NoTrust(cfg), "ucb"),
        # family of Wang et al. 2026 [33] (abstract-based): RSU global multi-feedback trust + trust-aware UCB
        "Trust-MAB [33]-style": Policy("Trust-MAB [33]-style", GlobalMFT(cfg), "ucb_trust"),
        "Global MFT [33]-style + exact assignment": Policy("Global MFT [33]-style + exact assignment", GlobalMFT(cfg), "assign"),
        # trust-agnostic heuristics
        "Min-cost (no trust)": Policy("Min-cost (no trust)", NoTrust(cfg), "assign"),
        "Nearest": Policy("Nearest", NoTrust(cfg), "nearest"),
        "Max-CPU": Policy("Max-CPU", NoTrust(cfg), "maxcpu"),
        "Trust threshold": Policy("Trust threshold", MFTAM(cfg), "trust_random"),
        "Random": Policy("Random", NoTrust(cfg), "random"),
    }
    if names is None:
        return list(P.values())
    return [P[n] for n in names]


# ------------------------------------------------------------------ world
class World:
    """Static per-run draws shared by all policies (common random numbers)."""

    def __init__(self, cfg: Config, mobility, seed):
        rng = np.random.default_rng(seed)
        self.cfg, self.mob = cfg, mobility
        N = mobility.n_vehicles
        nk = min(cfg.n_requesters, int(N * cfg.n_requesters / (cfg.n_requesters + cfg.n_servers)))
        ne = min(cfg.n_servers, N - nk)
        perm = rng.permutation(N)
        self.req_ids, self.srv_ids = perm[:nk], perm[nk:nk + ne]
        self.nk, self.ne = nk, ne
        self.f = rng.uniform(cfg.f_min, cfg.f_max, ne)
        self.cores = rng.integers(cfg.cores_min, cfg.cores_max + 1, ne)
        # adversary roles
        roles = np.zeros(ne, int)  # 0 honest, 1 black-hole, 2 on-off, 3 grey-hole
        order = rng.permutation(ne)
        n_bh, n_oo = int(round(cfg.frac_blackhole * ne)), int(round(cfg.frac_onoff * ne))
        n_gh = int(round(cfg.frac_greyhole * ne))
        roles[order[:n_bh]] = 1
        roles[order[n_bh:n_bh + n_oo]] = 2
        roles[order[n_bh + n_oo:n_bh + n_oo + n_gh]] = 3
        self.roles = roles
        self.onoff_phase = rng.integers(0, cfg.onoff_on + cfg.onoff_off, ne)
        self.dishonest = rng.random(nk) < cfg.frac_badmouth
        T = cfg.n_slots
        # pre-drawn randomness (identical for every policy)
        self.gen = rng.random((T, nk)) < cfg.p_task
        self.data = rng.uniform(cfg.data_min, cfg.data_max, (T, nk))
        self.cyc = rng.uniform(cfg.cycles_min, cfg.cycles_max, (T, nk))
        self.dl = rng.uniform(cfg.deadline_min, cfg.deadline_max, (T, nk))
        self.u_drop = rng.random((T, nk))
        self.u_fail = rng.random((T, nk))
        self.u_lie = rng.random((T, nk))
        # standard-normal errors on reported positions / velocities (scaled in run)
        self.z_pos = rng.standard_normal((T, N, 2))
        self.z_vel = rng.standard_normal((T, N, 2))
        self.target = rng.random(ne) < cfg.target_frac      # servers colluders lie about
        self.rsu = mobility.rsu_positions()

    def attacking(self, t):
        """[ne] bool: server j behaves maliciously in slot t."""
        c = self.cfg
        r = self.roles
        period = c.onoff_on + c.onoff_off
        off = ((t + self.onoff_phase) % period) >= c.onoff_on
        return (r == 1) | ((r == 2) & off) | (r == 3)

    def drop_prob(self):
        c = self.cfg
        return np.where(self.roles == 3, c.p_grey, c.blackhole_drop)

    @property
    def malicious(self):
        return self.roles > 0


# ------------------------------------------------------------------ run
def run(world: World, policy: Policy, seed=0, record_series=False, record_calib=False):
    cfg, mob = world.cfg, world.mob
    rng = np.random.default_rng(10_000 + seed)
    ev = Evidence(world.nk, world.ne, cfg.n_windows, own_from_reports=cfg.direct_from_reports)
    nk, ne = world.nk, world.ne
    ucb_n = np.zeros(ne); ucb_r = np.zeros(ne)
    att_drop = world.drop_prob()
    policy.stats = dict(calls=0, reach=0, cand=0, time=0.0)

    M = dict(tasks=0, success=0, mal_fail=0, deadline_fail=0, unserved=0,
             honest_fail=0, delay_sum=0.0, energy_sum=0.0, cost_sum=0.0,
             to_malicious=0, tasks_hon=0, success_hon=0)
    series = []
    calib = []
    noisy = cfg.pos_noise > 0 or cfg.vel_noise > 0
    for t in range(cfg.n_slots):
        if t > 0 and t % cfg.window == 0:
            ev.roll()
        pos, vel, pres = mob.state(t)
        p_req, v_req = pos[world.req_ids], vel[world.req_ids]
        p_srv, v_srv = pos[world.srv_ids], vel[world.srv_ids]
        pres_req, pres_srv = pres[world.req_ids], pres[world.srv_ids]
        attacking = world.attacking(t)
        # requesters with a task, attached to nearest RSU in range
        d_rsu = np.linalg.norm(p_req[:, None, :] - world.rsu[None], axis=-1)
        rsu_of = d_rsu.argmin(1)
        in_cov = (d_rsu.min(1) <= cfg.rsu_range) & pres_req
        active = np.flatnonzero(world.gen[t] & in_cov)
        free = world.cores.copy() * pres_srv
        counted = t >= cfg.warmup_slots
        slot_succ = 0; slot_tasks = 0
        if len(active):
            # true geometry (outcomes) and reported geometry (decisions)
            D_true = np.linalg.norm(p_req[active][:, None] - p_srv[None], axis=-1)
            if noisy:
                ph = pos + cfg.pos_noise * world.z_pos[t]
                vh = vel + cfg.vel_noise * world.z_vel[t]
                ph_req, vh_req = ph[world.req_ids], vh[world.req_ids]
                ph_srv, vh_srv = ph[world.srv_ids], vh[world.srv_ids]
            else:
                ph_req, vh_req, ph_srv, vh_srv = p_req, v_req, p_srv, v_srv
            D = np.linalg.norm(ph_req[active][:, None] - ph_srv[None], axis=-1)  # reported
            k = world.data[t, active][:, None]
            w = world.cyc[t, active][:, None]
            dl = world.dl[t, active][:, None]
            r = rate(cfg, D)
            T = k / r + w / world.f[None] + cfg.result_ratio * k / r
            E = (cfg.p_tx_v2v * k / r + cfg.p_rx * cfg.result_ratio * k / r
                 + cfg.kappa * w * world.f[None] ** 2)
            inrange = (D <= cfg.v2v_range) & pres_srv[None]
            lok = link_ok(cfg, ph_req[active][:, None], vh_req[active][:, None],
                          ph_srv[None], vh_srv[None], T)
            if noisy:
                r_t = rate(cfg, D_true)
                T_true = k / r_t + w / world.f[None] + cfg.result_ratio * k / r_t
                E_true = (cfg.p_tx_v2v * k / r_t + cfg.p_rx * cfg.result_ratio * k / r_t
                          + cfg.kappa * w * world.f[None] ** 2)
                lok_t = link_ok(cfg, p_req[active][:, None], v_req[active][:, None],
                                p_srv[None], v_srv[None], T_true)
                feas_true = (T_true <= dl) & lok_t & (D_true <= cfg.v2v_range)
            else:
                T_true, E_true = T, E
            G = policy.trust.matrix(ev, active) if policy.trust.name != "none" \
                else np.ones((len(active), ne))
            feasible = (T <= dl) & lok
            if not noisy:
                feas_true = feasible
            cost = (cfg.w_delay * T / dl + cfg.w_energy * E / cfg.energy_ref
                    + cfg.w_fail * (1 - G) + cfg.big_m * (~feasible))
            cost = np.where(inrange, cost, INF)
            policy.score_cache = (policy.trust.server_score(ev)
                                  if policy.selector in ("twik", "trust_random", "ucb_trust") else None)
            assign = -np.ones(len(active), int)
            for rr in np.unique(rsu_of[active]):
                rows = np.flatnonzero(rsu_of[active] == rr)
                assign[rows] = _select(policy, cfg, rng, rows, cost, D, inrange,
                                       free, world, ev, p_srv, v_srv,
                                       world.rsu[rr], ucb_n, ucb_r, t)
            # outcomes
            for a, j in enumerate(assign):
                i = active[a]
                if counted:
                    M["tasks"] += 1
                    M["tasks_hon"] += int(not world.dishonest[i])
                slot_tasks += 1
                if j < 0:
                    if counted:
                        M["unserved"] += 1
                        M["cost_sum"] += cfg.w_delay + cfg.w_fail
                    continue
                mal_now = attacking[j] and world.u_drop[t, i] < att_drop[j]
                if mal_now:
                    ok, why = False, "mal"
                elif world.u_fail[t, i] < cfg.p_honest_fail:
                    ok, why = False, "honest"
                elif not feas_true[a, j]:
                    ok, why = False, "deadline"
                else:
                    ok, why = True, ""
                lie = bool(world.dishonest[i] and world.target[j]
                           and world.u_lie[t, i] < cfg.p_lie)
                ev.record(i, j, ok, lie, world.malicious[j])
                if record_calib and counted:
                    calib.append((1.0 - float(G[a, j]), int(ok), int(mal_now), int(world.malicious[j])))
                if policy.selector in ("ucb", "ucb_trust"):
                    rep = world.malicious[j] if lie else ok
                    ucb_n[j] += 1
                    ucb_r[j] += float(rep) - 0.5 * min(T_true[a, j] / dl[a, 0], 1.0)
                slot_succ += ok
                if counted:
                    M["to_malicious"] += int(world.malicious[j])
                    M["energy_sum"] += E_true[a, j]
                    M["cost_sum"] += (cfg.w_delay * min(T_true[a, j] / dl[a, 0], 1.0)
                                      + cfg.w_energy * E_true[a, j] / cfg.energy_ref
                                      + cfg.w_fail * (not ok))
                    if ok:
                        M["success"] += 1
                        M["success_hon"] += int(not world.dishonest[i])
                        M["delay_sum"] += T_true[a, j]
                    elif why == "mal":
                        M["mal_fail"] += 1
                    elif why == "deadline":
                        M["deadline_fail"] += 1
                    else:
                        M["honest_fail"] += 1
        if record_series:
            series.append((t, slot_succ, slot_tasks))
    out = _summarise(M)
    out["success_honest_req"] = M["success_hon"] / max(M["tasks_hon"], 1)
    # detection quality of the broker-level trust (where meaningful)
    if policy.trust.name != "none":
        s = policy.trust.server_score(ev)
        pred = s < cfg.trust_threshold
        truth = world.malicious
        tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum())
        fn = int((~pred & truth).sum())
        out["precision"] = tp / (tp + fp) if tp + fp else np.nan
        out["recall"] = tp / (tp + fn) if tp + fn else np.nan
        out["trust_honest"] = float(s[~truth].mean()) if (~truth).any() else np.nan
        out["trust_malicious"] = float(s[truth].mean()) if truth.any() else np.nan
    st = policy.stats
    if st["calls"]:
        out["cand_per_rsu"] = st["cand"] / st["calls"]
        out["reach_per_rsu"] = st["reach"] / st["calls"]
        out["select_ms_per_rsu"] = 1e3 * st["time"] / st["calls"]
    if record_series:
        out["series"] = series
    if record_calib:
        out["calib"] = np.array(calib)
    return out


def _summarise(M):
    n = max(M["tasks"], 1)
    return dict(
        tasks=M["tasks"],
        success_rate=M["success"] / n,
        malicious_failure_rate=M["mal_fail"] / n,
        deadline_failure_rate=M["deadline_fail"] / n,
        unserved_rate=M["unserved"] / n,
        honest_failure_rate=M["honest_fail"] / n,
        avg_delay=M["delay_sum"] / max(M["success"], 1),
        avg_energy=M["energy_sum"] / max(n - M["unserved"], 1),
        avg_cost=M["cost_sum"] / n,
        malicious_selection_rate=M["to_malicious"] / max(n - M["unserved"], 1),
    )


# ------------------------------------------------------------------ selectors
def _features(cfg, world, ev, policy, cand, p_srv, v_srv, rsu_pos, mobility):
    f = world.f[cand]
    trust = policy.score_cache[cand]
    cpu = (f - cfg.f_min) / (cfg.f_max - cfg.f_min)
    if mobility:
        dist = np.clip(np.linalg.norm(p_srv[cand] - rsu_pos, axis=1) / (cfg.rsu_range + cfg.v2v_range), 0, 1)
        vmean = v_srv[cand].mean(0)
        rel = np.clip(np.linalg.norm(v_srv[cand] - vmean, axis=1) / 30.0, 0, 1)
        X = np.stack([dist, rel, cpu, trust], 1)
        sign = np.array([-1, -1, 1, 1])
        w = np.array([cfg.w_pos, cfg.w_speed, cfg.w_cpu, cfg.w_trust])
    else:
        X = np.stack([cpu, trust], 1)
        sign = np.array([1, 1])
        w = np.array([cfg.w_cpu, cfg.w_trust])
    return X, sign, w, trust


def _lsa(cost_rows, free_cols, col_ids, big):
    """Exact capacitated assignment: replicate each server column by its free
    capacity, add one 'unserved' column per task, and solve with the
    Jonker-Volgenant algorithm (scipy.optimize.linear_sum_assignment)."""
    n = cost_rows.shape[0]
    rep = np.repeat(np.arange(len(col_ids)), free_cols)
    C = cost_rows[:, rep] if len(rep) else np.zeros((n, 0))
    C = np.concatenate([C, np.full((n, n), big)], 1)
    r, c = linear_sum_assignment(C)
    out = -np.ones(n, int)
    for ri, ci in zip(r, c):
        if ci < len(rep) and C[ri, ci] < INF / 2:
            out[ri] = col_ids[rep[ci]]
    return out


def _select(policy, cfg, rng, rows, cost, D, inrange, free, world, ev,
            p_srv, v_srv, rsu_pos, ucb_n, ucb_r, t):
    sel = policy.selector
    n = len(rows)
    out = -np.ones(n, int)
    reach = inrange[rows].any(0) & (free > 0)
    cand = np.flatnonzero(reach)
    if len(cand) == 0:
        return out
    unserved_cost = 0.9 * cfg.big_m
    if sel in ("assign", "twik"):
        import time as _time
        _t0 = _time.perf_counter()
        n_reach = len(cand)
        if sel == "twik":
            X, sign, w, trust = _features(cfg, world, ev, policy, cand, p_srv,
                                          v_srv, rsu_pos, policy.kw.get("mobility", True))
            m = twik_select(X, sign, w, trust, free[cand], n, cfg, rng,
                            threshold=policy.kw.get("threshold", True),
                            reach=inrange[np.ix_(rows, cand)])
            rest = cand[~m]
            cand = cand[m]
        if len(cand):
            out = _lsa(cost[np.ix_(rows, cand)], free[cand], cand, unserved_cost)
            for j in out[out >= 0]:
                free[j] -= 1
        if sel == "twik":
            # fallback: tasks left without a server in D are assigned, by the
            # same cost (which includes the 1-G risk term), to the remaining
            # reachable servers, including those excluded by clustering.
            left = np.flatnonzero(out < 0)
            rest = rest[free[rest] > 0] if len(rest) else rest
            if len(left) and len(rest):
                sub = _lsa(cost[np.ix_(rows[left], rest)], free[rest], rest, unserved_cost)
                out[left] = sub
                for j in sub[sub >= 0]:
                    free[j] -= 1
        st = policy.stats
        st["calls"] += 1; st["reach"] += n_reach; st["cand"] += len(cand)
        st["time"] += _time.perf_counter() - _t0
        return out
    # greedy / sequential selectors (tasks in arrival order)
    trust = policy.score_cache if sel == "trust_random" else None
    trust_g = policy.score_cache if sel == "ucb_trust" else None
    for a, row in enumerate(rows):
        ok = np.flatnonzero(inrange[row] & (free > 0))
        if sel == "trust_random":
            ok = ok[trust[ok] >= cfg.trust_threshold]
        if len(ok) == 0:
            continue
        if sel in ("random", "trust_random"):
            j = rng.choice(ok)
        elif sel == "nearest":
            j = ok[np.argmin(D[row, ok])]
        elif sel == "maxcpu":
            j = ok[np.argmax(world.f[ok])]
        elif sel == "ucb":
            tot = max(ucb_n.sum(), 1.0)
            mean = np.where(ucb_n[ok] > 0, ucb_r[ok] / np.maximum(ucb_n[ok], 1), 1.0)
            bonus = np.sqrt(2 * np.log(tot + 1) / np.maximum(ucb_n[ok], 1e-9))
            idx = np.where(ucb_n[ok] > 0, mean + 0.5 * bonus, np.inf)
            j = ok[np.argmax(idx)]
        elif sel == "ucb_trust":
            # trust-aware UCB: index = w * global trust + (1 - w) * empirical
            # reward + exploration bonus; servers below the trust threshold
            # are excluded once they have been tried.
            feas = cost[row, ok] < cfg.big_m          # deadline/link-feasible arms only
            if feas.any():
                ok = ok[feas]
            tot = max(ucb_n.sum(), 1.0)
            g = trust_g[ok]
            keep = (g >= cfg.trust_threshold) | (ucb_n[ok] == 0)
            if keep.any():
                ok = ok[keep]; g = g[keep]
            mean = np.where(ucb_n[ok] > 0, ucb_r[ok] / np.maximum(ucb_n[ok], 1), 1.0)
            bonus = np.sqrt(2 * np.log(tot + 1) / np.maximum(ucb_n[ok], 1e-9))
            idx = np.where(ucb_n[ok] > 0, 0.5 * g + 0.5 * mean + 0.5 * bonus, np.inf)
            j = ok[np.argmax(idx)]
        else:
            raise ValueError(sel)
        out[a] = j
        free[j] -= 1
    return out
