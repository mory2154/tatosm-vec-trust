"""Evidence store and trust models.

The ``Evidence`` object keeps, for the last H trust windows, the number of
successful / failed interactions between every task vehicle i (V^k) and every
service vehicle j (V^e):

  own_s[h,i,j], own_f[h,i,j]  -- what vehicle i actually observed
  rep_s[h,i,j], rep_f[h,i,j]  -- what vehicle i *reported* to the RSU broker
                                 (differs from own_* only for dishonest
                                 recommenders: bad-mouthing / ballot-stuffing)

h = 0 is the current (most recent) window. Every trust model below reads
this store and returns a trust matrix  T[i_sub, j]  in [0, 1] for a subset
of requesters.

Models
------
MFTAM          proposed multi-feedback model (time decay, asymmetric failure
               weight, interaction-frequency x credibility weighted indirect
               trust, sigmoid fusion).
KongMFT        re-implementation of MFTM, Kong et al., IEEE IoT-J 9(15), 2022,
               Eqs. (1)-(7): direct trust with time attenuation rho^(t-dt),
               indirect trust weighted by interaction count l / sum l
               (Eq. 5), fixed fusion G = alpha DT + (1-alpha) IT with
               alpha > 0.5 (alpha not given in the paper: 0.7 here),
               no feedback filtering. The update rule (8)-(10) is not used.
SubjectiveLogic subjective-logic opinion (Josang): belief with negative
               evidence weighted more, uncertainty mass, Z-score outlier
               filtering of recommendations, fixed fusion. (Not a
               re-implementation of a specific paper.)
BetaReputation Beta Reputation System (Josang & Ismail 2002) with forgetting
               factor, evidence pooled over all reports.
NoTrust        constant trust 1 (trust-agnostic policies).
"""
from __future__ import annotations
import numpy as np


class Evidence:
    def __init__(self, n_req, n_srv, n_windows, own_from_reports=False):
        shape = (n_windows, n_req, n_srv)
        self.own_from_reports = own_from_reports
        self.own_s = np.zeros(shape); self.own_f = np.zeros(shape)
        self.rep_s = np.zeros(shape); self.rep_f = np.zeros(shape)
        self.H = n_windows

    def roll(self):
        """Start a new trust window (called every ``window`` slots)."""
        for a in (self.own_s, self.own_f, self.rep_s, self.rep_f):
            a[1:] = a[:-1].copy()
            a[0] = 0.0

    def record(self, i, j, success, lie, srv_malicious):
        """Record one interaction outcome.

        When ``lie`` is True the reporter colludes on this report: it reports
        failure for an honest server (bad-mouthing) and success for a
        malicious one (ballot-stuffing). The broker knows the number of
        interactions (it made the assignment); only the outcome is declared.
        """
        s = 1.0 if success else 0.0
        if lie:
            r = 1.0 if srv_malicious else 0.0
        else:
            r = s
        # own_*: the direct evidence used for requester i's own decisions.
        # By default the true outcome; with own_from_reports the broker only
        # has i's declared outcome, so a liar's direct trust is its lie.
        o = r if self.own_from_reports else s
        self.own_s[0, i, j] += o
        self.own_f[0, i, j] += 1 - o
        self.rep_s[0, i, j] += r
        self.rep_f[0, i, j] += 1 - r


def _decay_weights(H, beta):
    return beta ** np.arange(1, H + 1)  # phi(dt) = beta^dt, dt = 1..H


# --------------------------------------------------------------------------
class TrustModel:
    name = "base"

    def __init__(self, cfg):
        self.cfg = cfg

    def matrix(self, ev: Evidence, req_idx: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def server_score(self, ev: Evidence) -> np.ndarray:
        """Broker-level (RSU) trust in each server, used for detection."""
        n_req = ev.own_s.shape[1]
        return self.matrix(ev, np.arange(n_req)).mean(0)


class NoTrust(TrustModel):
    name = "none"

    def matrix(self, ev, req_idx):
        return np.ones((len(req_idx), ev.own_s.shape[2]))


class MFTAM(TrustModel):
    """Proposed Multi-Feedback Trust Aggregation Model.

    Direct trust (decayed, asymmetric):
        tau_h = s_h / (s_h + rho * f_h)
        DT_ij = sum_h phi(h) tau_h,ij 1[n_h,ij>0] / sum_h phi(h) 1[n_h,ij>0]
    Indirect trust (frequency x credibility weighted, self excluded):
        IT_ij = sum_{m!=i} l_mj C_m DTr_mj / sum_{m!=i} l_mj C_m
        C_m = exp(-kappa * mean_j |DTr_mj - med_j|)   (feedback filtering)
    Global trust:
        alpha_ij = 1 / (1 + exp(-lambda (l_ij - theta)))
        G_ij = alpha_ij DT_ij + (1 - alpha_ij) IT_ij
    Flags allow the ablations (no decay, no asymmetry, no credibility).
    """
    name = "mftam"

    def __init__(self, cfg, use_decay=True, use_asym=True, use_cred=True,
                 cred_mode="global", fusion="dynamic", fusion_const=0.7):
        super().__init__(cfg)
        self.use_decay, self.use_asym, self.use_cred = use_decay, use_asym, use_cred
        self.cred_mode = cred_mode      # "global" (per recommender) or "pair" (per recommender-server)
        self.fusion = fusion            # "dynamic", "constant", "direct", "indirect"
        self.fusion_const = fusion_const

    def _cred(self, dt_rep, has_rep):
        """Credibility weights, shape [m, s] (broadcast for the global mode)."""
        c = self.cfg
        if not self.use_cred:
            return np.ones_like(dt_rep)
        masked = np.where(has_rep, dt_rep, np.nan)
        with np.errstate(all="ignore"):
            med = np.nanmedian(masked, axis=0)
            dev = np.abs(masked - med[None, :])
        if self.cred_mode == "pair":
            return np.exp(-c.cred_kappa * np.nan_to_num(dev, nan=0.0))
        with np.errstate(all="ignore"):
            mdev = np.nanmean(dev, axis=1)
        return np.repeat(np.exp(-c.cred_kappa * np.nan_to_num(mdev, nan=0.0))[:, None], dt_rep.shape[1], 1)

    def _direct(self, s, f):
        c = self.cfg
        rho = c.rho_fail if self.use_asym else 1.0
        n = s + f
        tau = np.where(n > 0, s / np.maximum(s + rho * f, 1e-12), 0.0)
        phi = _decay_weights(s.shape[0], c.beta_decay if self.use_decay else 1.0)
        phi = phi[:, None, None] * (n > 0)
        den = phi.sum(0)
        dt = np.where(den > 0, (phi * tau).sum(0) / np.maximum(den, 1e-12), c.trust_init)
        return dt, n.sum(0), den > 0

    def matrix(self, ev, req_idx):
        c = self.cfg
        dt_own, l_own, has_own = self._direct(ev.own_s, ev.own_f)
        dt_rep, l_rep, has_rep = self._direct(ev.rep_s, ev.rep_f)
        w = l_rep * self._cred(dt_rep, has_rep)              # [m, s]
        num_all = (w * dt_rep).sum(0)
        den_all = w.sum(0)
        wi = w[req_idx]                                       # exclude self
        num = num_all[None, :] - wi * dt_rep[req_idx]
        den = den_all[None, :] - wi
        it = np.where(den > 1e-9, num / np.maximum(den, 1e-12), c.trust_init)
        d = dt_own[req_idx]
        if self.fusion == "direct":
            return d
        if self.fusion == "indirect":
            return it
        if self.fusion == "constant":
            alpha = np.where(l_own[req_idx] > 0, self.fusion_const, 0.0)
        else:
            l = l_own[req_idx]
            alpha = 1.0 / (1.0 + np.exp(-c.alpha_lambda * (l - c.alpha_theta)))
        return alpha * d + (1 - alpha) * it

    def server_score(self, ev):
        # broker view: credibility-weighted aggregate of reported direct trust
        c = self.cfg
        dt_rep, l_rep, has_rep = self._direct(ev.rep_s, ev.rep_f)
        w = l_rep * self._cred(dt_rep, has_rep)
        den = w.sum(0)
        return np.where(den > 0, (w * dt_rep).sum(0) / np.maximum(den, 1e-12), c.trust_init)


class GlobalMFT(TrustModel):
    """RSU-computed global multi-feedback trust with time decay, in the family
    of Wang et al. (IEEE TVT 2026, [33]), reconstructed from its abstract only.

    The RSU aggregates the (authenticated) reported feedback of all requesters
    on server s: time-decayed success ratio per requester, weighted by its
    number of interactions. No credibility filtering: signatures authenticate
    the origin of a report, not its truthfulness. The same global value is used
    for every requester (``global trust'').
    """
    name = "global_mft"

    def __init__(self, cfg, half_life_windows=2.0):
        super().__init__(cfg)
        self.beta = 0.5 ** (1.0 / half_life_windows)

    def server_score(self, ev):
        s, f = ev.rep_s, ev.rep_f
        n = s + f
        tau = np.where(n > 0, s / np.maximum(n, 1e-12), 0.0)
        phi = _decay_weights(s.shape[0], self.beta)[:, None, None] * (n > 0)
        den = phi.sum(0)
        dt = np.where(den > 0, (phi * tau).sum(0) / np.maximum(den, 1e-12), 0.5)
        l = n.sum(0)                                    # [m, s]
        tot = l.sum(0)
        return np.where(tot > 0, (l * dt).sum(0) / np.maximum(tot, 1e-12), self.cfg.trust_init)

    def matrix(self, ev, req_idx):
        return np.repeat(self.server_score(ev)[None, :], len(req_idx), axis=0)


class KongMFT(TrustModel):
    """Kong-style multi-feedback trust (no feedback filtering)."""
    name = "kong"

    def __init__(self, cfg, half_life_windows=2.0, w_dt=0.7, freq_power=1.0):
        super().__init__(cfg)
        self.beta = 0.5 ** (1.0 / half_life_windows)  # rho in phi = rho^(t - dt)
        self.w_dt = w_dt              # alpha in Eq. (7), > 0.5 per Kong 2022
        self.freq_power = freq_power  # 1.0 = Eq. (5) of Kong 2022

    def _direct(self, s, f):
        n = s + f
        tau = np.where(n > 0, s / np.maximum(n, 1e-12), 0.0)
        phi = _decay_weights(s.shape[0], self.beta)[:, None, None] * (n > 0)
        den = phi.sum(0)
        dt = np.where(den > 0, (phi * tau).sum(0) / np.maximum(den, 1e-12), 0.5)
        return dt, n.sum(0)

    def matrix(self, ev, req_idx):
        dt_own, l_own = self._direct(ev.own_s, ev.own_f)
        dt_rep, l_rep = self._direct(ev.rep_s, ev.rep_f)
        w = l_rep ** self.freq_power
        num = (w * dt_rep).sum(0)[None, :] - w[req_idx] * dt_rep[req_idx]
        den = w.sum(0)[None, :] - w[req_idx]
        rt = np.where(den > 1e-9, num / np.maximum(den, 1e-12), 0.5)
        dt = np.where(l_own[req_idx] > 0, dt_own[req_idx], rt)
        return self.w_dt * dt + (1 - self.w_dt) * rt


class SubjectiveLogic(TrustModel):
    """Subjective-logic opinion model with Z-score filtering of recommendations."""
    name = "subjlogic"

    def __init__(self, cfg, eta=1.0, zeta=2.0, W=2.0, base_rate=0.5,
                 decay=0.8, w_direct=0.6, z_thr=2.0):
        super().__init__(cfg)
        self.eta, self.zeta, self.W, self.a = eta, zeta, W, base_rate
        self.decay, self.w_direct, self.z_thr = decay, w_direct, z_thr

    def _opinion(self, s, f):
        phi = self.decay ** np.arange(s.shape[0])
        a = (phi[:, None, None] * s).sum(0)
        b = (phi[:, None, None] * f).sum(0)
        u = self.W / (self.W + a + b)
        belief = (1 - u) * self.eta * a / np.maximum(self.eta * a + self.zeta * b, 1e-12)
        return belief + self.a * u, (a + b) > 0

    def matrix(self, ev, req_idx):
        e_own, _ = self._opinion(ev.own_s, ev.own_f)
        e_rep, has = self._opinion(ev.rep_s, ev.rep_f)
        masked = np.where(has, e_rep, np.nan)
        with np.errstate(all="ignore"):
            mu = np.nanmean(masked, 0); sd = np.nanstd(masked, 0)
            z = np.abs(masked - mu) / np.where(sd > 1e-9, sd, np.inf)
        keep = has & (np.nan_to_num(z, nan=0.0) <= self.z_thr)
        k = keep.astype(float)
        num = (k * e_rep).sum(0)[None, :] - k[req_idx] * e_rep[req_idx]
        den = k.sum(0)[None, :] - k[req_idx]
        rec = np.where(den > 0, num / np.maximum(den, 1e-12), self.a)
        return self.w_direct * e_own[req_idx] + (1 - self.w_direct) * rec


class BetaReputation(TrustModel):
    """Beta Reputation System with forgetting; pooled reported evidence."""
    name = "brs"

    def __init__(self, cfg, forget=0.8):
        super().__init__(cfg)
        self.forget = forget

    def matrix(self, ev, req_idx):
        phi = self.forget ** np.arange(ev.H)
        r = (phi[:, None] * ev.rep_s.sum(1)).sum(0)
        s = (phi[:, None] * ev.rep_f.sum(1)).sum(0)
        e = (r + 1) / (r + s + 2)
        return np.repeat(e[None, :], len(req_idx), 0)
