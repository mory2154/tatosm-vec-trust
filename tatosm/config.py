"""Simulation parameters for TATOSM.

All values are in SI units unless stated. The defaults were chosen so that
communication and computation delays are of the same order of magnitude
(the original Table II had 10-17 MB tasks needing only 5e5-1e6 CPU cycles,
which makes computation negligible); see REVISION_NOTES.md.
"""
from dataclasses import dataclass, field, asdict


@dataclass
class Config:
    # ---------------- scenario ----------------
    road_length: float = 3000.0      # m (synthetic highway)
    n_lanes: int = 4
    lane_width: float = 4.0          # m
    n_rsu: int = 10
    rsu_range: float = 300.0         # m, V2I coverage radius
    v2v_range: float = 250.0         # m, maximum V2V distance for offloading
    n_requesters: int = 150          # task vehicles (V^k)
    n_servers: int = 60              # service vehicles (V^e)
    speed_mean: float = 25.0         # m/s (synthetic mobility)
    speed_std: float = 4.0
    slot: float = 1.0                # s, decision slot
    n_slots: int = 400               # simulated slots per run
    warmup_slots: int = 20           # slots excluded from metrics

    # ---------------- tasks ----------------
    p_task: float = 0.15             # task generation prob. per requester per slot
    data_min: float = 0.5e6 * 8      # bits  (0.5 MB)
    data_max: float = 2.0e6 * 8      # bits  (2 MB)
    cycles_min: float = 0.3e9        # CPU cycles
    cycles_max: float = 1.2e9
    deadline_min: float = 0.8        # s
    deadline_max: float = 2.0
    result_ratio: float = 0.1        # result size / input size (c_n)

    # ---------------- communication ----------------
    bandwidth: float = 10e6          # Hz per V2V link (OFDMA, orthogonal)
    p_tx_v2v: float = 0.2            # W  (23 dBm)
    noise: float = 1e-13             # W  (noise power over the band)
    pathloss_exp: float = 3.0        # alpha
    g0: float = 1e-3                 # reference channel gain at 1 m
    p_rx: float = 0.1                # W, receive circuit power of requester

    # ---------------- computation ----------------
    f_min: float = 1.0e9             # Hz, service vehicle CPU
    f_max: float = 4.0e9
    cores_min: int = 1               # max concurrent tasks per server per slot
    cores_max: int = 3
    kappa: float = 1e-28             # effective switched capacitance

    # ---------------- adversary ----------------
    frac_blackhole: float = 0.2      # fraction of servers doing black-hole
    frac_onoff: float = 0.0          # fraction of servers doing on-off
    frac_greyhole: float = 0.0       # fraction dropping with prob p_grey
    p_grey: float = 0.5
    blackhole_drop: float = 0.95     # drop probability while malicious
    onoff_on: int = 25               # slots behaving well
    onoff_off: int = 10              # slots behaving maliciously
    frac_badmouth: float = 0.0       # fraction of requesters giving dishonest feedback
    p_honest_fail: float = 0.03      # random failure of honest servers (channel errors)
    p_lie: float = 1.0               # prob. that a colluder lies on a given report (camouflage < 1)
    direct_from_reports: bool = False  # broker builds each requester's direct trust from its own (possibly false) reports
    target_frac: float = 1.0         # fraction of servers the colluders lie about (partial < 1)
    pos_noise: float = 0.0           # std of reported-position error (m)
    vel_noise: float = 0.0           # std of reported-velocity error (m/s)

    # ---------------- trust model (MFTAM) ----------------
    window: int = 10                 # slots per trust window
    n_windows: int = 8               # history length H (windows)
    beta_decay: float = 0.7          # temporal decay phi(dt) = beta^dt
    rho_fail: float = 2.0            # failure weight (asymmetric penalty, on-off defence)
    alpha_lambda: float = 0.8        # sigmoid slope for alpha(l)
    alpha_theta: float = 4.0         # interactions needed before trusting own view
    cred_kappa: float = 4.0          # credibility sharpness for feedback filtering
    trust_init: float = 0.5
    trust_threshold: float = 0.4     # G_th, exclusion threshold

    # ---------------- TWIK ----------------
    twik_k: int = 3
    w_pos: float = 1.0
    w_speed: float = 1.0
    w_cpu: float = 1.0
    w_trust: float = 3.0
    twik_iters: int = 20

    # ---------------- objective weights ----------------
    w_delay: float = 1.0             # beta in F(U)
    w_energy: float = 0.5            # gamma
    w_fail: float = 2.0              # delta (expected failure = 1 - G)
    energy_ref: float = 1.0          # J, normalisation
    big_m: float = 50.0              # cost of an infeasible pair

    seed: int = 0

    def to_dict(self):
        return asdict(self)

    def replace(self, **kw):
        d = self.to_dict()
        d.update(kw)
        return Config(**d)
