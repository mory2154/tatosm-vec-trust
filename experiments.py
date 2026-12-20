"""Run the TATOSM experiment campaign.

    python experiments.py main      --out results --seeds 10
    python experiments.py sweep     --out results --seeds 5
    python experiments.py scaling   --out results --seeds 5
    python experiments.py trace     --out results --seeds 10 --fcd most_fcd.xml.gz --t-start 28500
    python experiments.py ngsim     --out results --seeds 10 --csv ngsim_us101.csv

Each command writes one CSV with one row per (scenario, method, seed).
"""
import argparse, os, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tatosm import Config, World, run, make_policies, SyntheticHighway, FCDTrace, CSVTrace

BASE = Config(n_slots=400, p_task=0.3, data_min=1e6 * 8, data_max=3e6 * 8,
              deadline_min=0.5, deadline_max=1.5)

SCENARIOS = {
    "fixed_blackhole": dict(frac_blackhole=0.2),
    "mixed_bh_onoff": dict(frac_blackhole=0.2, frac_onoff=0.2),
    "mixed_collusion": dict(frac_blackhole=0.2, frac_onoff=0.2, frac_badmouth=0.3),
    "greyhole": dict(frac_greyhole=0.3),
}
ALL = None  # all policies
KEY = ["TATOSM", "TATOSM w/o credibility", "Kong TWK-means", "Subjective logic",
       "Beta reputation", "UCB bandit", "Min-cost (no trust)"]


def _one(cfg, mob_fn, names, seed, tag, extra):
    c = cfg.replace(seed=seed)
    mob = mob_fn(c, seed)
    w = World(c, mob, seed)
    rows = []
    for p in make_policies(c, names):
        t0 = time.perf_counter()
        r = run(w, p, seed)
        r.update(method=p.name, seed=seed, scenario=tag, wall_s=time.perf_counter() - t0, **extra)
        rows.append(r)
    return rows


def synth(c, seed):
    return SyntheticHighway(c, np.random.default_rng(seed), c.n_requesters + c.n_servers)


def main(a):
    rows = []
    for tag, kw in SCENARIOS.items():
        for s in range(a.seeds):
            rows += _one(BASE.replace(**kw), synth, ALL, s, tag, {})
            print(tag, s, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "main.csv"), index=False)


def sweep(a):
    rows = []
    for f in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        for s in range(a.seeds):
            cfg = BASE.replace(frac_blackhole=f / 2, frac_onoff=f / 2)
            rows += _one(cfg, synth, KEY, s, "sweep_malicious", dict(x=f))
            cfg = BASE.replace(frac_blackhole=0.2, frac_onoff=0.2, frac_badmouth=f)
            rows += _one(cfg, synth, KEY, s, "sweep_badmouth", dict(x=f))
        print("sweep", f, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "sweep.csv"), index=False)


def scaling(a):
    rows = []
    names = ["TATOSM", "TATOSM w/o TWIK"]
    for ne in [30, 60, 100, 150, 200]:
        for s in range(a.seeds):
            cfg = BASE.replace(n_servers=ne, n_requesters=int(2.5 * ne), n_slots=200,
                               frac_blackhole=0.2, frac_onoff=0.2, frac_badmouth=0.3)
            rows += _one(cfg, synth, names, s, "scaling", dict(x=ne))
        print("scaling", ne, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "scaling.csv"), index=False)


def trace(a, kind):
    rows = []
    for tag, kw in [("mixed_bh_onoff", SCENARIOS["mixed_bh_onoff"]),
                    ("mixed_collusion", SCENARIOS["mixed_collusion"])]:
        cfg = BASE.replace(**kw)
        if kind == "fcd":
            tr = FCDTrace(a.fcd, cfg, t_start=a.t_start)
        else:  # NGSIM: feet and milliseconds
            tr = CSVTrace(a.csv, cfg, columns={"id": "Vehicle_ID", "t": "Global_Time",
                                               "x": "Local_X", "y": "Local_Y"},
                          scale=0.3048, tscale=1e-3, t_start=a.t_start)
        # role split proportional to the 150/60 default
        cfg = cfg.replace(n_requesters=int(tr.n_vehicles * 0.7), n_servers=int(tr.n_vehicles * 0.3))
        for s in range(a.seeds):
            rows += _one(cfg, lambda c, sd: tr, ALL, s, f"{kind}_{tag}", {})
            print(kind, tag, s, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f"trace_{kind}.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["main", "sweep", "scaling", "trace", "ngsim"])
    ap.add_argument("--out", default="results"); ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--fcd"); ap.add_argument("--csv"); ap.add_argument("--t-start", type=float)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    {"main": main, "sweep": sweep, "scaling": scaling,
     "trace": lambda a: trace(a, "fcd"), "ngsim": lambda a: trace(a, "ngsim")}[a.what](a)
