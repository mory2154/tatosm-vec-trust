"""Additional experiments requested in review (round 2).

    python experiments_revision.py collusion   --out DIR   # partial / camouflaged collusion, 10 seeds
    python experiments_revision.py noise       --out DIR   # mobility-report noise, 5 seeds
    python experiments_revision.py fusion      --out DIR   # fusion ablation, 10 seeds
    python experiments_revision.py sensitivity --out DIR   # one-at-a-time parameter sensitivity, 5 seeds
    python experiments_revision.py calibration --out DIR   # (1 - Gamma) vs outcome, 10 seeds
    python experiments_revision.py wang        --out DIR   # [33]-style trust-aware bandit baseline (abstract-based), all scenarios
    python experiments_revision.py reported    --out DIR   # direct trust built from the requester's own declared outcomes, 10 seeds
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiments as E
from tatosm import World, run, make_policies

COLL = dict(frac_blackhole=0.2, frac_onoff=0.2, frac_badmouth=0.3)


def collusion(a):
    variants = {"full": dict(), "partial_30pct_targets": dict(target_frac=0.3),
                "camouflaged_p0.5": dict(p_lie=0.5), "camouflaged_p0.25": dict(p_lie=0.25)}
    names = ["TATOSM", "TATOSM pair-credibility", "TATOSM w/o credibility", "Kong TWK-means",
             "Subjective logic", "Beta reputation", "Min-cost (no trust)"]
    rows = []
    for tag, kw in variants.items():
        for s in range(10):
            rows += E._one(E.BASE.replace(**COLL, **kw), E.synth, names, s, tag, {})
        print("collusion", tag, flush=True)
    # breakdown sweep for the pair-credibility variant
    for f in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        for s in range(5):
            rows += E._one(E.BASE.replace(frac_blackhole=0.2, frac_onoff=0.2, frac_badmouth=f),
                           E.synth, ["TATOSM pair-credibility"], s, "sweep_badmouth", dict(x=f))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "rev_collusion.csv"), index=False)


def noise(a):
    names = ["TATOSM", "TATOSM w/o TWIK", "TATOSM w/o mobility", "Kong TWK-means",
             "Min-cost (no trust)", "Nearest"]
    rows = []
    for pn, vn in [(0, 0), (10, 1), (25, 2.5), (50, 5)]:
        for s in range(5):
            rows += E._one(E.BASE.replace(**COLL, pos_noise=pn, vel_noise=vn), E.synth, names, s,
                           "noise", dict(x=pn, vel_noise=vn))
        print("noise", pn, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "rev_noise.csv"), index=False)


def fusion(a):
    names = ["TATOSM", "TATOSM constant fusion", "TATOSM direct only", "TATOSM indirect only"]
    rows = []
    for tag, kw in [("mixed_bh_onoff", dict(frac_blackhole=0.2, frac_onoff=0.2)),
                    ("mixed_collusion", COLL)]:
        for s in range(10):
            rows += E._one(E.BASE.replace(**kw), E.synth, names, s, tag, {})
        print("fusion", tag, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "rev_fusion.csv"), index=False)


def sensitivity(a):
    grid = {"cred_kappa": [1, 2, 4, 8, 16], "rho_fail": [1, 2, 3, 5],
            "beta_decay": [0.5, 0.7, 0.9, 1.0], "alpha_theta": [1, 4, 8, 16],
            "trust_threshold": [0.2, 0.3, 0.4, 0.5], "w_fail": [0.5, 1, 2, 4],
            "w_energy": [0.0, 0.5, 1.0]}
    rows = []
    for p, vals in grid.items():
        for v in vals:
            for s in range(5):
                rows += E._one(E.BASE.replace(**COLL, **{p: v}), E.synth, ["TATOSM"], s,
                               "sensitivity", dict(param=p, x=v))
        print("sensitivity", p, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "rev_sensitivity.csv"), index=False)


def calibration(a):
    names = ["TATOSM", "Kong TWK-means", "Subjective logic", "Beta reputation"]
    out = {}
    for tag, kw in [("mixed_bh_onoff", dict(frac_blackhole=0.2, frac_onoff=0.2)),
                    ("mixed_collusion", COLL)]:
        for s in range(10):
            c = E.BASE.replace(**kw, seed=s)
            w = World(c, E.synth(c, s), s)
            for p in make_policies(c, names):
                r = run(w, p, s, record_calib=True)
                out[f"{tag}|{p.name}|{s}"] = r["calib"]
        print("calibration", tag, flush=True)
    np.savez_compressed(os.path.join(a.out, "rev_calibration10.npz"), **out)


def reported(a):
    names = ["TATOSM", "TATOSM w/o credibility", "Kong TWK-means", "Subjective logic",
             "Beta reputation", "Min-cost (no trust)"]
    rows = []
    for tag, kw in [("full", dict()), ("camouflaged_p0.5", dict(p_lie=0.5))]:
        for flag in (False, True):
            for s in range(10):
                rows += E._one(E.BASE.replace(**COLL, **kw, direct_from_reports=flag), E.synth, names, s,
                               f"{tag}|{'reported' if flag else 'true'}", {})
        print("reported", tag, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "rev_reported_direct.csv"), index=False)


def wang(a):
    names = ["TATOSM", "Kong TWK-means", "Subjective logic", "Beta reputation",
             "Trust-MAB [33]-style", "Global MFT [33]-style + exact assignment"]
    part = a.part
    rows = []
    if part in ("main", "all"):
        for tag, kw in E.SCENARIOS.items():
            for s in range(10):
                rows += E._one(E.BASE.replace(**kw), E.synth, names, s, tag, {})
            print("wang main", tag, flush=True)
        variants = {"camouflaged_p0.5": dict(p_lie=0.5), "camouflaged_p0.25": dict(p_lie=0.25),
                    "partial_30pct_targets": dict(target_frac=0.3)}
        for tag, kw in variants.items():
            for s in range(10):
                rows += E._one(E.BASE.replace(**COLL, **kw), E.synth, names, s, tag, {})
            print("wang variant", tag, flush=True)
        for s in range(10):
            rows += E._one(E.BASE.replace(**COLL, direct_from_reports=True), E.synth, names, s, "full|reported", {})
        print("wang reported", flush=True)
    if part in ("sweep", "all"):
        for f in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
            for s in range(5):
                rows += E._one(E.BASE.replace(frac_blackhole=0.2, frac_onoff=0.2, frac_badmouth=f),
                               E.synth, names, s, "sweep_badmouth", dict(x=f))
            print("wang sweep", f, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f"rev_wang_{part}.csv"), index=False)


def sweep10(a):
    names = E.KEY + ["Trust-MAB [33]-style", "Global MFT [33]-style + exact assignment"]
    grid = [0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
    rows = []
    for f in grid:
        for s in range(a.seed0, a.seed0 + 10):
            if a.part == "malicious":
                cfg = E.BASE.replace(frac_blackhole=f / 2, frac_onoff=f / 2)
                rows += E._one(cfg, E.synth, names, s, "sweep_malicious", dict(x=f))
            else:
                cfg = E.BASE.replace(frac_blackhole=0.2, frac_onoff=0.2, frac_badmouth=f)
                rows += E._one(cfg, E.synth, names, s, "sweep_badmouth", dict(x=f))
        print("sweep10", a.part, f, flush=True)
    suffix = "" if a.seed0 == 0 else f"_seeds{a.seed0}"
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f"rev_sweep10_{a.part}{suffix}.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["collusion", "noise", "fusion", "sensitivity", "calibration", "reported", "wang", "sweep10"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--part", default="all")
    ap.add_argument("--seed0", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    globals()[a.what](a)
