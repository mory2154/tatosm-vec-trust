"""Re-run only the Kong baseline after aligning it with Kong et al. 2022."""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiments as E
from tatosm import FCDTrace
out = sys.argv[1]; K = ["Kong TWK-means"]
rows = []
for tag, kw in E.SCENARIOS.items():
    for s in range(10):
        rows += E._one(E.BASE.replace(**kw), E.synth, K, s, tag, {})
pd.DataFrame(rows).to_csv(os.path.join(out, "kong2022_main.csv"), index=False); print("main done", flush=True)
rows = []
for f in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
    for s in range(5):
        rows += E._one(E.BASE.replace(frac_blackhole=f/2, frac_onoff=f/2), E.synth, K, s, "sweep_malicious", dict(x=f))
        rows += E._one(E.BASE.replace(frac_blackhole=0.2, frac_onoff=0.2, frac_badmouth=f), E.synth, K, s, "sweep_badmouth", dict(x=f))
pd.DataFrame(rows).to_csv(os.path.join(out, "kong2022_sweep.csv"), index=False); print("sweep done", flush=True)
rows = []
for tag in ["mixed_bh_onoff", "mixed_collusion"]:
    cfg = E.BASE.replace(**E.SCENARIOS[tag])
    tr = FCDTrace(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "most_fcd_27900_29100.xml.gz"), cfg, t_start=28500)
    cfg = cfg.replace(n_requesters=int(tr.n_vehicles * 0.7), n_servers=int(tr.n_vehicles * 0.3))
    for s in range(10):
        rows += E._one(cfg, lambda c, sd: tr, K, s, f"fcd_{tag}", {})
pd.DataFrame(rows).to_csv(os.path.join(out, "kong2022_trace_fcd.csv"), index=False); print("trace done", flush=True)
