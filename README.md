# TATOSM simulator — Trust-Aware Task Offloading in Vehicular Edge Computing

Reproducible Python simulator for the revised paper *Trust-Aware Task Offloading
in Vehicular Edge Computing Networks with Malicious Edge Servers*.

## Contents

```
tatosm/config.py     all parameters (revised Table II)
tatosm/mobility.py   synthetic highway, SUMO FCD trace, generic CSV trace (NGSIM)
tatosm/trust.py      evidence store + trust models:
                     MFTAM (proposed), Kong-style multi-feedback trust,
                     subjective-logic opinion model, Beta Reputation System, none
tatosm/twik.py       weighted k-means (TWIK / Kong TWK-means) + candidate selection
tatosm/sim.py        slotted simulator, attacks, policies, exact assignment, metrics
experiments.py       experiment campaign (main, sweep, scaling, trace, ngsim)
rerun_kong.py        re-runs the Kong 2022 baseline only (after its alignment)
make_figures.py      figures and summary tables from the CSV files
tests/test_core.py   unit tests (trust equations, assignment optimality vs MILP)
data_most_fcd.xml.gz SUMO MoST (Monaco) 1-s FCD trace, 27900-29100 s
```

## Install and run

```bash
pip install numpy scipy pandas matplotlib pytest
python -m pytest -q tests/
python experiments.py main    --out results --seeds 10     # ~15 min, 2 cores
python experiments.py sweep   --out results --seeds 5
python experiments.py scaling --out results --seeds 5
python experiments.py trace   --out results --seeds 10 --fcd data_most_fcd.xml.gz --t-start 28500
python make_figures.py results figures
```

### Regenerating the SUMO trace (MoST, Monaco)

```bash
pip install eclipse-sumo
git clone --depth 1 https://github.com/lcodeca/MoSTScenario.git
cd MoSTScenario/scenario
sumo -n in/most.net.xml \
  -r in/route/most.commercial.rou.xml,in/route/most.special.rou.xml,in/route/most.highway.flows.xml \
  -a in/add/basic.vType.xml,in/add/most.parking.add.xml \
  --begin 27900 --end 29100 --step-length 1 --ignore-route-errors true \
  --time-to-teleport 120 --fcd-output most_fcd.xml.gz --device.fcd.period 1
```
(MoST: L. Codecá, J. Härri, GPL-3.0.) The passenger traffic of MoST is defined
through person plans and is not included in this window; ~137 vehicles are
simultaneously present (commercial, special and A8 highway flows).

### Real trace (NGSIM US-101)

Download the NGSIM trajectory CSV from data.transportation.gov (dataset
`8ect-6jqj`, CC BY-SA), filter one location (e.g. `Location == "us-101"`), then

```bash
python experiments.py ngsim --out results --seeds 10 --csv us101.csv --t-start <ms/1000>
```
Columns `Vehicle_ID, Global_Time (ms), Local_X, Local_Y (ft)` are converted to
metres and seconds and resampled to 1 s.

## Model summary

* **Slot** 1 s; tasks generated with prob. `p_task`; each task vehicle attaches to
  the nearest RSU (broker).
* **Delay** `T = k/r + w/f + c k/r`, `r = B log2(1 + P g0 d^-α / N)`;
  **energy** `E = P_tx k/r + P_rx c k/r + κ w f²`.
* **Cost of a pair** `β T/D_max + γ E/E_ref + δ (1 − G_ij) + M·1[infeasible]`
  where infeasible = deadline violated or V2V link predicted to break before T.
* **Assignment**: each server j accepts at most `cores_j` tasks per slot. The
  binary problem is a transportation/assignment problem solved *exactly* by
  replicating server columns and calling `scipy.optimize.linear_sum_assignment`
  (verified equal to the HiGHS MILP optimum in `tests/`). This replaces SLSQP,
  which is a continuous method and cannot enforce `x ∈ {0,1}`.
* **Attacks**: black-hole (drop w.p. 0.95), on-off (25 slots good / 10 bad),
  grey-hole (drop w.p. 0.5), colluding dishonest recommenders (report failure
  for honest servers, success for malicious ones).
* **Common random numbers**: every policy sees the same vehicles, tasks, roles
  and random draws for a given seed.

## Metrics (per run)

success_rate, malicious_failure_rate, deadline_failure_rate, unserved_rate,
avg_delay (successful tasks), avg_energy, avg_cost, malicious_selection_rate,
precision/recall of malicious detection (broker trust < G_th),
cand_per_rsu / reach_per_rsu / select_ms_per_rsu (computational cost).
