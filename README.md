# TATOSM — Credibility-weighted multi-feedback trust against colluding recommenders

Simulator, experiment scripts and raw results for the paper

> N. Fofana, *Credibility-Weighted Multi-Feedback Trust against Colluding Recommenders for Task Offloading in Vehicular Edge Computing*, manuscript under review, 2026.

TATOSM lets roadside units (RSUs) act as trust brokers for vehicle-to-vehicle task
offloading. It extends the multi-feedback trust mechanism of Kong *et al.* (IEEE IoT-J,
2022) with a **median-based credibility weighting of recommenders**, and selects
service vehicles with an **exact capacitated assignment** (Jonker–Volgenant), whose
linear relaxation is integral.

All numbers in the paper can be regenerated from this repository, either from the
raw results shipped in `results/` (seconds) or by re-running the simulations (about
2 hours on 2 cores).

## Repository layout

```
tatosm/                 Python package
  config.py             all simulation parameters (Table II of the paper)
  mobility.py           synthetic highway, SUMO FCD trace, generic CSV trace
  trust.py              evidence store and trust models: TATOSM (MFTAM), Kong et al.,
                        subjective logic with Z-score filtering, Beta reputation,
                        RSU global multi-feedback trust (family of Wang et al. 2026)
  twik.py               trust-weighted k-means preselection (TWIK, optional)
  sim.py                slotted simulator, attacks, policies, exact assignment, metrics
experiments.py          main campaign: main, sweep, scaling, trace
experiments_revision.py revision campaign: collusion variants, noise, fusion,
                        sensitivity, calibration, reported direct trust, wang, sweep10
rerun_kong.py           re-runs only the Kong et al. baseline
make_figures.py         main figures and summary tables
reproduce_revision.py   statistics, LaTeX tables and figures added in the revision
tests/test_core.py      unit tests (trust equations; assignment optimality vs a MILP)
data/                   SUMO MoST (Monaco) 1-s FCD trace, 27900-29100 s
results/                raw per-run results used in the paper (CSV / NPZ)
```

## Installation

Python 3.10 or later.

```bash
pip install -r requirements.txt
python -m pytest -q tests/          # 5 tests, a few seconds
```

## Reproducing the paper from the shipped results (fast)

```bash
python make_figures.py results figures                          # Figs. 2-4, 8; Tables III, IV, VII
python reproduce_revision.py --results results --out paper_out  # Tables V, VI, VIII-XI; Figs. 5-7, 9
```

`make_figures.py` also writes an earlier, 5-run version of `fig_robustness.png`; the
paper's Fig. 6 is the 10-run version written by `reproduce_revision.py`.

`reproduce_revision.py` writes the LaTeX tables to `paper_out/paper_tables/`, the
figures to `paper_out/figures/`, and the underlying statistics to `paper_out/stats/`
(calibration ECE with bootstrap intervals, TOST/Holm for the MoST trace, breakdown
validation and crossover estimate).

## Re-running the simulations

Every run uses common random numbers: for a given seed, all methods see the same
vehicles, tasks, attacker roles and random draws, which is what makes paired tests valid.

| Paper element | Command | Approx. time (2 cores) |
|---|---|---|
| Tables III–V, VII; Figs. 2–4 | `python experiments.py main --out results --seeds 10` | 15 min |
| Fig. 8 (scaling) | `python experiments.py scaling --out results --seeds 5` | 10 min |
| Table VIII (MoST trace) | `python experiments.py trace --out results --seeds 10 --fcd data/most_fcd_27900_29100.xml.gz --t-start 28500` | 10 min |
| Table VI (camouflaged / targeted collusion) | `python experiments_revision.py collusion --out results` | 10 min |
| Fig. 9 (mobility-report noise) | `python experiments_revision.py noise --out results` | 5 min |
| Table VII, fusion rows | `python experiments_revision.py fusion --out results` | 3 min |
| Fig. 7 (sensitivity) | `python experiments_revision.py sensitivity --out results` | 8 min |
| Fig. 5 (calibration) | `python experiments_revision.py calibration --out results` | 4 min |
| Table IX (direct trust from reported outcomes) | `python experiments_revision.py reported --out results` | 6 min |
| Table X (family of Wang et al. 2026) | `python experiments_revision.py wang --part main --out results` | 8 min |
| Fig. 6, Table XI (breakdown, discovery seeds 0–9) | `python experiments_revision.py sweep10 --part badmouth --out results` and `--part malicious` | 13 min each |
| Table XI (independent validation seeds 10–19) | `python experiments_revision.py sweep10 --part badmouth --seed0 10 --out results` | 13 min |

Then run `make_figures.py` and `reproduce_revision.py` as above.

## Notes on the baselines

- **Kong et al. (2022)**: trust equations and constant fusion weight as published;
  the reward/penalty update is omitted and the six node attributes are reduced to CPU
  and trust, because the other attributes are not modelled.
- **Subjective logic**: opinion model with Z-score filtering of recommendations, i.e. the
  trust layer of SSTO (Zeng et al., arXiv:2612.15500), without its blockchain and
  Lyapunov-DDPG scheduler.
- **Family of Wang et al. (IEEE TVT, 2026)**: *reconstructed from the published abstract
  only* (RSU global multi-feedback trust with time decay; trust-aware UCB selection).
  It is not a reproduction of that paper; its exact equations may differ.
- All trust models except the bandit baselines use the same exact assignment, which
  isolates the effect of the trust model.

## Mobility data

`data/most_fcd_27900_29100.xml.gz` is a SUMO floating-car-data output generated from the
MoST scenario (L. Codecá and J. Härri, *Towards multimodal mobility simulation of C-ITS:
The Monaco SUMO traffic scenario*, IEEE VNC 2017; https://github.com/lcodeca/MoSTScenario,
GPL-3.0). To regenerate it:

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

## Citation

If you use this code, please cite the paper (see `CITATION.cff`; GitHub shows a
"Cite this repository" button).

## License

Code: MIT (see `LICENSE`). The MoST-derived trace in `data/` keeps the terms of the
MoST scenario (GPL-3.0); see the section above.
