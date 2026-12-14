# CyberQueue (`cyberq`)

Code for dissertation **Chapter 5** (intersection-level recognition: the Cyberattack
Queue Growth Index, CQGI) and **Chapter 6** (intersection-level protection: trust-aware
adaptive signal control, CQTI-RL) at a **single signalized intersection** in SUMO.

Chapters 3–4 (HMM-4-C, Cyber-TFWS) are out of scope for this repository.

## Threat model (proposal Assumptions 2–4)

* The adversary falsifies the connected-vehicle demand feed the controller relies on
  (e.g. fabricated BSMs). It does **not** override the signal output.
* Roadside queue measurements (detectors, radar, video) are **trusted**.
* Saturation flow, cycle length, and normal peak demand are known.

In Chapter 5 (fixed-time control) the attack is studied through how it manifests at the
signal: reduced effective green (Table 13) and complete service denial (Table 12). In
Chapter 6 the falsified-demand attack acts on an adaptive controller's input.

## Environment

* Python ≥ 3.10, `numpy`, `pandas`, `matplotlib`, `pytest`
* SUMO ≥ 1.25 with `SUMO_HOME` set; `traci`/`sumolib` are imported from
  `$SUMO_HOME/tools` (not pip). `libsumo` is used when a compiled build is present.
* Chapter 6 RL (later): `pip install -e .[rl]` (gymnasium, stable-baselines3, torch)

```bash
pip install -e .[dev]
python -m pytest                       # CQGI reproduces Tables 9-13 exactly
python experiments/ch5_recognition.py --seeds 10 --out results/ch5
```

## Layout

```
cyberq/
  recognition/cqgi.py      Eqs. (57), (60)-(66): pure functions + per-cycle tracker
  recognition/bayes.py     Bayesian sequential suspicion (two-state forward filter)
  recognition/pipeline.py  simulator records -> CQGI / suspicion series, CQGI variants
  scenarios/single_4leg.py network + trusted roadside detectors (E2 queue, E1 loops)
  sim/signal.py            split-phase plans (Table 9: C=160, g=55/55/25/25)
  sim/runner.py            cycle-based SUMO loop; controller supplies a plan per cycle
  sim/demand.py            per-approach Poisson arrivals (lam_i)
  sim/calibrate.py         measures mu_i*g_i by saturating the plan
  attacks/signal_attacks.py Blockage (Table 12), ReducedGreen beta (Table 13, Eq. 67)
experiments/ch5_recognition.py   Chapter 5 study
tests/                           Tables 9-13 acceptance tests, plan/attack/variant tests
```

## Design decisions

| Topic | Decision | Why |
|---|---|---|
| Phasing | Split phasing, one protected phase per approach | Table 9's greens 55+55+25+25 sum exactly to C = 160 |
| g_i | Phase *slot* (green + yellow 3 s + all-red 1 s) | Matches Table 9; mu_i is calibrated so mu_i·g_i is the measured capacity |
| mu_i | Calibrated by saturating every approach | Measured: 0.442 (N/S), 0.390 (E/W) veh/s vs. 0.45 assumed |
| Queue Q_i(n) | Halting vehicles on the approach (E2), read just before approach i's green | After a full red the queue is stationary; consecutive reads bracket exactly one green |
| Signal control | Controller writes the light state each step from a per-cycle plan | Attacks become explicit plan/state transforms; Ch. 6 controllers reuse the interface |
| Approach length | 5 km | Long queues must not spill back to vehicle insertion (would cap measured growth) |
| Teleporting | Disabled | Teleports silently remove queued vehicles |

### CQGI variants (ablation)

`pipeline.VARIANTS`; `proposal` is Eqs. (62)-(65) exactly as written.

| Variant | Arrivals in Eq. (62) | Benchmark in Eq. (64) |
|---|---|---|
| `proposal` | historical lam_i·C | normal peak lam_peak |
| `conservation` | this cycle's arrivals to the queue, dQ + D (trusted queue + stop-line count) | max(lam_peak·C, observed arrivals) |
| `period` | historical lam_i·C | current period's normal lam_i |
| `conservation_period` | dQ + D | max(lam_i·C, observed arrivals) |

Under a persistent queue the `conservation` excess reduces exactly to the discharge
deficit A_i = 1 − D_i/(mu_i g_i), i.e. 1 − beta under a reduced-green attack.

## Notes on the proposal text found while implementing

* **Eq. (52)** writes lam·(C − g) − mu·g, omitting arrivals during green; Eq. (57)
  (lam·C − mu·g) is the consistent form and is what Table 13 uses.
* **Eq. (66)** says CQGI is "the minimum ... across the approach" but the formula has no
  aggregation. With the minimum, single-approach starvation gives CQGI = 0
  (`test_single_starved_approach_aggregation`); `min`, `max`, `mean` are all reported.
* **Table 13** values 0.501/0.499 are rounding: at peak demand A_i = 1 − beta exactly
  (`test_reduced_green_closed_form`).
