"""Calibrate per-approach discharge capacity mu_i * g_i by saturating every approach.

CQGI needs mu_i (Assumption 6: saturation flow is known). In the field this comes from
saturation-headway studies; here we measure it in the same simulator so that the
benchmark R_i^peak (Eq. 64) is consistent with the simulated traffic.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

from cyberq.scenarios.single_4leg import APPROACHES, ScenarioFiles
from cyberq.sim.demand import DemandPeriod, write_routes
from cyberq.sim.runner import RunConfig, fixed_time, run
from cyberq.sim.signal import SignalPlan


def calibrate_capacity(sc: ScenarioFiles, plan: SignalPlan, seeds: Iterable[int] = (0, 1, 2),
                       lam_sat: float = 0.3, n_cycles: int = 12,
                       warmup_cycles: int = 3,
                       min_queue: float = 10.0) -> Dict[str, Dict[str, float]]:
    """Return {approach: {"capacity": veh/cycle, "mu": veh/s, "g": slot s}}.

    A row of cycle n counts the discharges of the green that *preceded* its measurement,
    i.e. the green of cycle n-1. Only windows in which a queue of at least `min_queue`
    vehicles stood at the stop line both at the start and at the end of the window are
    used, so every counted green discharged at saturation. `lam_sat` = 0.3 veh/s is about
    twice the capacity of the widest slot yet below the single-lane insertion limit, so
    queues saturate without a backlog of vehicles waiting to be inserted (which slows
    SUMO down by orders of magnitude). (Selecting rows by cycle
    index alone admitted greens that started before the first vehicles reached the
    stop line and biased mu downward.)
    """
    horizon = plan.cycle * n_cycles
    routes = write_routes(Path(sc.directory) / "calibration.rou.xml",
                          [DemandPeriod(0, horizon, {a: lam_sat for a in APPROACHES})])
    samples: Dict[str, list] = {a: [] for a in APPROACHES}
    for seed in seeds:
        res = run(RunConfig(sc, routes, horizon, fixed_time(plan), seed=seed))
        df = res.cycles.sort_values(["approach", "cycle"]).copy()
        df["q_prev"] = df.groupby("approach")["queue"].shift(1)
        df = df[(df["cycle"] >= warmup_cycles) & (df["q_prev"] >= min_queue)
                & (df["queue"] >= min_queue)]
        for a in APPROACHES:
            samples[a] += df.loc[df["approach"] == a, "discharged"].tolist()
    for a in APPROACHES:
        if not samples[a]:
            raise RuntimeError(f"no saturated cycles for {a}; raise n_cycles or lam_sat")
    g = plan.slot_lengths()
    out = {}
    for a in APPROACHES:
        cap = sum(samples[a]) / len(samples[a])
        out[a] = {"capacity": cap, "mu": cap / g[a], "g": g[a]}
    return out


def calibrate_saturation(sc: ScenarioFiles, seeds: Iterable[int] = (0, 1, 2),
                         short: float = 25.0, long: float = 55.0, **kw
                         ) -> Dict[str, Dict[str, float]]:
    """Saturation flow s_i and lost time l_i per slot for variable-length greens.

    Capacity of a slot of length G is s_i (G - l_i). Each approach is saturated under
    two split-phase plans in which it receives a `long` and a `short` slot, and the
    two capacities give s_i = (cap_long - cap_short)/(long - short) and
    l_i = long - cap_long / s_i. Adaptive control needs this form: with slots from
    about 11 s to 64 s, a constant "per slot second" rate would misstate capacity.
    Returns {approach: {"s": veh/s of effective green, "lost": s per slot}}.
    """
    a_long = {"N": long, "S": long, "E": short, "W": short}
    b_long = {"N": short, "S": short, "E": long, "W": long}
    seeds = tuple(seeds)
    cap_a = calibrate_capacity(sc, SignalPlan.split_phase(a_long), seeds, **kw)
    cap_b = calibrate_capacity(sc, SignalPlan.split_phase(b_long), seeds, **kw)
    out = {}
    for a in APPROACHES:
        caps = {cap_a[a]["g"]: cap_a[a]["capacity"], cap_b[a]["g"]: cap_b[a]["capacity"]}
        s = (caps[long] - caps[short]) / (long - short)
        out[a] = {"s": s, "lost": long - caps[long] / s,
                  "cap_long": caps[long], "cap_short": caps[short]}
    return out
