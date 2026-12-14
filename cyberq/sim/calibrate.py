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
                       lam_sat: float = 0.6, n_cycles: int = 10,
                       warmup_cycles: int = 3) -> Dict[str, Dict[str, float]]:
    """Return {approach: {"capacity": veh/cycle, "mu": veh/s, "g": slot s}}."""
    horizon = plan.cycle * n_cycles
    routes = write_routes(Path(sc.directory) / "calibration.rou.xml",
                          [DemandPeriod(0, horizon, {a: lam_sat for a in APPROACHES})])
    samples: Dict[str, list] = {a: [] for a in APPROACHES}
    for seed in seeds:
        res = run(RunConfig(sc, routes, horizon, fixed_time(plan), seed=seed))
        df = res.cycles[res.cycles["cycle"] >= warmup_cycles]
        for a in APPROACHES:
            samples[a] += df.loc[df["approach"] == a, "discharged"].tolist()
    g = plan.slot_lengths()
    out = {}
    for a in APPROACHES:
        cap = sum(samples[a]) / len(samples[a])
        out[a] = {"capacity": cap, "mu": cap / g[a], "g": g[a]}
    return out
