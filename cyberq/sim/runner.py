"""Cycle-based simulation loop for the single intersection.

Each step the controller-chosen plan (possibly transformed by an attack) is written to
SUMO with setRedYellowGreenState, so SUMO's built-in program is never used.

Measurement protocol (Eq. 60), `measure_at`:
  * "green_start" (default): Q_i(n) is read just before approach i's green begins in
    cycle n -- the per-cycle maximum queue. After a full red the queue is stationary,
    so the halting count is reliable even for multi-hundred-vehicle queues.
  * "red_onset": read `measure_delay` s after approach i's red begins (residual queue).
    Cheaper to interpret when undersaturated, but long queues are still creeping from
    the previous start wave and are undercounted.
Either way consecutive measurements of an approach are one cycle apart and the window
between them contains exactly one of its greens; discharges/arrivals are counted over
that same window.
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Sequence

import pandas as pd

from cyberq.scenarios.single_4leg import ScenarioFiles
from cyberq.sim.sensing import RoadsideSensors
from cyberq.sim.signal import SignalPlan
from cyberq.sim.sumo import binary, import_traci


class SignalAttack(Protocol):
    name: str

    def active(self, t: float) -> bool: ...
    def transform_plan(self, plan: SignalPlan, cycle_start: float) -> SignalPlan: ...
    def override_state(self, t: float, state: str) -> Optional[str]: ...


# (cycle index, cycle start time, sensors) -> plan for that cycle
PlanProvider = Callable[[int, float, RoadsideSensors], SignalPlan]


def fixed_time(plan: SignalPlan) -> PlanProvider:
    return lambda n, t, sensors: plan


@dataclass
class RunConfig:
    scenario: ScenarioFiles
    routes: Path
    horizon: float                       # s
    plan_provider: PlanProvider
    attacks: Sequence[SignalAttack] = ()
    measure_at: str = "green_start"      # or "red_onset"
    measure_delay: float = 5.0           # s after red onset (red_onset mode only)
    seed: int = 0
    gui: bool = False
    use_libsumo: bool = True
    extra_args: Sequence[str] = ()


@dataclass
class RunResult:
    cycles: pd.DataFrame                 # one row per (cycle, approach) measurement
    plans: List[SignalPlan] = field(default_factory=list)


def _sumo_cmd(cfg: RunConfig) -> List[str]:
    return [
        binary("sumo-gui" if cfg.gui else "sumo"),
        "-n", str(cfg.scenario.net),
        "-r", str(cfg.routes),
        "-a", str(cfg.scenario.detectors),
        "--step-length", "1",
        "--seed", str(cfg.seed),
        "--time-to-teleport", "-1",      # never teleport: teleports corrupt queue counts
        "--no-step-log", "true",
        "--no-warnings", "true",
        "--duration-log.disable", "true",
        *cfg.extra_args,
    ]


def run(cfg: RunConfig) -> RunResult:
    traci = import_traci(use_libsumo=cfg.use_libsumo and not cfg.gui)
    traci.start(_sumo_cmd(cfg))
    try:
        return _loop(traci, cfg)
    finally:
        traci.close()


def _pending_by_approach(traci, approaches) -> Dict[str, int]:
    counts = {a: 0 for a in approaches}
    for vid in traci.simulation.getPendingVehicles():
        # flow ids look like "p0_NT.17": approach letter follows the underscore
        try:
            a = vid.split("_", 1)[1][0]
        except IndexError:
            continue
        if a in counts:
            counts[a] += 1
    return counts


def _loop(traci, cfg: RunConfig) -> RunResult:
    sc = cfg.scenario
    sensors = RoadsideSensors(traci, {a: sc.detector_ids(a) for a in sc.link_indices})
    approaches = list(sc.link_indices)

    events: list = []                    # (time, seq, approach, cycle)
    seq = itertools.count()
    last_counts = {a: {"discharged": 0, "arrived": 0} for a in approaches}
    rows: list = []
    plans: List[SignalPlan] = []

    cycle_idx, cycle_start, plan = -1, 0.0, None
    t = traci.simulation.getTime()
    last_state = None
    # Ground-truth labels per approach: seconds of *scheduled* (pre-attack) green that
    # the attack removed. label = removed green / scheduled green in the window.
    green_sched = {a: 0.0 for a in approaches}
    green_lost = {a: 0.0 for a in approaches}
    last_sched = {a: 0.0 for a in approaches}
    last_lost = {a: 0.0 for a in approaches}
    base_plan = None
    while t < cfg.horizon:
        if plan is None or t - cycle_start >= plan.cycle:
            cycle_start = t if plan is None else cycle_start + plan.cycle
            cycle_idx += 1
            plan = cfg.plan_provider(cycle_idx, cycle_start, sensors)
            base_plan = plan
            for atk in cfg.attacks:
                plan = atk.transform_plan(plan, cycle_start)
            plans.append(plan)
            for a, tm in plan.timing().items():
                if cfg.measure_at == "green_start":
                    t_meas = cycle_start + tm.start
                elif cfg.measure_at == "red_onset":
                    t_meas = cycle_start + tm.end + cfg.measure_delay
                else:
                    raise ValueError(f"unknown measure_at {cfg.measure_at!r}")
                heapq.heappush(events, (t_meas, next(seq), a, cycle_idx))

        # Take every measurement due at time t *before* applying this step's state, so
        # a green-start reading sees the queue as it stood at the end of the red.
        while events and events[0][0] <= t:
            _, _, a, n = heapq.heappop(events)
            counts = sensors.counts()[a]
            rows.append({
                "cycle": n, "approach": a, "t": t,
                "queue": sensors.queue(a),
                "vehicles": sensors.vehicles_on_approach(a),
                "discharged": counts["discharged"] - last_counts[a]["discharged"],
                "arrived": counts["arrived"] - last_counts[a]["arrived"],
                "pending_insert": _pending_by_approach(traci, [a])[a],
                # ground truth: share of this approach's scheduled green in the window
                # (since its previous measurement) that the attack removed
                "attack_frac": ((green_lost[a] - last_lost[a])
                                / max(green_sched[a] - last_sched[a], 1.0)),
            })
            last_counts[a] = counts
            last_lost[a], last_sched[a] = green_lost[a], green_sched[a]

        state = plan.state_at(t - cycle_start, sc.link_indices, sc.n_links)
        for atk in cfg.attacks:
            override = atk.override_state(t, state)
            if override is not None:
                state = override
        if state != last_state:
            traci.trafficlight.setRedYellowGreenState("C", state)
            last_state = state

        nominal = base_plan.state_at(t - cycle_start, sc.link_indices, sc.n_links)
        for a, idx in sc.link_indices.items():
            if nominal[idx[0]] == "G":
                green_sched[a] += 1.0
                if state[idx[0]] != "G":
                    green_lost[a] += 1.0
        traci.simulationStep()
        sensors.step()
        t = traci.simulation.getTime()
    return RunResult(cycles=pd.DataFrame(rows), plans=plans)
