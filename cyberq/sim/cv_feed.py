"""Connected-vehicle (CV) feed: equipped vehicles and I-SIG-style queue estimation.

This is the *untrusted* channel of the threat model (Section 5.1.2). Only equipped
vehicles report (BSM: position, speed). The controller turns their reports into a queue
estimate with the EVLS rule of I-SIG (Chen et al., 2018): the farthest *stopped*
equipped vehicle marks the end of the queue, and every vehicle position in front of it
is assumed to be occupied, equipped or not.

    Q_hat = d_last / spacing          (d_last: distance of that vehicle from the stop line)

`spacing` is the jam spacing (vehicle length + minimum gap; 7.5 m for the default SUMO
vehicle type, 6.56 m in I-SIG). Queue length manipulation (S2) works through exactly
this rule: one falsified stopped vehicle far upstream inflates Q_hat by many vehicles.
Falsification itself lives in `cyberq.attacks.cv_attacks`; this module reports what
genuine equipped vehicles say.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Sequence

HALT_SPEED = 5.0 / 3.6     # m/s, same halting threshold as the E2 detector


def is_equipped(vid: str, theta: float, seed: int) -> bool:
    """Deterministic equipage draw: P(equipped) = theta, reproducible per (seed, id)."""
    if theta >= 1.0:
        return True
    if theta <= 0.0:
        return False
    return random.Random(f"{seed}:{vid}").random() < theta


def evls_queue(stopped_distances: Iterable[float], spacing: float) -> float:
    """EVLS queue estimate from distances (m) of stopped equipped vehicles to the stop line.

    `d` is the distance from the vehicle's front to the stop line. With jam spacing
    `spacing`, queue position k has its front at (k - 1) * spacing, so the farthest
    stopped equipped vehicle is at position floor(d / spacing) + 1 and every position
    in front of it is counted. No stopped equipped vehicle -> 0.
    """
    d = max(stopped_distances, default=None)
    if d is None:
        return 0.0
    return float(math.floor(max(d, 0.0) / spacing + 1e-9) + 1)


@dataclass
class CVFeed:
    """Reads genuine BSMs of equipped vehicles on each approach lane from TraCI."""

    traci: object
    lanes: Mapping[str, str]               # approach -> lane id
    lane_length: Mapping[str, float]       # approach -> lane length (m)
    theta: float                           # market penetration rate
    seed: int = 0
    spacing: float = 7.5                   # m
    _cache: Dict[str, bool] = field(default_factory=dict, init=False, repr=False)

    def equipped(self, vid: str) -> bool:
        e = self._cache.get(vid)
        if e is None:
            e = self._cache[vid] = is_equipped(vid, self.theta, self.seed)
        return e

    def reports(self, a: str) -> list:
        """(distance to stop line [m], speed [m/s]) for every equipped vehicle on `a`."""
        v = self.traci.vehicle
        out = []
        for vid in self.traci.lane.getLastStepVehicleIDs(self.lanes[a]):
            if self.equipped(vid):
                d = self.lane_length[a] - v.getLanePosition(vid)
                out.append((d, v.getSpeed(vid)))
        return out

    def queue_estimate(self, a: str) -> float:
        """EVLS estimate Q_hat for approach `a` from genuine reports."""
        stopped = [d for d, s in self.reports(a) if s < HALT_SPEED]
        return evls_queue(stopped, self.spacing)

    def queue_estimates(self, approaches: Sequence[str]) -> Dict[str, float]:
        return {a: self.queue_estimate(a) for a in approaches}
