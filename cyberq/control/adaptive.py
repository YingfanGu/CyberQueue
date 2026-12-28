"""Queue-responsive adaptive signal control driven by the CV feed (Chapter 5, S2 study).

A deliberately simple stand-in for CV-based control such as I-SIG: split phasing in a
fixed order, and at the onset of each phase the controller sets that phase's green from
the queue it *believes* is waiting (the EVLS estimate of `cyberq.sim.cv_feed`, possibly
falsified). The green is the time needed to clear that queue while vehicles keep
arriving,

    g = clip(g_min, g_max, Q_hat / (mu - lam)),

so the cycle length varies from cycle to cycle. Queue length manipulation (S2) acts on
Q_hat only, which is the property that matters for Chapter 5: S2 exploits the estimation
of unequipped vehicles that any such controller must perform (Section 5.1.2), not the
details of I-SIG's planner.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from cyberq.sim.signal import ALL_RED, YELLOW


@dataclass(frozen=True)
class AdaptiveParams:
    mu: Mapping[str, float]           # saturation flow per slot second (calibrated)
    lam: Mapping[str, float]          # time-of-day arrival rate known to the controller
    g_min: float = 7.0                # displayed green, s
    g_max: float = 60.0               # displayed green, s
    yellow: float = YELLOW
    all_red: float = ALL_RED
    order: Sequence[str] = ("N", "S", "E", "W")


class QueueAdaptiveController:
    def __init__(self, params: AdaptiveParams):
        self.p = params

    @property
    def change_interval(self) -> float:
        return self.p.yellow + self.p.all_red

    def green_for(self, a: str, q_hat: float) -> float:
        """Displayed green (whole seconds) for approach `a` given its believed queue."""
        mu, lam = self.p.mu[a], self.p.lam[a]
        rate = max(mu - lam, 0.2 * mu)        # net clearance rate; floor avoids blow-up
        g = q_hat / rate if q_hat > 0 else 0.0
        return float(min(self.p.g_max, max(self.p.g_min, math.ceil(g))))

    def slot_for(self, a: str, q_hat: float) -> float:
        """Slot length g_i used by the CQGI: green + yellow + all-red."""
        return self.green_for(a, q_hat) + self.change_interval
