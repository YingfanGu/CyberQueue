"""Attacks as they manifest at the signal (Ch. 5, Tables 12-13).

Under the dissertation's threat model (Assumptions 2-3) the adversary falsifies the
connected-vehicle demand feed and the *controller* then mis-allocates green; it does not
take over the signal. Seen from the roadside, that manifests as reduced effective green
(Table 13) or, in the extreme, no service (Table 12). These classes reproduce those
manifestations under fixed-time control for the Ch. 5 recognition study. The
falsified-demand attack on an adaptive controller lives in `cv_attacks.py` (Ch. 6).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from cyberq.sim.signal import SignalPlan


@dataclass(frozen=True)
class AttackWindow:
    start: float              # s, simulation time the attack begins
    end: float = float("inf")  # s, simulation time it ends

    def active(self, t: float) -> bool:
        return self.start <= t < self.end


@dataclass(frozen=True)
class Blockage(AttackWindow):
    """Complete service denial: every movement shown red while active (Table 12)."""
    name: str = "blockage"

    def transform_plan(self, plan: SignalPlan, cycle_start: float) -> SignalPlan:
        return plan

    def override_state(self, t: float, state: str) -> Optional[str]:
        return "r" * len(state) if self.active(t) else None


@dataclass(frozen=True)
class ReducedGreen(AttackWindow):
    """Green cut to beta * green for the targeted approaches (Eq. 67, Table 13).

    Applied per cycle: a cycle whose start falls inside the window runs the reduced plan.
    """
    beta: float = 0.5
    approaches: Optional[Sequence[str]] = None
    name: str = "reduced_green"

    def transform_plan(self, plan: SignalPlan, cycle_start: float) -> SignalPlan:
        if not self.active(cycle_start):
            return plan
        return plan.with_green_scaled(self.beta, self.approaches)

    def override_state(self, t: float, state: str) -> Optional[str]:
        return None
