"""Falsified-data attacks on the CV feed (Section 5.1.2, threat model of Chen et al., 2018).

Queue length manipulation (S2): below 95% penetration, one insider vehicle reports
itself stopped `phantom` jam spacings behind the real end of the queue on a target
approach. The EVLS rule then counts every position in front of it as occupied, so the
controller's queue estimate for that approach grows by `phantom` vehicles:

    Q_hat'(target) = Q_hat(target) + phantom.

The attacker cannot touch the roadside detectors, the controller or the signal heads;
it only changes what the controller believes. Repeating the report at every decision
inside [start, end) is the continuous attack of Chen et al. (2018).
"""
from __future__ import annotations

from dataclasses import dataclass

from cyberq.attacks.signal_attacks import AttackWindow

EVLS_MAX_PENETRATION = 0.95


@dataclass(frozen=True)
class QueueSpoof(AttackWindow):
    target: str = "W"
    phantom: float = 10.0          # phantom queued vehicles added to Q_hat
    name: str = "queue_spoof"

    def feasible(self, theta: float) -> bool:
        """S2 needs EVLS, which I-SIG runs only below 95% penetration."""
        return theta < EVLS_MAX_PENETRATION

    def transform(self, a: str, t: float, q_hat: float) -> float:
        if a == self.target and self.active(t) and self.phantom > 0:
            return q_hat + self.phantom
        return q_hat
