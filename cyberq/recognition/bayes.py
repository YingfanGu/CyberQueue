"""Bayesian sequential updating of attack suspicion across signal cycles.

Research Gap 3 / Sec. 7.3: the recognition method must "update its confidence as
evidence accumulates over successive signal cycles". Each approach carries a two-state
hidden Markov model, hidden state in {normal, attack}, observed once per cycle through
the anomaly excess A_i(n) in [0, 1] from Eq. (65). The forward recursion gives the
posterior P(attack | A_i(1..n)) -- the probabilistic suspicion level. Ch. 6 derives the
trust index from it (CQTI_i = 1 - suspicion_i).

Emission model
--------------
A_i(n) has point masses at exactly 0 (growth fully explained by the peak benchmark --
the usual normal case) and exactly 1 (complete service denial, clipped by Eq. 63), and
a continuous part on (0, 1). The emission density of each state is therefore

    p(A) = p0 * [A == 0]  +  p1 * [A == 1]  +  (1 - p0 - p1) * Beta(A; a, b)

with respect to (counting measure on {0, 1}) + (Lebesgue on (0, 1)). Both states use
the same dominating measure, so their likelihood ratio is well defined.
`EmissionModel.fit` estimates the parameters from labelled cycles (Ch. 5 calibration).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional, Sequence, Union

_TOL = 1e-9


def _beta_logpdf(x: float, a: float, b: float) -> float:
    x = min(max(x, 1e-9), 1.0 - 1e-9)
    return ((a - 1.0) * math.log(x) + (b - 1.0) * math.log1p(-x)
            + math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b))


@dataclass(frozen=True)
class EmissionModel:
    """Zero/one-inflated Beta density for A_i(n) under one hidden state."""

    p0: float
    p1: float
    a: float
    b: float

    def __post_init__(self) -> None:
        if not (0 <= self.p0 and 0 <= self.p1 and self.p0 + self.p1 < 1):
            raise ValueError("need p0, p1 >= 0 and p0 + p1 < 1")
        if self.a <= 0 or self.b <= 0:
            raise ValueError("Beta parameters must be positive")

    def loglik(self, x: float) -> float:
        if x <= _TOL:
            return math.log(self.p0) if self.p0 > 0 else -math.inf
        if x >= 1.0 - _TOL:
            return math.log(self.p1) if self.p1 > 0 else -math.inf
        return math.log1p(-(self.p0 + self.p1)) + _beta_logpdf(x, self.a, self.b)

    @classmethod
    def fit(cls, samples: Iterable[float], floor: float = 0.01) -> "EmissionModel":
        """Method-of-moments fit; `floor` keeps every component strictly possible."""
        xs = [min(max(float(x), 0.0), 1.0) for x in samples]
        if not xs:
            raise ValueError("no samples")
        n = len(xs)
        zeros = sum(x <= _TOL for x in xs)
        ones = sum(x >= 1.0 - _TOL for x in xs)
        mid = [x for x in xs if _TOL < x < 1.0 - _TOL]
        p0 = max(floor, zeros / n)
        p1 = max(floor, ones / n)
        if p0 + p1 > 1.0 - floor:
            scale = (1.0 - floor) / (p0 + p1)
            p0, p1 = p0 * scale, p1 * scale
        if len(mid) >= 2:
            m = sum(mid) / len(mid)
            v = sum((x - m) ** 2 for x in mid) / (len(mid) - 1)
            v = min(max(v, 1e-4), m * (1 - m) * 0.99)
            k = m * (1 - m) / v - 1.0
            a, b = max(m * k, 0.05), max((1 - m) * k, 0.05)
        else:
            a, b = 1.0, 1.0
        return cls(p0=p0, p1=p1, a=a, b=b)


# Uncalibrated defaults. Replace with `EmissionModel.fit` on Ch. 5 simulation output.
DEFAULT_NORMAL = EmissionModel(p0=0.85, p1=0.005, a=1.0, b=6.0)
DEFAULT_ATTACK = EmissionModel(p0=0.05, p1=0.30, a=2.0, b=2.0)


@dataclass
class SequentialSuspicion:
    """Two-state forward filter for one approach.

    Args:
        normal, attack: emission models of A under each state.
        p_onset: P(normal -> attack) per cycle (prior hazard of an attack starting).
        p_recover: P(attack -> normal) per cycle (attack ending).
        prior: initial P(attack).
    """

    normal: EmissionModel = DEFAULT_NORMAL
    attack: EmissionModel = DEFAULT_ATTACK
    p_onset: float = 0.01
    p_recover: float = 0.05
    prior: float = 0.01
    posterior: float = field(init=False)

    def __post_init__(self) -> None:
        self.posterior = self.prior

    def reset(self) -> None:
        self.posterior = self.prior

    def predict(self) -> float:
        """Prior P(attack) for the next cycle before seeing its evidence."""
        p = self.posterior
        return p * (1.0 - self.p_recover) + (1.0 - p) * self.p_onset

    def update(self, a: float) -> float:
        """Incorporate one cycle's anomaly excess and return P(attack | evidence)."""
        pa = self.predict()
        la, ln = self.attack.loglik(a), self.normal.loglik(a)
        if la == -math.inf and ln == -math.inf:
            return self.posterior
        # log-odds form for numerical stability
        log_odds = math.log(pa) - math.log1p(-pa) + la - ln
        self.posterior = 1.0 / (1.0 + math.exp(-log_odds)) if log_odds > -700 else 0.0
        return self.posterior


ModelSpec = Union[EmissionModel, Mapping[str, EmissionModel]]


def _model_for(spec: ModelSpec, approach: str) -> EmissionModel:
    return spec if isinstance(spec, EmissionModel) else spec[approach]


@dataclass
class IntersectionSuspicion:
    """One `SequentialSuspicion` filter per approach, updated from CQGI excesses.

    `normal` / `attack` may be a single model or a per-approach mapping (low-volume
    approaches have noisier A_i and benefit from their own emission model).
    """

    approaches: Sequence[str]
    normal: ModelSpec = DEFAULT_NORMAL
    attack: ModelSpec = DEFAULT_ATTACK
    p_onset: float = 0.01
    p_recover: float = 0.05
    prior: float = 0.01
    filters: Dict[str, SequentialSuspicion] = field(init=False)

    def __post_init__(self) -> None:
        self.filters = {
            k: SequentialSuspicion(_model_for(self.normal, k), _model_for(self.attack, k),
                                   self.p_onset, self.p_recover, self.prior)
            for k in self.approaches
        }

    def reset(self) -> None:
        for f in self.filters.values():
            f.reset()

    def update(self, excess: Mapping[str, float]) -> Dict[str, float]:
        return {k: self.filters[k].update(excess[k]) for k in self.approaches}

    @property
    def suspicion(self) -> Dict[str, float]:
        return {k: f.posterior for k, f in self.filters.items()}

    def intersection_suspicion(self) -> float:
        """P(at least one approach attacked) assuming independent approach filters."""
        prod = 1.0
        for f in self.filters.values():
            prod *= (1.0 - f.posterior)
        return 1.0 - prod

    def alarm(self, threshold: float = 0.9, approach: Optional[str] = None) -> bool:
        if approach is not None:
            return self.filters[approach].posterior >= threshold
        return self.intersection_suspicion() >= threshold


# =========================================================================== #
# Section 5.2.6 (revised): Gaussian two-mode sequential rule, Eqs. (80)-(86)
# =========================================================================== #
def gaussian_llr(x: float, d: float, sd: float) -> float:
    """Eqs. (81)-(82): log N(x; d, sd^2) - log N(x; 0, sd^2) = (d x - d^2/2) / sd^2."""
    return (d * x - 0.5 * d * d) / (sd * sd)


def mixture_llr(llrs: Sequence[float]) -> float:
    """Eq. (83): Lambda = ln( mean_k exp(Lambda_k) ), equally likely attack modes."""
    m = max(llrs)
    if m == -math.inf:
        return m
    return m + math.log(sum(math.exp(v - m) for v in llrs) / len(llrs))


@dataclass
class GaussianSuspicion:
    """Hidden two-state Markov chain per movement with Gaussian emissions (Eqs. 80-84).

    `update(stats)` takes {channel: (x, d, sd)}: the observed statistic, its design shift
    under attack and its standard deviation under normal operation. With one channel
    this is the single-statistic rule; with q_off = 0 it is the Shiryaev procedure.
    """

    q_on: float = 0.01
    q_off: float = 0.05
    prior: float = 0.01
    posterior: float = field(init=False)

    def __post_init__(self) -> None:
        self.posterior = self.prior

    def reset(self) -> None:
        self.posterior = self.prior

    def predict(self) -> float:
        """Eq. (80)."""
        p = self.posterior
        return (1.0 - self.q_off) * p + self.q_on * (1.0 - p)

    def update(self, stats: Mapping[str, tuple]) -> float:
        """Eqs. (81)-(84); channels with a NaN statistic are skipped."""
        llrs = [gaussian_llr(x, d, sd) for x, d, sd in stats.values()
                if x == x and sd > 0]
        pi = self.predict()
        if not llrs:
            self.posterior = pi
            return pi
        lam = mixture_llr(llrs)
        log_odds = math.log(pi) - math.log1p(-pi) + lam
        log_odds = max(min(log_odds, 700.0), -700.0)
        self.posterior = 1.0 / (1.0 + math.exp(-log_odds))
        return self.posterior


def intersection_probability(p: Mapping[str, float]) -> float:
    """Eq. (86): P(n) = 1 - prod_i (1 - p_i(n))."""
    prod = 1.0
    for v in p.values():
        prod *= (1.0 - v)
    return 1.0 - prod
