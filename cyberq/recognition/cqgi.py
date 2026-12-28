"""Cyberattack Queue Growth Index (CQGI) -- dissertation Chapter 5, Eqs. (60)-(66).

All functions are pure and operate on a single approach unless stated otherwise, so
they can be unit-tested directly against the worked examples in Tables 9-13.

Notation (Table 7 / Table 8)
----------------------------
    Q_i(n)      queue on approach i measured at the end of signal cycle n   [veh]
    lam_i       arrival rate on approach i                                   [veh/s]
    lam_peak_i  normal peak-hour arrival rate on approach i                  [veh/s]
    mu_i        saturation discharge rate of approach i                      [veh/s]
    g_i         effective green time of approach i                           [s]
    C           cycle length                                                 [s]

Note on Eq. (52) vs. Eq. (57)
-----------------------------
Eq. (52) in the proposal writes the per-cycle change as lam*(C - g) - mu*g, which omits
the vehicles that arrive *during* green. Eq. (57) (lam*C - mu*g) is the correct
deterministic (D/D/1) change for a queue that persists through the whole green, and it
is the form used by Table 13. `deterministic_residual_queue` implements Eq. (57) with
the physical constraint that a queue cannot become negative.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Mapping, Optional

Aggregation = Literal["min", "max", "mean"]

_EPS = 1e-12


# --------------------------------------------------------------------------- #
# Approach parameters
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ApproachParams:
    """Known signal/demand parameters of one approach (Assumption 6).

    `lam` is the arrival rate used for the attack-predicted growth (Eq. 61); it is
    estimated from historical data for the current period. `lam_peak` is the normal
    peak-hour arrival rate used for the benchmark (Eq. 64). For the peak-hour analysis
    in Tables 9-13 the two are equal.
    """

    mu: float
    g: float
    lam: float
    lam_peak: Optional[float] = None

    @property
    def lam_peak_or_lam(self) -> float:
        return self.lam if self.lam_peak is None else self.lam_peak

    def capacity_per_cycle(self) -> float:
        """mu_i * g_i -- vehicles that can be discharged in one cycle."""
        return self.mu * self.g


# --------------------------------------------------------------------------- #
# Eq. (57)/(59): deterministic queue evolution
# --------------------------------------------------------------------------- #
def deterministic_residual_queue(q_prev: float, lam: float, mu: float, g: float,
                                 C: float) -> float:
    """Residual queue after one cycle under D/D/1 dynamics (Eq. 57, floored at 0).

    With full service denial (g = 0) this reduces to Eq. (58): q_prev + lam*C.
    """
    return max(0.0, q_prev + lam * C - mu * g)


# --------------------------------------------------------------------------- #
# Eqs. (60)-(65): per-approach quantities
# --------------------------------------------------------------------------- #
def observed_growth(q_now: float, q_prev: float) -> float:
    """Eq. (60): dQ_i(n) = Q_i(n) - Q_i(n-1)."""
    return q_now - q_prev


def attack_predicted_growth(lam: float, C: float) -> float:
    """Eq. (61): dQ_i^attack = lam_i * C (all arrivals forced to wait)."""
    return lam * C


def growth_ratio(dq: float, lam: float, C: float) -> float:
    """Eq. (62): R_i(n) = dQ_i(n) / (lam_i * C).

    Returns 0 when no arrivals are expected (lam*C == 0): the attack signature is
    undefined, so the approach contributes no evidence.
    """
    ref = attack_predicted_growth(lam, C)
    if ref <= _EPS:
        return 0.0
    return dq / ref


def clipped_ratio(r: float) -> float:
    """Eq. (63): R_i*(n) = max(0, min(1, R_i(n)))."""
    return max(0.0, min(1.0, r))


def peak_benchmark(mu: float, g: float, lam_peak: float, C: float) -> float:
    """Eq. (64): R_i^peak = max(0, 1 - mu_i*g_i / (lam_i^peak * C)).

    The largest fraction of the attack-predicted growth that ordinary peak-hour
    oversaturation can explain.
    """
    arrivals = lam_peak * C
    if arrivals <= _EPS:
        return 0.0
    return max(0.0, 1.0 - (mu * g) / arrivals)


def anomaly_excess(r_star: float, r_peak: float) -> float:
    """Eq. (65): A_i(n) = max(0, (R_i* - R_i^peak) / (1 - R_i^peak)).

    If R_i^peak == 1 the approach receives no service even in normal operation, so any
    growth is explainable and the excess is defined as 0.
    """
    denom = 1.0 - r_peak
    if denom <= _EPS:
        return 0.0
    return max(0.0, (r_star - r_peak) / denom)


# --------------------------------------------------------------------------- #
# Per-cycle evaluation across approaches
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ApproachResult:
    dq: float
    r: float
    r_star: float
    r_peak: float
    a: float


@dataclass(frozen=True)
class CQGIResult:
    approaches: Dict[str, ApproachResult]
    cqgi: float
    aggregation: Aggregation

    @property
    def excess(self) -> Dict[str, float]:
        """Per-approach anomaly excess A_i(n) -- the input to the Ch. 6 trust index."""
        return {k: v.a for k, v in self.approaches.items()}

    @property
    def most_anomalous(self) -> str:
        """Approach with the largest A_i(n) (Sec. 7.3: localise the anomaly)."""
        return max(self.approaches, key=lambda k: self.approaches[k].a)


def aggregate(values: Mapping[str, float], how: Aggregation) -> float:
    """Combine per-approach A_i into the intersection CQGI (Eq. 66).

    The proposal text says "the minimum ... across the approach(es)". The minimum only
    fires when *every* approach is anomalous (e.g. full blockage, uniform green cut);
    a single starved approach gives CQGI = 0. "max" flags any anomalous approach. Both
    are exposed so the choice can be evaluated empirically in Ch. 5.
    """
    vals = list(values.values())
    if not vals:
        return 0.0
    if how == "min":
        return min(vals)
    if how == "max":
        return max(vals)
    if how == "mean":
        return sum(vals) / len(vals)
    raise ValueError(f"unknown aggregation {how!r}")


def evaluate_cycle(q_prev: Mapping[str, float], q_now: Mapping[str, float],
                   params: Mapping[str, ApproachParams], C: float,
                   aggregation: Aggregation = "min") -> CQGIResult:
    """Compute Eqs. (60)-(66) for one cycle given queues at the ends of cycles n-1, n."""
    out: Dict[str, ApproachResult] = {}
    for name, p in params.items():
        dq = observed_growth(q_now[name], q_prev[name])
        r = growth_ratio(dq, p.lam, C)
        r_star = clipped_ratio(r)
        r_peak = peak_benchmark(p.mu, p.g, p.lam_peak_or_lam, C)
        out[name] = ApproachResult(dq=dq, r=r, r_star=r_star, r_peak=r_peak,
                                   a=anomaly_excess(r_star, r_peak))
    return CQGIResult(approaches=out,
                      cqgi=aggregate({k: v.a for k, v in out.items()}, aggregation),
                      aggregation=aggregation)


def evaluate_growth(dq: Mapping[str, float], params: Mapping[str, ApproachParams],
                    C: float, aggregation: Aggregation = "min") -> CQGIResult:
    """Same as `evaluate_cycle` but from observed growth dQ_i directly (Tables 10-13)."""
    zeros = {k: 0.0 for k in dq}
    return evaluate_cycle(zeros, dq, params, C, aggregation)


@dataclass
class CQGITracker:
    """Stateful per-cycle CQGI computation from successive queue measurements.

    Call `update(queues)` once per cycle with the queue measured at the end of that
    cycle (the same measurement instant each cycle). The first call only stores the
    baseline and returns None.
    """

    params: Mapping[str, ApproachParams]
    C: float
    aggregation: Aggregation = "min"
    _prev: Optional[Dict[str, float]] = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        self._prev = None

    def update(self, queues: Mapping[str, float]) -> Optional[CQGIResult]:
        now = {k: float(queues[k]) for k in self.params}
        prev, self._prev = self._prev, now
        if prev is None:
            return None
        return evaluate_cycle(prev, now, self.params, self.C, self.aggregation)


# =========================================================================== #
# Section 5.2 (revised): movement-level index under adaptive control
# Equation numbers refer to Ch5_Section5.2_Methodology_revised_v3.docx.
# Convention: g_i(n) is the *slot* (green + yellow + all-red) and mu_i is calibrated
# per slot second, so lost time is absorbed in mu_i and L = 0 in Eq. (54).
# =========================================================================== #
def equisaturation_share(y: Mapping[str, float], lost_frac: float = 0.0
                         ) -> Dict[str, float]:
    """(1 - L/C) * y_i / Y for split phasing, where every movement is critical."""
    Y = sum(y.values())
    if Y <= _EPS:
        n = max(len(y), 1)
        return {k: (1.0 - lost_frac) / n for k in y}
    return {k: (1.0 - lost_frac) * v / Y for k, v in y.items()}


def reference_share(lam_bar: Mapping[str, float], mu: Mapping[str, float],
                    c: Mapping[str, float], g_min_slot: Mapping[str, float],
                    C_bar: float, lost_frac: float = 0.0) -> Dict[str, float]:
    """Eq. (54): sigma_ref_i = max(g_min/C_bar, c_i (1 - L/C_bar) y_i / Y), y_i = lam_bar_i/mu_i.

    lam_bar_i is the detector-measured arrival rate (trusted), never the CV feed.
    """
    y = {k: lam_bar[k] / mu[k] for k in lam_bar}
    eq = equisaturation_share(y, lost_frac)
    return {k: max(g_min_slot[k] / C_bar, c[k] * eq[k]) for k in y}


def signed_excess(dq: float, lam: float, C_n: float, mu: float, sigma_ref: float,
                  lam_peak: float) -> float:
    """Eqs. (64)-(66) with variable cycle: e_i(n) = (min(1,R) - R_peak)/(1 - R_peak).

    R = dQ / (lam * C_i(n)); R_peak = max(0, 1 - mu sigma_ref / lam_peak).
    """
    ref = lam * C_n
    R = dq / ref if ref > _EPS else 0.0
    Rp = max(0.0, 1.0 - mu * sigma_ref / lam_peak) if lam_peak > _EPS else 0.0
    denom = 1.0 - Rp
    if denom <= _EPS:
        return 0.0
    return (min(1.0, R) - Rp) / denom


def demand_to_benchmark(lam: float, lam_peak: float, mu: float, sigma_ref: float) -> float:
    """Eq. (71): rho_i = lam / max(lam_peak, mu sigma_ref)."""
    return lam / max(lam_peak, mu * sigma_ref, _EPS)


def noise_level(lam_peak: float, C_n: float, mu: float, g_ref: float, tau: float,
                kappa: float = 1.0) -> float:
    """Eq. (76): s_i = sqrt(a_i + tau_i^2), a_i = kappa lam_peak C_i(n) / (mu g_ref)^2."""
    cap = mu * g_ref
    a = kappa * lam_peak * C_n / (cap * cap) if cap > _EPS else 0.0
    return (a + tau * tau) ** 0.5


def unjustified_green(g: float, g_ref: float, discharged: float, mu: float) -> float:
    """Eq. (79): v_i(n) = min(g/g_ref - 1, (g - D/mu)/g_ref)."""
    if g_ref <= _EPS:
        return 0.0
    return min(g / g_ref - 1.0, (g - discharged / mu) / g_ref)


def green_ratio(g: float, g_ref: float) -> float:
    """Eq. (88): phi_i(n) = g / g_ref."""
    return g / g_ref if g_ref > _EPS else float("nan")


def green_utilization(discharged: float, mu: float, g: float) -> float:
    """Eq. (89): eta_i(n) = D / (mu g)."""
    cap = mu * g
    return discharged / cap if cap > _EPS else float("nan")


def feed_inconsistency(q_hat: float, q: float) -> float:
    """Eq. (90), queue form for queue spoofing: |Q_hat - Q| / Q at green onset (Q >= 1)."""
    return abs(q_hat - q) / max(q, 1.0)


def feed_noise_level(theta: float, lam: float, C_n: float) -> float:
    """Normal level of the feed inconsistency, eps_bar ~ sqrt((1-theta)/(theta lam C))."""
    if theta <= 0:
        return float("inf")
    n = max(lam * C_n, _EPS)
    return ((1.0 - theta) / (theta * n)) ** 0.5


def clearance_reference(q: float, sat: float, lam: float, g_min: float, g_max: float,
                        censored: bool = False) -> float:
    """Reference green for the unjustified green (Option A of the S2 study).

    The effective green needed to clear the queue that the trusted roadside sensor
    sees at green onset, while vehicles keep arriving: q / (s - lam), bounded by the
    minimum and maximum effective green. If the queue runs past the sensor's range
    (`censored`), its length is unknown and the reference is set to g_max, so no green
    on that movement can count as unjustified.
    """
    if censored:
        return g_max
    rate = max(sat - lam, 0.2 * sat)
    return min(g_max, max(g_min, q / rate))
