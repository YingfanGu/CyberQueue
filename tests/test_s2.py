"""Tests for the S2 study: CV feed, adaptive controller, queue spoofing and the
revised Section 5.2 statistics and decision rule."""
import math

import pytest

from cyberq.attacks import QueueSpoof
from cyberq.control import AdaptiveParams, QueueAdaptiveController
from cyberq.recognition.bayes import (
    GaussianSuspicion, gaussian_llr, intersection_probability, mixture_llr,
)
from cyberq.recognition.cqgi import (
    clearance_reference, equisaturation_share, feed_noise_level, noise_level,
    reference_share, signed_excess, unjustified_green,
)
from cyberq.sim.cv_feed import evls_queue, is_equipped


# ----------------------------------------------------------------- CV feed
def test_evls_queue_counts_every_position_in_front_of_last_stopped():
    assert evls_queue([], 7.5) == 0.0
    assert evls_queue([7.0], 7.5) == 1.0
    # fronts at 0, 7.5, ..., 37.5 m: the vehicle at 37.5 m is 6th in line
    assert evls_queue([7.0, 37.5, 20.0], 7.5) == 6.0
    assert evls_queue([37.4], 7.5) == 5.0


def test_equipage_is_reproducible_and_matches_rate():
    ids = [f"p0_NT.{k}" for k in range(4000)]
    a = [is_equipped(v, 0.25, seed=3) for v in ids]
    assert a == [is_equipped(v, 0.25, seed=3) for v in ids]
    assert abs(sum(a) / len(a) - 0.25) < 0.03
    assert all(is_equipped(v, 1.0, 0) for v in ids[:10])
    assert not any(is_equipped(v, 0.0, 0) for v in ids[:10])


# ----------------------------------------------------------------- controller
def test_controller_green_clears_believed_queue_within_bounds():
    ctl = QueueAdaptiveController(AdaptiveParams(mu={"W": 0.5}, lam={"W": 0.1},
                                                 g_min=7, g_max=60, order=("W",)))
    assert ctl.green_for("W", 0) == 7            # no queue -> minimum green
    assert ctl.green_for("W", 8) == 20           # 8 / (0.5 - 0.1) = 20 s
    assert ctl.green_for("W", 1000) == 60        # capped at maximum green
    assert ctl.slot_for("W", 8) == 24            # + yellow 3 + all-red 1


def test_queue_spoof_only_inflates_target_inside_window():
    atk = QueueSpoof(start=100, end=200, target="W", phantom=10)
    assert atk.transform("W", 150, 3) == 13
    assert atk.transform("N", 150, 3) == 3
    assert atk.transform("W", 50, 3) == 3
    assert atk.transform("W", 200, 3) == 3
    assert atk.feasible(0.9) and not atk.feasible(0.95)


# ----------------------------------------------------------------- Eq. (54)
def test_reference_share_is_equisaturation_without_floor():
    lam = {"N": 0.13, "S": 0.12, "E": 0.06, "W": 0.055}
    mu = {k: 0.48 for k in lam}
    eq = equisaturation_share({k: lam[k] / mu[k] for k in lam}, lost_frac=0.2)
    assert sum(eq.values()) == pytest.approx(0.8)
    ref = reference_share(lam, mu, {k: 1.0 for k in lam}, {k: 0.0 for k in lam},
                          C_bar=100.0, lost_frac=0.2)
    assert ref == pytest.approx(eq)
    # minimum-green floor binds for a movement with almost no demand
    ref2 = reference_share({**lam, "W": 1e-6}, mu, {k: 1.0 for k in lam},
                           {k: 6.0 for k in lam}, C_bar=100.0, lost_frac=0.2)
    assert ref2["W"] == pytest.approx(0.06)


# ----------------------------------------------------------------- Proposition 2
@pytest.mark.parametrize("delta", [0.0, 0.25, 0.5, 1.0])
def test_signed_excess_equals_removed_share_at_peak(delta):
    mu, s_ref, C = 0.45, 55 / 160, 160.0
    lam_peak = 0.28                      # oversaturated at peak
    dq = lam_peak * C - mu * (1 - delta) * s_ref * C
    assert signed_excess(dq, lam_peak, C, mu, s_ref, lam_peak) == pytest.approx(delta)


def test_signed_excess_below_peak_matches_closed_form():
    mu, s_ref, C, lam_peak = 0.45, 0.3, 120.0, 0.2
    lam, delta = 0.18, 0.5
    dq = lam * C - mu * (1 - delta) * s_ref * C
    rho = lam / max(lam_peak, mu * s_ref)
    assert signed_excess(dq, lam, C, mu, s_ref, lam_peak) == pytest.approx(
        1 - (1 - delta) / rho)


def test_noise_level_reduces_to_arrival_term_for_fixed_time():
    s = noise_level(lam_peak=0.28, C_n=160, mu=0.45, g_ref=55, tau=0.0)
    assert s == pytest.approx(math.sqrt(0.28 * 160) / (0.45 * 55))
    assert noise_level(0.28, 160, 0.45, 55, tau=0.3) > s


# ----------------------------------------------------------------- Eq. (79), Option A
def test_unjustified_green_worked_example():
    # Section 5.2.6: 10 s reference extended to 30 s, two vehicles at 0.5 veh/s -> v = 2
    assert unjustified_green(30, 10, 2, 0.5) == pytest.approx(2.0)
    # green extended for a genuine demand increase is used -> v = 0
    assert unjustified_green(30, 10, 15, 0.5) == pytest.approx(0.0)
    # incident: green at its reference, nothing moves -> v = 0
    assert unjustified_green(10, 10, 0, 0.5) == pytest.approx(0.0)


def test_clearance_reference_bounds_and_censoring():
    assert clearance_reference(0, 0.5, 0.1, 6, 59) == 6
    assert clearance_reference(8, 0.5, 0.1, 6, 59) == pytest.approx(20)
    assert clearance_reference(500, 0.5, 0.1, 6, 59) == 59
    assert clearance_reference(3, 0.5, 0.1, 6, 59, censored=True) == 59


def test_feed_noise_level():
    assert feed_noise_level(0.5, 0.1, 100) == pytest.approx(math.sqrt(0.5 / 5))
    assert feed_noise_level(0.0, 0.1, 100) == math.inf


# ----------------------------------------------------------------- Eqs. (80)-(86)
def test_gaussian_llr_and_mixture():
    assert gaussian_llr(0.25, 0.25, 0.5) == pytest.approx(0.125)
    assert mixture_llr([1.0, 1.0]) == pytest.approx(1.0)
    assert mixture_llr([0.0, math.log(3.0)]) == pytest.approx(math.log(2.0))


def test_single_channel_without_recovery_is_shiryaev():
    xs = [0.1, -0.2, 0.4, 0.3, 0.5]
    d, sd, q = 0.25, 0.3, 0.02
    f = GaussianSuspicion(q_on=q, q_off=0.0, prior=0.0)
    # Shiryaev statistic R_n = (R_{n-1} + 1) * LR_n / (1 - q)  (Veeravalli & Banerjee)
    # relates to the posterior through p/(1-p) = q R / (1 - q) ... check via odds form
    p = 0.0
    for x in xs:
        pi = p + q * (1 - p)
        odds = pi / (1 - pi) * math.exp(gaussian_llr(x, d, sd))
        p = odds / (1 + odds)
        assert f.update({"e": (x, d, sd)}) == pytest.approx(p)


def test_recovery_lets_suspicion_decay_and_nan_is_skipped():
    f = GaussianSuspicion(q_on=0.01, q_off=0.2)
    for _ in range(10):
        f.update({"v": (2.0, 0.5, 0.3)})
    high = f.posterior
    assert high > 0.99
    for _ in range(10):
        f.update({"v": (float("nan"), 0.5, 0.3)})   # no evidence: prediction only
    assert f.posterior < high


def test_intersection_probability():
    assert intersection_probability({"N": 0.5, "S": 0.5}) == pytest.approx(0.75)


# ----------------------------------------------------------------- SUMO smoke
def test_adaptive_run_smoke(tmp_path):
    pytest.importorskip("pandas")
    try:
        from cyberq.sim.sumo import binary
        binary("sumo")
    except Exception:
        pytest.skip("SUMO not available")
    from cyberq.scenarios.single_4leg import Geometry, build
    from cyberq.sim.demand import DemandPeriod, write_routes
    from cyberq.sim.runner import AdaptiveRunConfig, run_adaptive
    sc = build(tmp_path, Geometry(approach_length=600.0, exit_length=600.0))
    lam = {"N": 0.12, "S": 0.11, "E": 0.05, "W": 0.045}
    routes = write_routes(tmp_path / "r.rou.xml", [DemandPeriod(0, 700, lam)])
    ctl = QueueAdaptiveController(AdaptiveParams(mu={a: 0.48 for a in lam}, lam=lam))
    df = run_adaptive(AdaptiveRunConfig(
        sc, routes, 600, ctl, theta=0.5, seed=1,
        attacks=[QueueSpoof(start=300, end=600, target="W", phantom=20)]))
    need = {"cycle_len", "slot", "q_start", "queue", "q_start_cam", "q_start_cens",
            "discharged", "arrived", "q_hat", "q_hat_genuine", "attack", "role"}
    assert need <= set(df.columns)
    # a cycle is labelled attacked if it overlaps the window; its green was falsified
    # only if the decision at its onset fell inside the window
    w = df[(df.approach == "W") & (df.t_start >= 300)]
    assert len(w) and (w.q_hat == w.q_hat_genuine + 20).all()
    assert set(df.loc[df.attack == 1, "role"]) <= {"favored", "starved"}
    assert (df.cycle_len > 0).all()
