"""Acceptance tests: reproduce the worked examples in dissertation Tables 9-13."""
import pytest

from cyberq.recognition.cqgi import (
    ApproachParams, CQGITracker, aggregate, deterministic_residual_queue,
    evaluate_growth, peak_benchmark,
)

C = 160.0
MU = 0.45
G = {"N": 55.0, "S": 55.0, "E": 25.0, "W": 25.0}
LAM = {"N": 0.28, "S": 0.26, "E": 0.09, "W": 0.08}
PARAMS = {k: ApproachParams(mu=MU, g=G[k], lam=LAM[k], lam_peak=LAM[k]) for k in G}
TOL = 1e-3  # tables are rounded to three decimals


def test_table9_peak_benchmark():
    expected = {"N": 0.447, "S": 0.405, "E": 0.219, "W": 0.121}
    for k, p in PARAMS.items():
        assert p.capacity_per_cycle() == pytest.approx({"N": 24.75, "S": 24.75,
                                                        "E": 11.25, "W": 11.25}[k])
        assert peak_benchmark(p.mu, p.g, p.lam_peak, C) == pytest.approx(expected[k], abs=TOL)


def test_table10_undersaturated_is_normal():
    res = evaluate_growth({"N": 0.3, "S": -0.2, "E": 0.1, "W": -0.1}, PARAMS, C)
    expected_r_star = {"N": 0.007, "S": 0.0, "E": 0.007, "W": 0.0}
    for k, v in res.approaches.items():
        assert v.r_star == pytest.approx(expected_r_star[k], abs=TOL)
        assert v.a == 0.0
    assert res.cqgi == 0.0


def test_table11_peak_oversaturation_is_normal():
    res = evaluate_growth({"N": 20.0, "S": 16.8, "E": 3.15, "W": 1.55}, PARAMS, C)
    expected_r_star = {"N": 0.446, "S": 0.404, "E": 0.219, "W": 0.121}
    for k, v in res.approaches.items():
        assert v.r_star == pytest.approx(expected_r_star[k], abs=TOL)
        assert v.a == pytest.approx(0.0, abs=1e-9)
    assert res.cqgi == pytest.approx(0.0, abs=1e-9)


def test_table12_blockage_is_full_attack():
    dq = {k: LAM[k] * C for k in G}  # 44.8, 41.6, 14.4, 12.8
    assert dq == pytest.approx({"N": 44.8, "S": 41.6, "E": 14.4, "W": 12.8})
    res = evaluate_growth(dq, PARAMS, C)
    for v in res.approaches.values():
        assert v.r_star == pytest.approx(1.0)
        assert v.a == pytest.approx(1.0)
    assert res.cqgi == pytest.approx(1.0)


def test_table13_reduced_green_half():
    beta = 0.5
    dq = {k: LAM[k] * C - MU * beta * G[k] for k in G}
    assert dq == pytest.approx({"N": 32.425, "S": 29.225, "E": 8.775, "W": 7.175})
    res = evaluate_growth(dq, PARAMS, C)
    expected_r_star = {"N": 0.724, "S": 0.702, "E": 0.610, "W": 0.561}
    for k, v in res.approaches.items():
        assert v.r_star == pytest.approx(expected_r_star[k], abs=TOL)
        assert v.a == pytest.approx(0.5, abs=2e-3)
    assert res.cqgi == pytest.approx(0.50, abs=2e-3)


@pytest.mark.parametrize("beta", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_reduced_green_closed_form(beta):
    """At peak demand, A_i = 1 - beta exactly (Table 13's 0.501/0.499 are rounding)."""
    dq = {k: LAM[k] * C - MU * beta * G[k] for k in G}
    res = evaluate_growth(dq, PARAMS, C)
    for v in res.approaches.values():
        assert v.a == pytest.approx(1.0 - beta, abs=1e-12)


def test_single_starved_approach_aggregation():
    """Sec. 6.3: min-aggregation misses single-approach starvation; max does not."""
    dq = {"N": 44.8, "S": 16.8, "E": 3.15, "W": 1.55}  # only N fully denied
    assert evaluate_growth(dq, PARAMS, C, "min").cqgi == pytest.approx(0.0, abs=1e-9)
    res_max = evaluate_growth(dq, PARAMS, C, "max")
    assert res_max.cqgi == pytest.approx(1.0)
    assert res_max.most_anomalous == "N"


def test_aggregate_options():
    vals = {"a": 0.2, "b": 0.6}
    assert aggregate(vals, "min") == 0.2
    assert aggregate(vals, "max") == 0.6
    assert aggregate(vals, "mean") == pytest.approx(0.4)
    with pytest.raises(ValueError):
        aggregate(vals, "median")


def test_deterministic_queue_model():
    # Eq. (58): full denial adds lam*C
    assert deterministic_residual_queue(10.0, 0.28, 0.45, 0.0, C) == pytest.approx(54.8)
    # Eq. (57): peak oversaturation
    assert deterministic_residual_queue(10.0, 0.28, 0.45, 55.0, C) == pytest.approx(30.05)
    # undersaturated: queue clears, never negative
    assert deterministic_residual_queue(0.0, 0.05, 0.45, 55.0, C) == 0.0


def test_tracker_matches_batch():
    tracker = CQGITracker(PARAMS, C)
    q0 = {"N": 5.0, "S": 4.0, "E": 1.0, "W": 0.0}
    assert tracker.update(q0) is None
    q1 = {k: q0[k] + LAM[k] * C for k in G}  # blockage
    res = tracker.update(q1)
    assert res is not None and res.cqgi == pytest.approx(1.0)


def test_zero_demand_and_zero_service_edge_cases():
    p = {"X": ApproachParams(mu=0.45, g=0.0, lam=0.1)}  # never served normally
    assert evaluate_growth({"X": 16.0}, p, C).cqgi == 0.0
    p2 = {"X": ApproachParams(mu=0.45, g=30.0, lam=0.0)}  # no expected arrivals
    assert evaluate_growth({"X": 3.0}, p2, C).cqgi == 0.0
