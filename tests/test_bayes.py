import pytest

from cyberq.recognition.bayes import (
    EmissionModel, IntersectionSuspicion, SequentialSuspicion,
)


def test_normal_evidence_keeps_suspicion_low():
    f = SequentialSuspicion()
    for _ in range(50):
        f.update(0.0)
    assert f.posterior < 0.01


def test_reduced_green_evidence_accumulates():
    f = SequentialSuspicion()
    posts = [f.update(0.5) for _ in range(5)]
    assert all(b >= a for a, b in zip(posts, posts[1:]))  # monotone accumulation
    assert posts[0] < 0.9 <= posts[2]  # needs a few cycles, alarms within 3


def test_blockage_alarms_fast():
    f = SequentialSuspicion()
    assert f.update(1.0) > 0.5
    assert f.update(1.0) > 0.95


def test_isolated_spike_does_not_alarm():
    f = SequentialSuspicion()
    f.update(0.0)
    f.update(0.3)
    assert f.posterior < 0.9
    for _ in range(5):
        f.update(0.0)
    assert f.posterior < 0.05


def test_recovery_after_attack_ends():
    f = SequentialSuspicion()
    for _ in range(5):
        f.update(1.0)
    for _ in range(10):
        f.update(0.0)
    assert f.posterior < 0.1


def test_intersection_localises_attack():
    s = IntersectionSuspicion(["N", "S", "E", "W"])
    for _ in range(4):
        s.update({"N": 1.0, "S": 0.0, "E": 0.0, "W": 0.0})
    sus = s.suspicion
    assert sus["N"] > 0.95 and max(sus["S"], sus["E"], sus["W"]) < 0.01
    assert s.alarm() and s.alarm(approach="N") and not s.alarm(approach="E")


def test_fit_recovers_masses():
    samples = [0.0] * 80 + [1.0] * 5 + [0.1, 0.2, 0.15, 0.05, 0.3] * 3
    m = EmissionModel.fit(samples)
    assert m.p0 == pytest.approx(0.8, abs=0.01)
    assert m.p1 == pytest.approx(0.05, abs=0.01)
    assert m.a / (m.a + m.b) == pytest.approx(0.16, abs=0.02)


def test_invalid_models_rejected():
    with pytest.raises(ValueError):
        EmissionModel(p0=0.6, p1=0.5, a=1, b=1)
    with pytest.raises(ValueError):
        EmissionModel(p0=0.1, p1=0.1, a=0, b=1)
