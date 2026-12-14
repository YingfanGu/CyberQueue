import pandas as pd
import pytest

from cyberq.attacks import Blockage, ReducedGreen
from cyberq.recognition.cqgi import ApproachParams
from cyberq.recognition.pipeline import cqgi_frame
from cyberq.sim.signal import SignalPlan

SLOTS = {"N": 55, "S": 55, "E": 25, "W": 25}
LINKS = {"N": [0, 1], "S": [2, 3], "E": [4], "W": [5]}


def test_split_phase_plan_matches_table9():
    plan = SignalPlan.split_phase(SLOTS)
    assert plan.cycle == 160
    assert plan.slot_lengths() == {"N": 55, "S": 55, "E": 25, "W": 25}
    tm = plan.timing()
    assert (tm["S"].start, tm["W"].end) == (55, 160)


def test_state_strings():
    plan = SignalPlan.split_phase(SLOTS)
    assert plan.state_at(0, LINKS, 6) == "GGrrrr"
    assert plan.state_at(52, LINKS, 6) == "yyrrrr"   # N yellow 51-54
    assert plan.state_at(54.5, LINKS, 6) == "rrrrrr"  # N all-red
    assert plan.state_at(140, LINKS, 6) == "rrrrrG"


def test_reduced_green_keeps_cycle_and_slots():
    plan = SignalPlan.split_phase(SLOTS)
    red = plan.with_green_scaled(0.5, ["N"])
    assert red.cycle == plan.cycle
    assert red.slot_lengths() == plan.slot_lengths()
    assert red.slots[0].green == pytest.approx(25.5)
    assert red.slots[1].green == plan.slots[1].green


def test_attack_windows():
    plan = SignalPlan.split_phase(SLOTS)
    rg = ReducedGreen(start=160, end=480, beta=0.5)
    assert rg.transform_plan(plan, 0) is plan
    assert rg.transform_plan(plan, 160).slots[0].green == pytest.approx(25.5)
    assert rg.transform_plan(plan, 480) is plan
    blk = Blockage(start=10, end=20)
    assert blk.override_state(15, "GGrr") == "rrrr"
    assert blk.override_state(25, "GGrr") is None


def _frame(dq_seq, discharged_seq):
    q, rows = 100.0, []
    for n, (dq, d) in enumerate(zip([0.0] + dq_seq, [0] + discharged_seq)):
        q += dq
        rows.append({"cycle": n, "approach": "N", "queue": q, "discharged": d,
                     "attack_frac": 0.0})
    return pd.DataFrame(rows)


P = {"N": ApproachParams(mu=0.45, g=55, lam=0.28, lam_peak=0.28)}


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_conservation_variant_equals_discharge_deficit(beta):
    cap = 0.45 * 55
    D = beta * cap
    dq = 44.8 - D                      # persistent queue at peak demand
    f = cqgi_frame(_frame([dq], [D]), P, 160, arrivals="conservation")
    assert f["A"].iloc[-1] == pytest.approx(1 - beta, abs=1e-9)


def test_conservation_variant_explains_demand_surge():
    # 60 arrivals (above peak 44.8), full capacity discharged: normal, not an attack
    cap = 0.45 * 55
    f = cqgi_frame(_frame([60 - cap], [cap]), P, 160, arrivals="conservation")
    assert f["A"].iloc[-1] == pytest.approx(0.0, abs=1e-9)
    # the proposal's historical form flags the same surge
    f2 = cqgi_frame(_frame([60 - cap], [cap]), P, 160, arrivals="historical")
    assert f2["A"].iloc[-1] > 0.3


def test_period_benchmark_is_stricter_off_peak():
    off = {"N": ApproachParams(mu=0.45, g=55, lam=0.112, lam_peak=0.28)}
    dq = 0.112 * 160 - 0.5 * 0.45 * 55   # half green, off-peak: grows ~5.6/cycle
    peak_b = cqgi_frame(_frame([dq], [12]), off, 160, benchmark="peak")
    period_b = cqgi_frame(_frame([dq], [12]), off, 160, benchmark="period")
    assert peak_b["A"].iloc[-1] == 0.0
    assert period_b["A"].iloc[-1] > 0.2
