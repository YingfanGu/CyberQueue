"""Per-approach demand (arrival rates lam_i) written as SUMO flows."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Sequence

from cyberq.scenarios.single_4leg import APPROACHES, TURNS, in_edge, out_edge

DEFAULT_TURN_SHARES = {"L": 0.1, "T": 0.8, "R": 0.1}


@dataclass(frozen=True)
class DemandPeriod:
    begin: float
    end: float
    lam: Mapping[str, float]  # veh/s per approach


@dataclass(frozen=True)
class VehicleType:
    """SUMO car-following parameters; `tau` is the main lever on saturation flow."""
    id: str = "car"
    accel: float = 2.6
    decel: float = 4.5
    sigma: float = 0.5
    tau: float = 1.0
    length: float = 5.0
    min_gap: float = 2.5


def write_routes(path: str | Path, periods: Sequence[DemandPeriod],
                 turn_shares: Mapping[str, float] = DEFAULT_TURN_SHARES,
                 poisson: bool = True, vtype: VehicleType = VehicleType()) -> Path:
    """Write flows. With `poisson`, headways are exponential (period="exp(rate)")."""
    total = sum(turn_shares.values())
    shares = {m: s / total for m, s in turn_shares.items()}
    lines = ['<routes>',
             f'  <vType id="{vtype.id}" accel="{vtype.accel}" decel="{vtype.decel}" '
             f'sigma="{vtype.sigma}" tau="{vtype.tau}" length="{vtype.length}" '
             f'minGap="{vtype.min_gap}"/>']
    flows = []
    for k, p in enumerate(periods):
        for a in APPROACHES:
            lam = float(p.lam.get(a, 0.0))
            for move, share in shares.items():
                rate = lam * share
                if rate <= 0:
                    continue
                dest = TURNS[a][move]
                timing = (f'period="exp({rate:.6f})"' if poisson
                          else f'vehsPerHour="{rate * 3600:.3f}"')
                flows.append((p.begin,
                              f'  <flow id="p{k}_{a}{move}" type="{vtype.id}" '
                              f'begin="{p.begin}" end="{p.end}" {timing} '
                              f'from="{in_edge(a)}" to="{out_edge(dest)}" '
                              f'departLane="best" departSpeed="max"/>'))
    lines += [f for _, f in sorted(flows, key=lambda x: x[0])]
    lines.append('</routes>')
    out = Path(path)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def scale(lam: Mapping[str, float], factor: float) -> Dict[str, float]:
    return {k: v * factor for k, v in lam.items()}
