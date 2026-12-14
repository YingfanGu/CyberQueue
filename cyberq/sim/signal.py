"""Split-phase signal plans: one protected phase per approach.

Table 9 uses C = 160 s with g = 55/55/25/25 s for N/S/E/W, which sums exactly to C,
i.e. each approach is served alone (split phasing). Each approach's *slot* of length
g_i is displayed as green + yellow + all-red. CQGI uses the slot length as g_i and a
saturation rate mu_i calibrated in simulation so that mu_i * g_i is the measured
per-cycle discharge capacity.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

YELLOW = 3.0
ALL_RED = 1.0


@dataclass(frozen=True)
class Slot:
    approach: str
    green: float
    yellow: float = YELLOW
    all_red: float = ALL_RED

    @property
    def length(self) -> float:
        return self.green + self.yellow + self.all_red


@dataclass(frozen=True)
class SlotTiming:
    start: float
    green_end: float
    yellow_end: float
    end: float


@dataclass(frozen=True)
class SignalPlan:
    slots: Tuple[Slot, ...]

    @classmethod
    def split_phase(cls, slot_lengths: Mapping[str, float],
                    order: Sequence[str] = ("N", "S", "E", "W"),
                    yellow: float = YELLOW, all_red: float = ALL_RED) -> "SignalPlan":
        """Build a plan from slot lengths g_i (Table 9 style)."""
        slots = []
        for a in order:
            g = float(slot_lengths[a])
            if g < yellow + all_red:
                raise ValueError(f"slot for {a} shorter than yellow+all-red")
            slots.append(Slot(a, g - yellow - all_red, yellow, all_red))
        return cls(tuple(slots))

    @property
    def cycle(self) -> float:
        return sum(s.length for s in self.slots)

    @property
    def approaches(self) -> List[str]:
        return [s.approach for s in self.slots]

    def slot_lengths(self) -> Dict[str, float]:
        return {s.approach: s.length for s in self.slots}

    def timing(self) -> Dict[str, SlotTiming]:
        t, out = 0.0, {}
        for s in self.slots:
            out[s.approach] = SlotTiming(t, t + s.green, t + s.green + s.yellow,
                                         t + s.length)
            t += s.length
        return out

    def with_green_scaled(self, beta: float,
                          approaches: Optional[Iterable[str]] = None) -> "SignalPlan":
        """Reduced-green attack (Eq. 67): displayed green *= beta, cycle kept constant.

        The removed green becomes extra all-red inside the same slot, so the slot
        boundaries -- and therefore the measurement instants -- do not move.
        """
        targets = set(self.approaches if approaches is None else approaches)
        new = []
        for s in self.slots:
            if s.approach in targets:
                g = max(0.0, s.green * beta)
                new.append(replace(s, green=g, all_red=s.all_red + (s.green - g)))
            else:
                new.append(s)
        return SignalPlan(tuple(new))

    def state_at(self, t_in_cycle: float, link_indices: Mapping[str, Sequence[int]],
                 n_links: int) -> str:
        """SUMO red/yellow/green state string at time `t_in_cycle` in [0, cycle)."""
        state = ["r"] * n_links
        for a, tm in self.timing().items():
            if tm.start <= t_in_cycle < tm.green_end:
                ch = "G"
            elif tm.green_end <= t_in_cycle < tm.yellow_end:
                ch = "y"
            else:
                continue
            for i in link_indices[a]:
                state[i] = ch
        return "".join(state)
