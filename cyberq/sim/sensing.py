"""Trusted roadside sensing channel (Assumption 4).

Queue = number of halting vehicles on the approach's E2 detector (E2 halting threshold:
speed < 5 km/h). Discharges and arrivals are cumulative counts from E1 loops; a vehicle
is counted the first step it appears on a loop (vehicles pass each loop once, so
comparing with the previous step's IDs is sufficient).
"""
from __future__ import annotations

from typing import Dict, Iterable, Mapping, Set


class RoadsideSensors:
    def __init__(self, traci, detector_ids: Mapping[str, Mapping[str, str]]):
        self.traci = traci
        self.ids = {a: dict(d) for a, d in detector_ids.items()}
        self._prev_stop: Dict[str, Set[str]] = {a: set() for a in self.ids}
        self._prev_entry: Dict[str, Set[str]] = {a: set() for a in self.ids}
        self.discharged: Dict[str, int] = {a: 0 for a in self.ids}
        self.arrived: Dict[str, int] = {a: 0 for a in self.ids}
        self._prev_adv: Dict[str, Set[str]] = {a: set() for a in self.ids}
        self.advance: Dict[str, int] = {a: 0 for a in self.ids}

    @property
    def approaches(self) -> Iterable[str]:
        return self.ids.keys()

    def queue(self, a: str) -> int:
        return int(self.traci.lanearea.getLastStepHaltingNumber(self.ids[a]["queue"]))

    def queues(self) -> Dict[str, int]:
        return {a: self.queue(a) for a in self.ids}

    def camera_queue(self, a: str) -> int:
        """Halting vehicles inside the short-range camera zone (realistic sensor)."""
        return int(self.traci.lanearea.getLastStepHaltingNumber(self.ids[a]["cam"]))

    def camera_censored(self, a: str, length: float, spacing: float = 7.5) -> bool:
        """True when the queue fills the camera zone, so its true length is unknown."""
        return self.camera_queue(a) >= int(length // spacing) - 1

    def vehicles_on_approach(self, a: str) -> int:
        return int(self.traci.lanearea.getLastStepVehicleNumber(self.ids[a]["queue"]))

    def step(self) -> None:
        """Call once after every simulation step."""
        il = self.traci.inductionloop
        for a, d in self.ids.items():
            now = set(il.getLastStepVehicleIDs(d["stop"]))
            self.discharged[a] += len(now - self._prev_stop[a])
            self._prev_stop[a] = now
            now = set(il.getLastStepVehicleIDs(d["entry"]))
            self.arrived[a] += len(now - self._prev_entry[a])
            self._prev_entry[a] = now
            if "adv" in d:
                now = set(il.getLastStepVehicleIDs(d["adv"]))
                self.advance[a] += len(now - self._prev_adv[a])
                self._prev_adv[a] = now

    def counts(self) -> Dict[str, Dict[str, int]]:
        """Cumulative discharges/arrivals per approach since the start."""
        return {a: {"discharged": self.discharged[a], "arrived": self.arrived[a]}
                for a in self.ids}
