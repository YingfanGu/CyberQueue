"""Single four-leg signalized intersection used in Chapters 5 and 6.

Geometry: one junction "C" with four single-lane approaches N, S, E, W. Each approach
is long enough to hold the queue of a multi-cycle attack without spilling back to the
vehicle insertion point (otherwise arrivals would silently stop entering the network
and the measured queue growth would be capped).

Sensors (the *trusted roadside channel*, Assumption 4), per approach:
  * E2 lane-area detector over the whole approach lane  -> queue (halting vehicles)
  * E1 induction loop at the stop line                  -> discharges per cycle
  * E1 induction loop near the upstream end             -> arrivals per cycle
Realistic sensors for the S2 study (the whole-lane E2 above is ground truth only):
  * E1 advance loop ADVANCE_M upstream of the stop line
  * E2 "camera" over the last CAMERA_M before the stop line -> short-range queue,
    censored when the queue reaches the end of the camera zone
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple
from xml.sax.saxutils import quoteattr

from cyberq.sim.sumo import binary, import_sumolib

APPROACHES: Tuple[str, ...] = ("N", "S", "E", "W")
ADVANCE_M = 120.0      # advance loop distance from the stop line (m)
CAMERA_M = 90.0        # queue camera range from the stop line (m), cf. Shen et al. (2023)

# Destination approach for each movement, right-hand traffic.
# e.g. a vehicle from the north (heading south) turning right goes west.
TURNS: Dict[str, Dict[str, str]] = {
    "N": {"L": "E", "T": "S", "R": "W"},
    "S": {"L": "W", "T": "N", "R": "E"},
    "E": {"L": "S", "T": "W", "R": "N"},
    "W": {"L": "N", "T": "E", "R": "S"},
}

_COORDS = {"N": (0.0, 1.0), "S": (0.0, -1.0), "E": (1.0, 0.0), "W": (-1.0, 0.0)}


def in_edge(a: str) -> str:
    return f"{a}_in"


def out_edge(a: str) -> str:
    return f"{a}_out"


@dataclass(frozen=True)
class Geometry:
    # 5 km holds ~660 queued vehicles: enough for 14 peak cycles including a 4-cycle
    # blockage without spilling back to the insertion point (which would throttle
    # arrivals and cap the measured queue growth).
    approach_length: float = 5000.0   # m
    exit_length: float = 5000.0       # m (shares the end node with the approach)
    speed: float = 13.89              # m/s (50 km/h)
    lanes: int = 1


@dataclass
class ScenarioFiles:
    directory: Path
    net: Path
    detectors: Path
    link_indices: Dict[str, List[int]] = field(default_factory=dict)
    n_links: int = 0
    lane_length: Dict[str, float] = field(default_factory=dict)

    def detector_ids(self, a: str) -> Dict[str, str]:
        return {"queue": f"q_{a}", "stop": f"stop_{a}", "entry": f"entry_{a}",
                "adv": f"adv_{a}", "cam": f"cam_{a}"}


def build(out_dir: str | Path, geom: Geometry = Geometry()) -> ScenarioFiles:
    """Generate the network and detector files into `out_dir` (idempotent)."""
    # absolute: SUMO resolves paths inside an additional file relative to that file
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    L = geom.approach_length

    nodes = ['<nodes>', '  <node id="C" x="0" y="0" type="traffic_light"/>']
    for a, (dx, dy) in _COORDS.items():
        nodes.append(f'  <node id="{a}" x="{dx * L}" y="{dy * L}" type="priority"/>')
    nodes.append('</nodes>')
    edges = ['<edges>']
    for a in APPROACHES:
        edges.append(f'  <edge id="{in_edge(a)}" from="{a}" to="C" numLanes="{geom.lanes}" '
                     f'speed="{geom.speed}"/>')
        edges.append(f'  <edge id="{out_edge(a)}" from="C" to="{a}" numLanes="{geom.lanes}" '
                     f'speed="{geom.speed}"/>')
    edges.append('</edges>')
    (out / "single.nod.xml").write_text("\n".join(nodes) + "\n", encoding="utf-8")
    (out / "single.edg.xml").write_text("\n".join(edges) + "\n", encoding="utf-8")

    net = out / "single.net.xml"
    subprocess.run(
        [binary("netconvert"),
         "--node-files", str(out / "single.nod.xml"),
         "--edge-files", str(out / "single.edg.xml"),
         "--output-file", str(net),
         "--no-turnarounds", "true",
         "--tls.default-type", "static",
         "--no-warnings", "true"],
        check=True, capture_output=True, text=True,
    )

    files = ScenarioFiles(directory=out, net=net, detectors=out / "detectors.add.xml")
    _read_tls(files)
    _write_detectors(files, geom)
    return files


def _read_tls(files: ScenarioFiles) -> None:
    sumolib = import_sumolib()
    net = sumolib.net.readNet(str(files.net), withPrograms=True)
    tls = net.getTLS("C")
    links: Dict[str, List[int]] = {a: [] for a in APPROACHES}
    n = 0
    for in_lane, _out_lane, idx in tls.getConnections():
        approach = in_lane.getEdge().getID().split("_")[0]
        links[approach].append(idx)
        n = max(n, idx + 1)
    files.link_indices = {a: sorted(v) for a, v in links.items()}
    files.n_links = n
    files.lane_length = {a: net.getEdge(in_edge(a)).getLanes()[0].getLength()
                         for a in APPROACHES}


def _write_detectors(files: ScenarioFiles, geom: Geometry) -> None:
    out_xml = quoteattr(str(files.directory / "detectors.out.xml"))
    lines = ['<additional>']
    for a in APPROACHES:
        ids = files.detector_ids(a)
        lane = f"{in_edge(a)}_0"
        length = files.lane_length[a]
        lines.append(
            f'  <laneAreaDetector id="{ids["queue"]}" lane="{lane}" pos="1.0" '
            f'endPos="{length - 0.5:.2f}" period="3600" file={out_xml}/>')
        lines.append(
            f'  <inductionLoop id="{ids["stop"]}" lane="{lane}" pos="{length - 1.0:.2f}" '
            f'period="3600" file={out_xml}/>')
        lines.append(
            f'  <inductionLoop id="{ids["entry"]}" lane="{lane}" pos="20.0" '
            f'period="3600" file={out_xml}/>')
        lines.append(
            f'  <inductionLoop id="{ids["adv"]}" lane="{lane}" '
            f'pos="{length - ADVANCE_M:.2f}" period="3600" file={out_xml}/>')
        lines.append(
            f'  <laneAreaDetector id="{ids["cam"]}" lane="{lane}" '
            f'pos="{length - CAMERA_M:.2f}" endPos="{length - 0.5:.2f}" period="3600" '
            f'file={out_xml}/>')
    lines.append('</additional>')
    files.detectors.write_text("\n".join(lines) + "\n", encoding="utf-8")
