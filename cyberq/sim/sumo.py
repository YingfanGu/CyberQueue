"""Locate SUMO and import its Python tools (traci / sumolib / libsumo) from $SUMO_HOME."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def sumo_home() -> Path:
    home = os.environ.get("SUMO_HOME")
    if home:
        return Path(home)
    exe = shutil.which("sumo")
    if exe:
        return Path(exe).resolve().parent.parent
    raise EnvironmentError("SUMO not found: set SUMO_HOME or put `sumo` on PATH")


def ensure_tools_on_path() -> None:
    tools = str(sumo_home() / "tools")
    if tools not in sys.path:
        sys.path.append(tools)


def binary(name: str) -> str:
    """Path to a SUMO executable such as 'sumo', 'sumo-gui', or 'netconvert'."""
    bin_dir = sumo_home() / "bin"
    for candidate in (bin_dir / f"{name}.exe", bin_dir / name):
        if candidate.exists():
            return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"SUMO binary {name!r} not found in {bin_dir}")


def import_traci(use_libsumo: bool = False):
    """Return the traci-compatible module. libsumo is faster but has no GUI.

    Falls back to traci when libsumo is missing or is only an empty namespace package
    (as in some Windows SUMO installs where tools/libsumo has no compiled module).
    """
    ensure_tools_on_path()
    if use_libsumo:
        try:
            import libsumo  # noqa: WPS433
            if hasattr(libsumo, "start"):
                return libsumo
        except ImportError:
            pass
    import traci  # noqa: WPS433
    return traci


def import_sumolib():
    ensure_tools_on_path()
    import sumolib  # noqa: WPS433
    return sumolib
