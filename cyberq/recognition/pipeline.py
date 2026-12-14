"""Turn per-cycle queue records from the simulator into CQGI and suspicion series."""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from cyberq.recognition.bayes import EmissionModel, IntersectionSuspicion
from cyberq.recognition.cqgi import (
    ApproachParams, aggregate, anomaly_excess, clipped_ratio, growth_ratio, peak_benchmark,
)


VARIANTS = {
    # name: (arrivals, benchmark)
    "proposal": ("historical", "peak"),          # Eqs. (62)-(65) exactly as written
    "conservation": ("conservation", "peak"),
    "period": ("historical", "period"),
    "conservation_period": ("conservation", "period"),
}


def cqgi_frame(cycles: pd.DataFrame, params: Mapping[str, ApproachParams], C: float,
               queue_col: str = "queue", arrivals: str = "historical",
               benchmark: str = "peak") -> pd.DataFrame:
    """Add dq, R, R*, R_peak and A columns to a (cycle, approach) record frame.

    arrivals:
      "historical"   -- lam_i * C from known demand (Eq. 61, as in the proposal).
      "conservation" -- this cycle's arrivals to the queue, dQ_i(n) + D_i(n), from the
                        trusted queue detector and stop-line count (D = discharges).
                        The benchmark then uses max(lam_bench*C, observed arrivals), so a
                        genuine demand surge is explained rather than flagged.
    benchmark:
      "peak"   -- R_peak from normal peak demand lam_peak (Eq. 64, proposal).
      "period" -- R_peak from the current period's normal demand lam (stricter off-peak).

    The first measurement of each approach has no predecessor and gets NaN.
    """
    if arrivals not in ("historical", "conservation"):
        raise ValueError(arrivals)
    if benchmark not in ("peak", "period"):
        raise ValueError(benchmark)
    df = cycles.sort_values(["approach", "cycle"]).copy()
    df["dq"] = df.groupby("approach")[queue_col].diff()
    rows = []
    for _, r in df.iterrows():
        p = params[r["approach"]]
        if np.isnan(r["dq"]):
            rows.append((np.nan,) * 4)
            continue
        lam_bench = p.lam_peak_or_lam if benchmark == "peak" else p.lam
        if arrivals == "historical":
            R = growth_ratio(r["dq"], p.lam, C)
            Rp = peak_benchmark(p.mu, p.g, lam_bench, C)
        else:
            observed = max(r["dq"] + r["discharged"], 0.0)
            R = growth_ratio(r["dq"], observed, 1.0) if observed > 0 else 0.0
            Rp = peak_benchmark(p.mu, p.g, max(lam_bench * C, observed), 1.0)
        Rs = clipped_ratio(R)
        rows.append((R, Rs, Rp, anomaly_excess(Rs, Rp)))
    df[["R", "R_star", "R_peak", "A"]] = pd.DataFrame(rows, index=df.index)
    return df.sort_values(["cycle", "approach"]).reset_index(drop=True)


def intersection_series(frame: pd.DataFrame, approaches: Sequence[str],
                        aggregations: Sequence[str] = ("min", "max", "mean"),
                        normal: Optional[EmissionModel] = None,
                        attack: Optional[EmissionModel] = None,
                        **filter_kwargs) -> pd.DataFrame:
    """One row per cycle: CQGI under each aggregation, per-approach suspicion, labels."""
    wide = frame.pivot(index="cycle", columns="approach", values="A").dropna()
    label = frame.pivot(index="cycle", columns="approach", values="attack_frac")
    kw = dict(filter_kwargs)
    if normal is not None:
        kw["normal"] = normal
    if attack is not None:
        kw["attack"] = attack
    susp = IntersectionSuspicion(list(approaches), **kw)
    out = []
    for n, row in wide.iterrows():
        excess = {a: float(row[a]) for a in approaches}
        post = susp.update(excess)
        rec: Dict[str, float] = {"cycle": n}
        for how in aggregations:
            rec[f"cqgi_{how}"] = aggregate(excess, how)
        for a in approaches:
            rec[f"A_{a}"] = excess[a]
            rec[f"susp_{a}"] = post[a]
            rec[f"attack_{a}"] = float(label.loc[n, a])
        rec["susp_any"] = susp.intersection_suspicion()
        rec["attack_any"] = float(max(label.loc[n, a] for a in approaches))
        out.append(rec)
    return pd.DataFrame(out)
