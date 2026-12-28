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


# =========================================================================== #
# Section 5.2 (revised) under adaptive control: per-cycle statistics for S2 runs
# =========================================================================== #
from cyberq.recognition.bayes import GaussianSuspicion, intersection_probability  # noqa: E402
from cyberq.recognition.cqgi import (  # noqa: E402
    clearance_reference, demand_to_benchmark, equisaturation_share, feed_inconsistency,
    green_ratio,
    green_utilization, noise_level, reference_share, signed_excess, unjustified_green,
)


def _measured_rates(df: pd.DataFrame, approaches: Sequence[str], warmup_t: float,
                    min_span: float = 300.0):
    """Detector-measured arrival rate of every approach as a step function of time.

    lam_bar_j(t) = arrivals counted at j's entry loop over j's cycles that ended in
    (warmup_t, t], divided by the time those cycles span. Returns f(j, t) (NaN before
    j's first such cycle, or while those cycles cover less than `min_span` s: a rate
    estimated from one short cycle can be zero and would make Eq. (54) degenerate).
    """
    tabs = {}
    for a in approaches:
        d = df[(df["approach"] == a) & (df["t_end"] > warmup_t)].sort_values("t_end")
        t0 = float(d["t_start"].iloc[0]) if len(d) else np.nan
        tabs[a] = (d["t_end"].to_numpy(), d["arrived"].cumsum().to_numpy(), t0)

    def rate(a: str, t: float) -> float:
        te, cum, t0 = tabs[a]
        k = np.searchsorted(te, t, side="right") - 1
        if k < 0 or te[k] - t0 < min_span:
            return np.nan
        return float(cum[k] / (te[k] - t0))
    return rate


def s2_frame(df: pd.DataFrame, sat: Mapping[str, float], lost: Mapping[str, float],
             lam: Mapping[str, float], lam_peak: Mapping[str, float],
             g_min_slot: Mapping[str, float], theta: float,
             c: Optional[Mapping[str, float]] = None,
             tau: Optional[Mapping[str, float]] = None,
             warmup_t: float = 600.0,
             g_max_slot: Optional[Mapping[str, float]] = None) -> pd.DataFrame:
    """Per-cycle Section 5.2 statistics for one adaptive run (rows of `run_adaptive`).

    Effective green g_i(n) = slot - lost_i and mu_i = sat_i (saturation flow per second
    of effective green, `calibrate_saturation`); the lost time per cycle in Eq. (54) is
    L = sum_j lost_j.

    Realistic sensing: queue growth uses input-output counting, dQ = arrivals at the
    upstream count station - stop-line discharges (Eq. 57); the queue at green onset
    comes from the short-range camera and may be censored. The ground-truth growth from
    the whole-lane detector is kept as `dq_true`. The unjustified green `v` uses the
    clearance reference of the camera queue (`clearance_reference`); `v_eq` is the same
    statistic against the demand-based reference of Eq. (54), for comparison.

    Adds: lam_bar, sigma, eq_share, sigma_ref (Eq. 54), g_ref, dq, e (Eq. 66), A (67),
    rho (71), s (76), v (79), phi (88), eta (89), eps (90), w = Q_hat - Q.
    `c` and `tau` default to 1 and 0 (uncalibrated); see `calibrate_reference`.
    """
    approaches = sorted(df["approach"].unique())
    c = c or {a: 1.0 for a in approaches}
    tau = tau or {a: 0.0 for a in approaches}
    mu = sat
    L = float(sum(lost[j] for j in approaches))
    g_min_eff = {j: max(g_min_slot[j] - lost[j], 0.0) for j in approaches}
    g_max_slot = g_max_slot or {j: 64.0 for j in approaches}
    g_max_eff = {j: max(g_max_slot[j] - lost[j], 0.0) for j in approaches}
    rate = _measured_rates(df, approaches, warmup_t)
    d = df[df["t_end"] > warmup_t].sort_values(["t_end", "approach"]).copy()
    cbar = {a: d.loc[d["approach"] == a, "cycle_len"].expanding().mean()
            for a in approaches}
    out = []
    for idx, r in d.iterrows():
        a, t, Cn = r["approach"], r["t_end"], r["cycle_len"]
        g = max(r["slot"] - lost[a], 0.0)
        lam_bar = {j: rate(j, t) for j in approaches}
        if any(not np.isfinite(v) for v in lam_bar.values()):
            continue
        C_bar = float(cbar[a].loc[idx])
        lost_frac = min(L / C_bar, 0.95)
        y = {j: lam_bar[j] / mu[j] for j in approaches}
        eq = equisaturation_share(y, lost_frac)[a]
        s_ref = reference_share(lam_bar, mu, c, g_min_eff, C_bar, lost_frac)[a]
        g_ref = s_ref * Cn
        dq = r["arrived"] - r["discharged"]
        e = signed_excess(dq, lam[a], Cn, mu[a], s_ref, lam_peak[a])
        cens = bool(r["q_start_cens"])
        g_need = clearance_reference(r["q_start_cam"], mu[a], lam[a], g_min_eff[a],
                                     g_max_eff[a], cens)
        rec = dict(r)
        rec.update({
            "lam_bar": lam_bar[a], "C_bar": C_bar, "sigma": g / Cn, "eq_share": eq,
            "sigma_ref": s_ref, "g_ref": g_ref, "g_eff": g, "g_need": g_need,
            "dq": dq, "dq_true": r["queue"] - r["q_start"], "e": e, "A": max(0.0, e),
            "rho": demand_to_benchmark(lam[a], lam_peak[a], mu[a], s_ref),
            "R_peak": max(0.0, 1.0 - mu[a] * s_ref / lam_peak[a]) if lam_peak[a] > 0 else 0.0,
            "lam": lam[a], "mu": mu[a],
            "s": noise_level(lam_peak[a], Cn, mu[a], g_ref, tau[a]),
            "v": unjustified_green(g, g_need, r["discharged"], mu[a]),
            "v_eq": unjustified_green(g, g_ref, r["discharged"], mu[a]),
            "phi": green_ratio(g, g_ref),
            "eta": green_utilization(r["discharged"], mu[a], g),
            "eps": (np.nan if cens else feed_inconsistency(r["q_hat"], r["q_start_cam"])),
            "w": (np.nan if cens else r["q_hat"] - r["q_start_cam"]),
            "theta": theta,
        })
        out.append(rec)
    return pd.DataFrame(out)


def calibrate_reference(frames: pd.DataFrame, tau_floor: float = 0.05):
    """c_i and tau_i of Eq. (54) from attack-free frames (computed with c = 1).

    c_i = mean of sigma_i(n) / equisaturation share; tau_i = std of
    sigma_i(n) / (c_i * equisaturation share) - 1, floored at `tau_floor`.
    tau_v_i = std of the unjustified green v (clearance reference), floored likewise.
    Feed-check baseline: mean and std of w = Q_hat - Q_camera (uncensored cycles).
    """
    out = {}
    for a, d in frames.groupby("approach"):
        d = d[d["eq_share"] > 1e-3]
        ci = float(d["sigma"].mean() / d["eq_share"].mean())      # ratio of means: robust
        ti = float((d["sigma"] / (ci * d["eq_share"]) - 1.0).std())
        w = d["w"].dropna()
        out[a] = {"c": ci, "tau": max(ti, tau_floor),
                  "tau_v": max(float(d["v"].std()), tau_floor),
                  "v_mean": float(d["v"].mean()),
                  "w_mean": float(w.mean()) if len(w) else 0.0,
                  "w_sd": float(max(w.std(), 0.5)) if len(w) > 1 else 1.0}
    return out


DETECTORS = ("full", "cqgi_only", "feed_check")


def s2_suspicion(frame: pd.DataFrame, cal: Mapping[str, Mapping[str, float]],
                 d_e: float = 0.25, d_v: float = 0.5, d_w: float = 5.0,
                 q_on: float = 0.01, q_off: float = 0.05,
                 detectors: Sequence[str] = DETECTORS) -> pd.DataFrame:
    """Run the Eq. (80)-(86) rule cycle by cycle for each detector.

    full       -- e (starved mode) and v (favored mode), Section 5.2.6
    cqgi_only  -- e only
    feed_check -- baseline: standardized feed difference (Q_hat - Q - mean)/sd with a
                  design shift of d_w phantom vehicles (needs the CV feed).
    Adds p_<det> per row and P_<det> (intersection, Eq. 86, at that row's time).
    """
    f = frame.sort_values(["t_end", "approach"]).copy()
    approaches = sorted(f["approach"].unique())
    filt = {det: {a: GaussianSuspicion(q_on=q_on, q_off=q_off) for a in approaches}
            for det in detectors}
    last = {det: {a: filt[det][a].prior for a in approaches} for det in detectors}
    cols = {det: [] for det in detectors}
    tot = {det: [] for det in detectors}
    for _, r in f.iterrows():
        a, k = r["approach"], cal[r["approach"]]
        stats = {
            "full": {"e": (r["e"], d_e, r["s"]), "v": (r["v"], d_v, k["tau_v"])},
            "cqgi_only": {"e": (r["e"], d_e, r["s"])},
            "feed_check": {"w": ((r["w"] - k["w_mean"]) / k["w_sd"], d_w / k["w_sd"], 1.0)},
        }
        for det in detectors:
            p = filt[det][a].update(stats[det])
            last[det][a] = p
            cols[det].append(p)
            tot[det].append(intersection_probability(last[det]))
    for det in detectors:
        f[f"p_{det}"] = cols[det]
        f[f"P_{det}"] = tot[det]
    return f
