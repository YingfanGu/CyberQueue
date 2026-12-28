"""Chapter 5, S2 study: queue length manipulation against CV-based adaptive control.

Design (Section 5.1.6): one insider spoofs a phantom queue on the emptiest approach (W)
of a split-phase intersection run by a queue-responsive controller that estimates
queues from the CV feed with the EVLS rule. Two factors are varied,

    phantom queue size   0 (no attack), 5, 10, 20, 40 vehicles
    CV penetration rate  0.25, 0.50, 0.75, 0.90

at off-peak and peak demand, with independent seeds. Recognition uses realistic
roadside sensing only: stop-line and upstream counts, an advance loop and a 90 m queue
camera (censored beyond its range). Three detectors are compared with the same
Bayesian rule (Eqs. 80-86):

    full        CQGI excess e (starved mode) + unjustified green v (favored mode)
    cqgi_only   e only
    feed_check  baseline that reads the CV feed: queue estimate minus camera queue

Per penetration rate, c_i, tau_i, tau_v_i and the feed-check noise are calibrated on
attack-free runs of the training seeds; all metrics use the held-out seeds.

Usage:  python experiments/ch5_s2.py --seeds 10 --workers 8 --out results/ch5_s2
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cyberq.attacks import QueueSpoof  # noqa: E402
from cyberq.control import AdaptiveParams, QueueAdaptiveController  # noqa: E402
from cyberq.recognition.pipeline import (  # noqa: E402
    DETECTORS, calibrate_reference, s2_frame, s2_suspicion,
)
from cyberq.scenarios.single_4leg import APPROACHES, build  # noqa: E402
from cyberq.sim.calibrate import calibrate_saturation  # noqa: E402
from cyberq.sim.demand import DemandPeriod, scale, write_routes  # noqa: E402
from cyberq.sim.runner import AdaptiveRunConfig, run_adaptive  # noqa: E402

# Feasible demand (peak degree of saturation about 0.9 with lost time ~5 s per phase)
LAM_PEAK = {"N": 0.13, "S": 0.12, "E": 0.06, "W": 0.055}
DEMANDS = {"peak": 1.0, "offpeak": 0.5}
THETAS = (0.25, 0.5, 0.75, 0.9)
PHANTOMS = (0, 5, 10, 20, 40)
TARGET = "W"
HORIZON, WARMUP = 3600.0, 600.0
ATTACK = (1200.0, 2700.0)            # s, 25 min of continuous spoofing
G_MIN, G_MAX = 7.0, 60.0             # displayed green, s
CHANGE = 4.0                         # yellow + all-red, s
ALARM = 0.9
JAM_Q = 40                           # vehicles (~300 m): queue considered a jam


def _one_run(job):
    """Worker: one SUMO run -> raw cycle rows. The scenario is built once by the parent
    (concurrent rebuilds would race on the network files); routes are per run."""
    demand, theta, phantom, seed, sat, sc = job
    lam = scale(LAM_PEAK, DEMANDS[demand])
    routes = write_routes(Path(sc.directory) / f"s2_{demand}_{seed}_{theta}_{phantom}.rou.xml",
                          [DemandPeriod(0, HORIZON + 60, lam)])
    ctl = QueueAdaptiveController(AdaptiveParams(
        mu={a: sat[a]["s"] for a in APPROACHES}, lam=lam, g_min=G_MIN, g_max=G_MAX))
    attacks = ([QueueSpoof(start=ATTACK[0], end=ATTACK[1], target=TARGET, phantom=phantom)]
               if phantom > 0 else [])
    df = run_adaptive(AdaptiveRunConfig(sc, routes, HORIZON, ctl, theta=theta,
                                        attacks=attacks, seed=seed))
    Path(routes).unlink(missing_ok=True)
    df["demand"], df["theta"], df["phantom"], df["seed"] = demand, theta, phantom, seed
    return df


def simulate(jobs, workers: int) -> pd.DataFrame:
    frames = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, df in enumerate(ex.map(_one_run, jobs), 1):
            frames.append(df)
            if k % 20 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} runs", flush=True)
    return pd.concat(frames, ignore_index=True)


def frames_for(raw: pd.DataFrame, sat, cal=None) -> pd.DataFrame:
    sat_s = {a: sat[a]["s"] for a in APPROACHES}
    lost = {a: sat[a]["lost"] for a in APPROACHES}
    gmin = {a: G_MIN + CHANGE for a in APPROACHES}
    gmax = {a: G_MAX + CHANGE for a in APPROACHES}
    out = []
    for (demand, theta, phantom, seed), df in raw.groupby(["demand", "theta", "phantom", "seed"]):
        lam = scale(LAM_PEAK, DEMANDS[demand])
        c = tau = None
        if cal is not None:
            c = {a: cal[theta][a]["c"] for a in APPROACHES}
            tau = {a: cal[theta][a]["tau"] for a in APPROACHES}
        f = s2_frame(df, sat_s, lost, lam, LAM_PEAK, gmin, theta, c=c, tau=tau,
                     warmup_t=WARMUP, g_max_slot=gmax)
        out.append(f)
    return pd.concat(out, ignore_index=True)


def evaluate(S: pd.DataFrame) -> pd.DataFrame:
    """Metrics per (demand, theta, phantom, detector) on held-out runs."""
    rows = []
    keys = ["demand", "theta", "seed"]
    base = (S[S["phantom"] == 0].groupby(keys)
            .apply(lambda d: pd.Series({
                "q_base": d[(d.t_end >= ATTACK[0]) & (d.t_end < ATTACK[1])].groupby("t_end")["queue"].sum().mean(),
                "c_base": d[(d.t_end >= ATTACK[0]) & (d.t_end < ATTACK[1])]["cycle_len"].mean()}))
            .reset_index())
    for (demand, theta, phantom), g in S.groupby(["demand", "theta", "phantom"]):
        win = g[(g.t_end >= ATTACK[0]) & (g.t_end < ATTACK[1])]
        harm = (win.groupby(keys).apply(lambda d: pd.Series({
            "q_att": d.groupby("t_end")["queue"].sum().mean(),
            "c_att": d["cycle_len"].mean(),
            "q_max": d["queue"].max()})).reset_index().merge(base, on=keys))
        jam = []
        for _, d in win.groupby("seed"):
            hit = d[d["queue"] >= JAM_Q]
            jam.append(hit.t_end.min() - ATTACK[0] if len(hit) else np.nan)
        starved = win[win.role == "starved"]
        delta = 1.0 - starved["phi"]
        # Proposition 2 test over the attack window, per run and starved movement:
        # measured R = sum dQ / (lam sum C); predicted R from the green actually given,
        # 1 - mu sum g / (lam sum C) if that is positive (persistent queue), else 0;
        # both mapped to e = (min(1, R) - R_peak) / (1 - R_peak).
        e_meas_l, e_pred_l = [], []
        for _, d in starved.groupby(["seed", "approach"]):
            lamC = float((d["lam"] * d["cycle_len"]).sum())
            Rp = float(d["R_peak"].mean())
            if lamC <= 0 or Rp >= 1:
                continue
            R_m = float(d["dq"].sum()) / lamC
            R_p = max(0.0, 1.0 - float((d["mu"] * d["g_eff"]).sum()) / lamC)
            e_meas_l.append((min(1.0, R_m) - Rp) / (1.0 - Rp))
            e_pred_l.append((min(1.0, R_p) - Rp) / (1.0 - Rp))
        e_meas, e_pred = pd.Series(e_meas_l, dtype=float), pd.Series(e_pred_l, dtype=float)
        base_win = S[(S.phantom == 0) & (S.demand == demand) & (S.theta == theta)
                     & (S.t_end >= ATTACK[0]) & (S.t_end < ATTACK[1])
                     & (S.approach != TARGET)]
        for det in DETECTORS:
            alarm = g[f"P_{det}"] >= ALARM
            pre = g[(g.t_end < ATTACK[0]) | (g.phantom == 0)]
            rec = {"demand": demand, "theta": theta, "phantom": phantom, "detector": det,
                   "runs": g.seed.nunique(),
                   "false_alarm_rate": float((pre[f"P_{det}"] >= ALARM).mean()),
                   "runs_with_false_alarm": int(pre[pre[f"P_{det}"] >= ALARM].seed.nunique())}
            if phantom > 0:
                delays = []
                for _, d in g.groupby("seed"):
                    hit = d[(d.t_end >= ATTACK[0]) & (d.t_end < ATTACK[1] + 300)
                            & (d[f"P_{det}"] >= ALARM)]
                    delays.append(hit.t_end.min() - ATTACK[0] if len(hit) else np.nan)
                delays = np.array(delays, dtype=float)
                if det == "feed_check":
                    # the feed check sees the lie when the green is decided, so it could
                    # alarm at the onset of the falsified green rather than at its end
                    on = []
                    for _, d in g.groupby("seed"):
                        hit = d[(d.t_start >= ATTACK[0]) & (d.t_end < ATTACK[1] + 300)
                                & (d[f"P_{det}"] >= ALARM)]
                        on.append(hit.t_start.min() - ATTACK[0] if len(hit) else np.nan)
                    rec["delay_onset_s_median"] = float(np.nanmedian(on)) if np.isfinite(on).any() else np.nan
                rec.update({
                    "detection_rate": float(np.mean(~np.isnan(delays))),
                    "delay_s_median": float(np.nanmedian(delays)) if (~np.isnan(delays)).any() else np.nan,
                    "delay_s_mean": float(np.nanmean(delays)) if (~np.isnan(delays)).any() else np.nan,
                })
            rec.update({
                "cycle_len_ratio": float((harm.c_att / harm.c_base).mean()),
                "queue_ratio": float((harm.q_att / harm.q_base).mean()),
                "queue_max": float(harm.q_max.mean()),
                "jam_rate": float(np.mean(~np.isnan(jam))),
                "time_to_jam_s": float(np.nanmedian(jam)) if (~np.isnan(np.array(jam))).any() else np.nan,
                "starved_e_mean": float(e_meas.mean()) if len(e_meas) else np.nan,
                "starved_e_pred": float(e_pred.mean()) if len(starved) else np.nan,
                "normal_e_mean": float(base_win["e"].mean()) if len(base_win) else np.nan,
                "starved_A_mean": float(starved["A"].mean()) if len(starved) else np.nan,
                "starved_A_pred": float(np.maximum(e_pred, 0).mean()) if len(e_pred) else np.nan,
                "starved_delta_mean": float(delta.mean()) if len(starved) else np.nan,
                "favored_v_mean": float(win[win.role == "favored"]["v"].mean()) if phantom else np.nan,
            })
            rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--thetas", type=float, nargs="+", default=list(THETAS))
    ap.add_argument("--phantoms", type=float, nargs="+", default=list(PHANTOMS))
    ap.add_argument("--demands", nargs="+", default=list(DEMANDS), choices=list(DEMANDS))
    ap.add_argument("--out", default=str(ROOT / "results" / "ch5_s2"))
    ap.add_argument("--reuse", action="store_true", help="reuse saturation.json and raw_cycles.csv")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    build_dir = ROOT / "build" / "single_4leg"
    sc = build(build_dir)

    sat_path = out / "saturation.json"
    if args.reuse and sat_path.exists():
        sat = json.loads(sat_path.read_text())
    else:
        print("Calibrating saturation flow and lost time ...", flush=True)
        sat = calibrate_saturation(sc)
        sat_path.write_text(json.dumps(sat, indent=2))
    for a in APPROACHES:
        print(f"  {a}: s = {sat[a]['s']:.3f} veh/s, lost = {sat[a]['lost']:.2f} s")

    raw_path = out / "raw_cycles.csv"
    seeds = list(range(args.seeds))
    if args.reuse and raw_path.exists():
        raw = pd.read_csv(raw_path, keep_default_na=False, na_values=[""])
        raw["role"] = raw["role"].fillna("")
    else:
        jobs = [(d, th, ph, s, sat, sc) for d in args.demands
                for th in args.thetas for ph in args.phantoms for s in seeds]
        print(f"Simulating {len(jobs)} runs on {args.workers} workers ...", flush=True)
        raw = simulate(jobs, args.workers)
        raw.to_csv(raw_path, index=False)

    train, test = seeds[: len(seeds) // 2], seeds[len(seeds) // 2:]
    # 1) calibrate per penetration rate on attack-free training runs (both demands)
    f0 = frames_for(raw[(raw.phantom == 0) & raw.seed.isin(train)], sat)
    cal = {float(th): calibrate_reference(g) for th, g in f0.groupby("theta")}
    (out / "calibration.json").write_text(json.dumps(
        {str(k): v for k, v in cal.items()}, indent=2))
    # 2) statistics and suspicion on held-out runs
    F = frames_for(raw[raw.seed.isin(test)], sat, cal)
    parts = []
    for (demand, theta, phantom, seed), g in F.groupby(["demand", "theta", "phantom", "seed"]):
        parts.append(s2_suspicion(g, cal[theta]))
    S = pd.concat(parts, ignore_index=True)
    S.to_csv(out / "series.csv", index=False)
    summary = evaluate(S)
    summary.to_csv(out / "summary.csv", index=False)

    cols = ["demand", "theta", "phantom", "detector", "false_alarm_rate", "detection_rate",
            "delay_s_median", "cycle_len_ratio", "queue_ratio", "jam_rate", "time_to_jam_s",
            "starved_e_mean", "starved_e_pred", "normal_e_mean", "favored_v_mean"]
    print(f"\n=== Held-out seeds {test} (calibrated on {train}) ===")
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.3f}".format):
        print(summary[cols].to_string(index=False))
    print(f"\nWrote results to {out}")


if __name__ == "__main__":
    main()
