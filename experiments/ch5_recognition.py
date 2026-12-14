"""Chapter 5: CQGI recognition at a single signalized intersection (SUMO).

Pipeline
  1. Calibrate per-approach capacity mu_i * g_i by saturating the Table 9 plan.
  2. Simulate scenarios x seeds under fixed-time control (Table 9 plan):
       normal_offpeak, normal_peak                       -- must stay quiet
       blockage_peak                                     -- Table 12
       reduced_green_peak        (beta = 0.5, all)       -- Table 13
       reduced_green_N_peak      (beta = 0.5, N only)    -- single-approach starvation
       reduced_green_offpeak     (beta = 0.5, all)
     Attacks run for cycles [ATTACK_START, ATTACK_END) so recovery is also observed.
  3. CQGI per cycle (Eqs. 60-66, min/max/mean aggregation) and Bayesian suspicion.
  4. Fit the suspicion emission models on training seeds, evaluate on held-out seeds:
     false-alarm rate, detection rate, detection delay (cycles).

Usage:  python experiments/ch5_recognition.py --seeds 10 --out results/ch5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cyberq.attacks import Blockage, ReducedGreen  # noqa: E402
from cyberq.recognition.bayes import EmissionModel  # noqa: E402
from cyberq.recognition.cqgi import ApproachParams  # noqa: E402
from cyberq.recognition.pipeline import (  # noqa: E402
    VARIANTS, cqgi_frame, intersection_series,
)
from cyberq.scenarios.single_4leg import APPROACHES, build  # noqa: E402
from cyberq.sim.calibrate import calibrate_capacity  # noqa: E402
from cyberq.sim.demand import DemandPeriod, scale, write_routes  # noqa: E402
from cyberq.sim.runner import RunConfig, fixed_time, run  # noqa: E402
from cyberq.sim.signal import SignalPlan  # noqa: E402

# Table 9
SLOTS = {"N": 55.0, "S": 55.0, "E": 25.0, "W": 25.0}
LAM_PEAK = {"N": 0.28, "S": 0.26, "E": 0.09, "W": 0.08}
OFFPEAK_FACTOR = 0.4

# The approaches start empty and free-flow travel over 5 km takes ~360 s (~2.3 cycles):
# until the approach has filled, vehicles enter but none discharge, which mimics an
# attack. WARMUP cycles are excluded from fitting and from all statistics.
N_CYCLES = 18
ATTACK_START, ATTACK_END = 8, 12     # cycles
WARMUP = 6                           # cycles
ALARM = 0.9


def scenarios(C: float):
    win = dict(start=ATTACK_START * C, end=ATTACK_END * C)
    peak, off = LAM_PEAK, scale(LAM_PEAK, OFFPEAK_FACTOR)
    return {
        "normal_offpeak": (off, []),
        "normal_peak": (peak, []),
        "blockage_peak": (peak, [Blockage(**win)]),
        "reduced_green_peak": (peak, [ReducedGreen(**win, beta=0.5)]),
        "reduced_green_N_peak": (peak, [ReducedGreen(**win, beta=0.5, approaches=("N",))]),
        "reduced_green_offpeak": (off, [ReducedGreen(**win, beta=0.5)]),
    }


def simulate(sc, plan, seeds, out: Path) -> pd.DataFrame:
    C = plan.cycle
    frames = []
    for name, (lam, attacks) in scenarios(C).items():
        routes = write_routes(Path(sc.directory) / f"{name}.rou.xml",
                              [DemandPeriod(0, C * (N_CYCLES + 1), lam)])
        for seed in seeds:
            res = run(RunConfig(sc, routes, C * N_CYCLES, fixed_time(plan),
                                attacks=attacks, seed=seed))
            df = res.cycles
            df["scenario"], df["seed"] = name, seed
            df["lam"] = df["approach"].map(lam)
            frames.append(df)
            print(f"  {name:24s} seed {seed}: max pending insert "
                  f"{int(df['pending_insert'].max())}", flush=True)
    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(out / "cycles_raw.csv", index=False)
    return raw


# Trusted queue measurements (Assumption 4)
QUEUE_MEASURES = {
    "halting": "queue",      # halting vehicles on the approach (camera/radar-style)
    "io": "vehicles",        # input-output: upstream count in minus stop-bar count out
}


def add_cqgi(raw: pd.DataFrame, cal: dict, C: float, variant: str,
             measure: str) -> pd.DataFrame:
    arrivals, benchmark = VARIANTS[variant]
    out = []
    for (name, seed), df in raw.groupby(["scenario", "seed"]):
        lam = df.groupby("approach")["lam"].first().to_dict()
        params = {a: ApproachParams(mu=cal[a]["mu"], g=cal[a]["g"], lam=lam[a],
                                    lam_peak=LAM_PEAK[a]) for a in APPROACHES}
        f = cqgi_frame(df, params, C, queue_col=QUEUE_MEASURES[measure],
                       arrivals=arrivals, benchmark=benchmark)
        out.append(f)
    frame = pd.concat(out, ignore_index=True)
    frame["variant"], frame["measure"] = variant, measure
    return frame


def fit_emissions(frame: pd.DataFrame, train_seeds) -> tuple:
    """Per-approach emission models from training seeds (labelled by attack_frac)."""
    tr = frame[frame["seed"].isin(train_seeds) & (frame["cycle"] >= WARMUP)].dropna(subset=["A"])
    normal, attack = {}, {}
    for a in APPROACHES:
        t = tr[tr["approach"] == a]
        normal[a] = EmissionModel.fit(t.loc[t["attack_frac"] == 0, "A"])
        attack[a] = EmissionModel.fit(t.loc[t["attack_frac"] > 0, "A"])
    return normal, attack


def series_all(frame: pd.DataFrame, normal, attack) -> pd.DataFrame:
    """Suspicion filters start after warm-up so the fill-up transient leaves no state."""
    out = []
    frame = frame[frame["cycle"] >= WARMUP]
    for (name, seed), df in frame.groupby(["scenario", "seed"]):
        s = intersection_series(df, APPROACHES, normal=normal, attack=attack)
        s["scenario"], s["seed"] = name, seed
        out.append(s)
    return pd.concat(out, ignore_index=True)


def evaluate(series: pd.DataFrame, seeds) -> pd.DataFrame:
    rows = []
    s = series[series["seed"].isin(seeds) & (series["cycle"] >= WARMUP)]
    for name, df in s.groupby("scenario"):
        # false alarms are counted only before any attack (post-attack decay of
        # suspicion is reported separately as recovery time)
        first_attack = df.loc[df["attack_any"] > 0, "cycle"].min()
        pre = df if np.isnan(first_attack) else df[df["cycle"] < first_attack]
        normal_cycles = pre[pre["attack_any"] == 0]
        attack_cycles = df[df["attack_any"] > 0]
        rec = {
            "scenario": name,
            "runs": df["seed"].nunique(),
            "false_alarm_rate": float((normal_cycles["susp_any"] >= ALARM).mean())
            if len(normal_cycles) else np.nan,
        }
        for how in ("min", "max", "mean"):
            rec[f"cqgi_{how}_normal"] = normal_cycles[f"cqgi_{how}"].mean()
            rec[f"cqgi_{how}_attack"] = (attack_cycles[f"cqgi_{how}"].mean()
                                         if len(attack_cycles) else np.nan)
        if len(attack_cycles):
            delays, detected = [], 0
            for _, run_df in df.groupby("seed"):
                first_attacked = run_df.loc[run_df["attack_any"] > 0, "cycle"].min()
                hits = run_df[(run_df["cycle"] >= first_attacked)
                              & (run_df["attack_any"] > 0)
                              & (run_df["susp_any"] >= ALARM)]
                if len(hits):
                    detected += 1
                    delays.append(int(hits["cycle"].min() - first_attacked))
            rec["detection_rate"] = detected / df["seed"].nunique()
            rec["mean_delay_cycles"] = float(np.mean(delays)) if delays else np.nan
            recov = []
            for _, run_df in df.groupby("seed"):
                last_attacked = run_df.loc[run_df["attack_any"] > 0, "cycle"].max()
                after = run_df[run_df["cycle"] > last_attacked]
                quiet = after[after["susp_any"] < ALARM]
                if len(quiet):
                    recov.append(int(quiet["cycle"].min() - last_attacked))
            rec["mean_recovery_cycles"] = float(np.mean(recov)) if recov else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- plots
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE = "#257de0", "#f47230"


def _style(ax):
    ax.set_facecolor("#ffffff")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot(series: pd.DataFrame, out: Path, suffix: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(scenarios(1.0))
    for metric, title, fname in (
        ("cqgi", "CQGI per cycle (mean over seeds; band = 10th–90th percentile)",
         "fig_ch5_cqgi.png"),
        ("susp_any", "Bayesian suspicion P(attack) per cycle", "fig_ch5_suspicion.png"),
    ):
        fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True, sharey=True)
        for ax, name in zip(axes.flat, names):
            _style(ax)
            df = series[series["scenario"] == name]
            if "attack" in name or "blockage" in name or "reduced" in name:
                ax.axvspan(ATTACK_START + 1 - 0.5, ATTACK_END + 1 - 0.5,
                           color="#efefef", zorder=0)
            lines = ([("cqgi_max", "max", BLUE, "-"), ("cqgi_min", "min", ORANGE, "--")]
                     if metric == "cqgi" else [("susp_any", None, BLUE, "-")])
            ends = []
            for col, label, color, ls in lines:
                g = df.groupby("cycle")[col]
                x, m = g.mean().index, g.mean().values
                ax.fill_between(x, g.quantile(0.1).values, g.quantile(0.9).values,
                                color=color, alpha=0.15, linewidth=0)
                ax.plot(x, m, color=color, linewidth=1.6, linestyle=ls)
                if label:
                    ends.append([m[-1], label, x[-1]])
            # direct end labels, nudged apart so they never collide
            ends.sort(key=lambda e: e[0])
            for i in range(1, len(ends)):
                ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.09)
            for y, label, xe in ends:
                ax.text(xe + 0.25, y, label, color=INK2, fontsize=8, va="center")
            if metric == "susp_any":
                ax.axhline(ALARM, color=INK2, linewidth=0.8, linestyle=":")
                ax.text(WARMUP - 0.3, ALARM + 0.03, f"alarm {ALARM}", color=INK2,
                        fontsize=7)
            ax.set_title(name.replace("_", " "), fontsize=9, color=INK)
            ax.set_ylim(-0.03, 1.05)
            ax.set_xlim(WARMUP - 0.5, N_CYCLES + 0.8)
            ax.set_xticks(range(WARMUP, N_CYCLES, 2))
        for ax in axes[-1]:
            ax.set_xlabel("cycle", fontsize=8, color=INK2)
        for ax in axes[:, 0]:
            ax.set_ylabel("CQGI" if metric == "cqgi" else "P(attack)", fontsize=8,
                          color=INK2)
        fig.suptitle(f"{title}  ·  shaded = attack window  ·  warm-up cycles "
                     f"0–{WARMUP - 1} omitted  ·  variant: {suffix}",
                     fontsize=10, color=INK)
        fig.tight_layout()
        stem = fname[:-4] + (f"_{suffix}" if suffix else "")
        fig.savefig(out / f"{stem}.png", dpi=200, facecolor="#ffffff")
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "results" / "ch5"))
    ap.add_argument("--reuse", action="store_true", help="reuse cycles_raw.csv")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS),
                    choices=list(VARIANTS))
    ap.add_argument("--measures", nargs="+", default=list(QUEUE_MEASURES),
                    choices=list(QUEUE_MEASURES))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sc = build(ROOT / "build" / "single_4leg")
    plan = SignalPlan.split_phase(SLOTS)
    C = plan.cycle

    cal_path = out / "calibration.json"
    if args.reuse and cal_path.exists():
        cal = json.loads(cal_path.read_text())
    else:
        print("Calibrating capacity ...", flush=True)
        cal = calibrate_capacity(sc, plan)
        cal_path.write_text(json.dumps(cal, indent=2))
    for a in APPROACHES:
        print(f"  {a}: capacity {cal[a]['capacity']:.2f} veh/cycle, "
              f"mu {cal[a]['mu']:.3f} veh/s (Table 9 assumes 0.45)")

    seeds = list(range(args.seeds))
    raw_path = out / "cycles_raw.csv"
    if args.reuse and raw_path.exists():
        raw = pd.read_csv(raw_path)
    else:
        print("Simulating ...", flush=True)
        raw = simulate(sc, plan, seeds, out)

    raw = raw.drop(columns=[c for c in raw.columns if c == "variant"])
    train, test = seeds[: len(seeds) // 2], seeds[len(seeds) // 2:]
    summaries, emissions = [], {}
    for measure in args.measures:
        for variant in args.variants:
            key = f"{variant}_{measure}"
            frame = add_cqgi(raw, cal, C, variant, measure)
            frame.to_csv(out / f"cycles_cqgi_{key}.csv", index=False)
            normal, attack = fit_emissions(frame, train)
            emissions[key] = {a: {"normal": normal[a].__dict__,
                                  "attack": attack[a].__dict__} for a in APPROACHES}
            series = series_all(frame, normal, attack)
            series.to_csv(out / f"series_{key}.csv", index=False)
            summ = evaluate(series, test)
            summ.insert(0, "measure", measure)
            summ.insert(0, "variant", variant)
            summaries.append(summ)
            plot(series, out, suffix=key)
    (out / "emissions.json").write_text(json.dumps(emissions, indent=2))
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(out / "summary.csv", index=False)

    cols = ["variant", "measure", "scenario", "false_alarm_rate", "detection_rate",
            "mean_delay_cycles", "mean_recovery_cycles", "cqgi_min_normal",
            "cqgi_min_attack", "cqgi_max_normal", "cqgi_max_attack"]
    print(f"\n=== Held-out seeds {test} (emission models fitted on {train}) ===")
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.3f}".format):
        print(summary[cols].to_string(index=False))
    print(f"\nWrote results and figures to {out}")


if __name__ == "__main__":
    main()
