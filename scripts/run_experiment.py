"""Single entry point: build the graph, simulate, localise, evaluate, plot, write the twin layer.

    python scripts/run_experiment.py                 # everything, using the bundled OSM snapshot
    python scripts/run_experiment.py --refresh-osm   # try to download fresh OSM data first
    python scripts/run_experiment.py --quick         # main run only, no sensitivity study
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from railloc.evaluate import METHODS, results_table, run_estimators, score_defects  # noqa: E402
from railloc.graph import Network, build_graph, kinematic_graph, load_osm, route_between, save_graphml  # noqa: E402
from railloc.simulate import simulate_run  # noqa: E402
from railloc import twin  # noqa: E402

COLOURS = {"odo_dr": "#8c564b", "raw": "#ff7f0e", "kf_gnss": "#9467bd", "kf_fused": "#1f77b4", "mm_1d": "#2ca02c", "mm_1d_smooth": "#17becf"}


def one_run(net, D, route, cfg, seed):
    truth, defects, sensors = simulate_run(route, cfg, seed)
    est = run_estimators(net, route, truth, defects, sensors, cfg, D=D)
    df = score_defects(net, route, defects, sensors, est, run_id=f"seed{seed}")
    return truth, defects, sensors, est, df


def along_track_series(route, t, xy, truth):
    s_true = np.interp(t, truth.t, truth.s)
    return np.array([route.project(x, y)[0] for x, y in xy]) - s_true


def plot_error_over_time(route, truth, sensors, est, path):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for key in METHODS:
        e = est[key]
        if "traj_s" in e:     # dead reckoning: compare chainage directly (it can overrun the route end)
            err = e["traj_s"] - np.interp(e["traj_t"], truth.t, truth.s)
        else:
            err = along_track_series(route, e["traj_t"], e["traj_xy"], truth)
        ax.plot(e["traj_t"], np.abs(err), lw=1 if key != "raw" else 0.6, color=COLOURS[key], label=METHODS[key],
                marker="." if key == "raw" else None, ms=2, ls="none" if key == "raw" else "-")
    for a, b in sensors.outages:
        ax.axvspan(a, b, color="0.85", zorder=0)
    ax.set_yscale("log"); ax.set_ylim(0.05, 2000)
    ax.set_xlabel("time (s)"); ax.set_ylabel("|along-track error| (m), log scale")
    ax.set_title("Along-track error over one simulated run (grey bands: GNSS outages)")
    ax.legend(fontsize=8, ncol=2, loc="upper left"); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_cdf(df, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for key in METHODS:
        a = np.sort(df[df.method == key].along_err.abs().values)
        ax.plot(a, np.arange(1, len(a) + 1) / len(a), color=COLOURS[key], label=METHODS[key])
    for v in (5, 10):
        ax.axvline(v, color="0.6", ls=":", lw=1)
    ax.set_xscale("log"); ax.set_xlabel("|along-track error| at each defect (m), log scale")
    ax.set_ylabel("fraction of defects"); ax.set_title(f"Error CDF, {df.run_id.nunique()} runs x 30 defects")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_outage(route, truth, sensors, est, path):
    a, b = sensors.outages[-1]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for key in ("kf_gnss", "kf_fused", "mm_1d", "mm_1d_smooth"):
        e = est[key]
        m = (e["traj_t"] >= a - 20) & (e["traj_t"] <= b + 20)
        err = along_track_series(route, e["traj_t"][m], e["traj_xy"][m], truth)
        ax.plot(e["traj_t"][m], err, color=COLOURS[key], label=METHODS[key])
    ax.axvspan(a, b, color="0.85", zorder=0, label="GNSS outage")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("time (s)"); ax.set_ylabel("along-track error (m)")
    ax.set_title(f"Behaviour through a {b - a:.0f} s GNSS outage")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def sensitivity(net, D, route, cfg, out_dir):
    ev = cfg["evaluation"]
    rows = []
    for param, levels in (("gnss_sigma_m", ev["gnss_sigma_levels"]), ("odo_scale_error", ev["odo_scale_levels"])):
        for level in levels:
            c = copy.deepcopy(cfg)
            if param == "gnss_sigma_m":
                c["gnss"]["sigma_m"] = level
                # retune the filters' assumed GNSS noise to the new level (noise + bias)
                c["filters"]["gnss_sigma_m"] = float(np.hypot(level, c["gnss"]["bias_sigma_m"]))
                c["filters"]["hmm_sigma_z_m"] = c["filters"]["gnss_sigma_m"]
            else:
                c["odometer"]["scale_error"] = level
            for seed in ev["sensitivity_seeds"]:
                *_, df = one_run(net, D, route, c, seed)
                for key, sub in df.groupby("method"):
                    rmse = lambda d: np.sqrt(np.mean(d.along_err ** 2)) if len(d) else np.nan
                    rows.append(dict(param=param, level=level, seed=seed, method=key, rmse=rmse(sub),
                                     rmse_normal=rmse(sub[~sub.in_outage]), rmse_outage=rmse(sub[sub.in_outage])))
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "sensitivity_runs.csv", index=False)
    summ = res.groupby(["param", "level", "method"]).agg(
        rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
        normal_mean=("rmse_normal", "mean"), normal_std=("rmse_normal", "std"),
        outage_mean=("rmse_outage", "mean"), outage_std=("rmse_outage", "std")).reset_index()
    summ.to_csv(out_dir / "sensitivity_summary.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey="row")
    for col, (param, label) in enumerate((("gnss_sigma_m", "GNSS noise sigma per axis (m)"),
                                          ("odo_scale_error", "odometer scale-factor error"))):
        for row, period in enumerate(("normal", "outage")):
            ax = axes[row, col]
            for key in METHODS:
                s_ = summ[(summ.param == param) & (summ.method == key)]
                ax.errorbar(s_.level, s_[f"{period}_mean"], yerr=s_[f"{period}_std"], color=COLOURS[key],
                            label=METHODS[key], marker="o", ms=4, capsize=3)
            ax.set_yscale("log"); ax.grid(alpha=0.3)
            ax.set_title(f"{'Normal GNSS' if period == 'normal' else 'During GNSS outages'}: vary {label.split(' (')[0]}", fontsize=10)
            if row == 1:
                ax.set_xlabel(label)
            if col == 0:
                ax.set_ylabel("along-track RMSE per run (m), log")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Sensitivity study: mean and std over {len(ev['sensitivity_seeds'])} seeds per setting")
    fig.tight_layout(); fig.savefig(out_dir / "plots" / "sensitivity.png", dpi=130); plt.close(fig)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--refresh-osm", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    for k in ("snapshot", "graphml"):
        cfg["osm"][k] = str(ROOT / cfg["osm"][k])
    out = ROOT / "results"; (out / "plots").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    G = build_graph(load_osm(cfg, refresh=args.refresh_osm))
    save_graphml(G, cfg["osm"]["graphml"])
    net = Network(G); D = kinematic_graph(net)
    route = route_between(net, cfg["route"]["start_lonlat"], cfg["route"]["end_lonlat"])
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges | route {route.length / 1000:.2f} km")

    # main run (fixed seed) for the plots and the map
    truth, defects, sensors, est, df_main = one_run(net, D, route, cfg, cfg["seed"])
    print(f"Main run: {truth.t[-1]:.0f} s, {len(sensors.gnss_t)} GNSS fixes, outages {[(round(a), round(b)) for a, b in sensors.outages]}")

    # repeated runs at the default settings for the headline table and the CDF
    dfs = [df_main] + [one_run(net, D, route, cfg, s)[-1] for s in cfg["evaluation"]["sensitivity_seeds"]]
    df_all = pd.concat(dfs, ignore_index=True)
    df_all.to_csv(out / "defect_estimates.csv", index=False)
    table = results_table(df_all).round(2)
    table.to_csv(out / "results_table.csv", index=False)
    (out / "results_table.md").write_text(table.to_markdown(index=False))
    print(table.to_string(index=False))

    plot_error_over_time(route, truth, sensors, est, out / "plots" / "error_over_time.png")
    plot_cdf(df_all, out / "plots" / "error_cdf.png")
    plot_outage(route, truth, sensors, est, out / "plots" / "outage.png")

    # digital-twin layer
    twin_dir = out / "twin"
    twin.save_register(net, twin_dir)
    best = "mm_1d_smooth"
    layer = twin.defect_layer(df_main, best)
    layer.to_crs("EPSG:4326").to_file(twin_dir / "defects_latest.geojson", driver="GeoJSON")
    hist = twin.append_history(twin.defect_layer(df_all, best), twin_dir / "run_history.parquet")
    twin.folium_map(net, route, truth, sensors, est, df_main, best, out / "map.html")
    print(f"Twin layer: {len(net.edges)} segments, {len(hist)} defect records in history")

    if not args.quick:
        summ = sensitivity(net, D, route, cfg, out)
        print(summ[["param", "level", "method", "normal_mean", "normal_std", "outage_mean", "outage_std"]]
              .round(2).to_string(index=False))
    print(f"Done in {time.time() - t0:.0f} s. Results in {out}")


if __name__ == "__main__":
    main()
