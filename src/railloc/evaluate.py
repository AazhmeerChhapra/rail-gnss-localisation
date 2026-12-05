"""Run the estimators on one simulated inspection run and score the defect locations."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .graph import Network, Route
from .kalman import dead_reckoning, run_chainage_filter, run_cv_filter
from .mapmatch import MapMatcher

METHODS = {
    "odo_dr": "0. Odometer dead reckoning (route known)",
    "raw": "1. Raw GNSS",
    "kf_gnss": "2. KF, GNSS only",
    "kf_fused": "3. KF, GNSS + odometer",
    "mm_1d": "4. Map-matched 1D filter",
    "mm_1d_smooth": "5. Map-matched 1D + RTS smoother",
}


def in_outage(t, outages):
    return np.array([any(a <= ti <= b for a, b in outages) for ti in np.atleast_1d(t)])


def run_estimators(net: Network, route: Route, truth, defects, sensors, cfg, D=None) -> dict:
    """Return per-method trajectories (for plots) and per-defect estimates."""
    fp = cfg["filters"]
    t = truth.t
    det_idx = np.searchsorted(t, defects.t_detect)
    out = {}

    # 0) reference: odometer only, integrated along the true route from a known start
    s_dr = dead_reckoning(t, sensors.odo_v, s0=0.0)
    step = int(round(1.0 / (t[1] - t[0])))
    out["odo_dr"] = dict(xy=route.xy(s_dr[det_idx]), sigma=np.full(len(det_idx), np.nan),
                         traj_t=t[::step], traj_xy=route.xy(s_dr[::step]), traj_s=s_dr[::step])

    # 1) raw GNSS: the fix nearest in time to each detection
    near = np.abs(sensors.gnss_t[None, :] - defects.t_detect[:, None]).argmin(axis=1)
    out["raw"] = dict(xy=sensors.gnss_xy[near], sigma=np.full(len(near), fp["gnss_sigma_m"]),
                      traj_t=sensors.gnss_t, traj_xy=sensors.gnss_xy)

    # 2) and 3) 2D Kalman filters
    for key, odo in (("kf_gnss", None), ("kf_fused", sensors.odo_v)):
        pos, cov, _ = run_cv_filter(t, sensors.gnss_t, sensors.gnss_xy, fp, odo_v=odo)
        sig = np.sqrt(np.trace(cov[det_idx], axis1=1, axis2=2) / 2)
        out[key] = dict(xy=pos[det_idx], sigma=sig, traj_t=t, traj_xy=pos)

    # 4) map-match the GNSS fixes to find which tracks were used, then filter along that route
    mm = MapMatcher(net, fp["hmm_sigma_z_m"], fp["hmm_beta_m"], fp["hmm_search_radius_m"], D=D)
    matches = mm.match(sensors.gnss_xy)
    mroute = mm.route(matches)
    proj = np.array([mroute.project(x, y) for x, y in sensors.gnss_xy])
    keep = np.abs(proj[:, 1]) <= fp["max_cross_track_m"]       # far off the track: multipath
    for key, smooth in (("mm_1d", False), ("mm_1d_smooth", True)):
        s_hat, s_sig = run_chainage_filter(t, sensors.odo_v, sensors.gnss_t[keep], proj[keep, 0], fp,
                                           s0=proj[keep][0, 0], smooth=smooth)
        xy = mroute.xy(s_hat[det_idx])
        traj = mroute.xy(s_hat[::step])
        out[key] = dict(xy=xy, sigma=s_sig[det_idx], traj_t=t[::step], traj_xy=traj,
                        route_s=s_hat[det_idx], route=mroute)
    out["_matches"] = matches
    return out


def score_defects(net: Network, route: Route, defects, sensors, est: dict, run_id: str) -> pd.DataFrame:
    """Turn estimates into (edge_id, chainage) and compute errors against the truth."""
    rows = []
    true_edges = [route.to_edge(s) for s in defects.s]
    outage = in_outage(defects.t_detect, sensors.outages)
    for key in METHODS:
        e = est[key]
        for i, (x, y) in enumerate(e["xy"]):
            if key.startswith("mm_"):
                eid, ch = e["route"].to_edge(e["route_s"][i])
            elif key == "odo_dr":
                eid, ch = route.to_edge(route.project(x, y)[0])
            else:
                eid, ch, _ = net.locate(x, y)
            s_on_true, cross = route.project(x, y)
            rows.append(dict(run_id=run_id, method=key, defect=i, t_detect=defects.t_detect[i],
                             true_edge=true_edges[i][0], true_chainage=true_edges[i][1],
                             est_edge=eid, est_chainage=ch, est_x=x, est_y=y,
                             along_err=s_on_true - defects.s[i], cross_err=cross,
                             sigma=e["sigma"][i], in_outage=bool(outage[i]),
                             correct_edge=eid == true_edges[i][0]))
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.Series:
    a = df["along_err"].abs()
    return pd.Series({
        "n": len(df),
        "RMSE (m)": np.sqrt(np.mean(df["along_err"] ** 2)),
        "median (m)": a.median(),
        "p95 (m)": a.quantile(0.95),
        "max (m)": a.max(),
        "within 5 m (%)": 100 * (a <= 5).mean(),
        "within 10 m (%)": 100 * (a <= 10).mean(),
        "cross-track RMSE (m)": np.sqrt(np.mean(df["cross_err"] ** 2)),
        "correct track (%)": 100 * df["correct_edge"].mean(),
        "inside 95% interval (%)": (100 * (a <= 1.96 * df["sigma"]).mean()
                                    if df["sigma"].notna().any() else np.nan),
    })


def results_table(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for period, sub in (("all", df), ("normal", df[~df.in_outage]), ("outage", df[df.in_outage])):
        if len(sub):
            s = sub.groupby("method").apply(summarise, include_groups=False)
            s.insert(0, "period", period)
            parts.append(s)
    t = pd.concat(parts).reset_index()
    t["method"] = t["method"].map(METHODS)
    return t.sort_values(["period", "method"], key=lambda c: c.map({"all": 0, "normal": 1, "outage": 2})
                         if c.name == "period" else c).reset_index(drop=True)
