"""Simulate one inspection run along a route: ground truth, defects and noisy sensors.

Everything is synthetic except the route geometry, which comes from OpenStreetMap.
All randomness comes from one numpy Generator, so a seed reproduces a run exactly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .graph import Route


@dataclass
class Truth:
    t: np.ndarray        # time (s), 10 Hz
    s: np.ndarray        # route chainage (m)
    v: np.ndarray        # speed (m/s)
    xy: np.ndarray       # position, BNG metres, shape (n, 2)


@dataclass
class Defects:
    s: np.ndarray        # true route chainage of each defect (m)
    t_detect: np.ndarray # time the inspection system logged it (s)
    xy: np.ndarray       # true position


@dataclass
class Sensors:
    gnss_t: np.ndarray   # 1 Hz timestamps (NaN rows removed during outages)
    gnss_xy: np.ndarray
    gnss_is_outlier: np.ndarray
    outages: list        # list of (t_start, t_end)
    odo_t: np.ndarray    # 10 Hz
    odo_v: np.ndarray    # measured speed (m/s)


# ---------------------------------------------------------------- speed profile
def simulate_truth(route: Route, sim: dict, stop_frac: float) -> Truth:
    """Accelerate, cruise, brake for one intermediate stop, dwell, then run to the end."""
    dt = sim["dt"]
    v_cruise = sim["cruise_kmh"] / 3.6
    v_station = sim["station_area_kmh"] / 3.6
    a, d = sim["accel"], sim["decel"]
    stops = [stop_frac * route.length, route.length]

    def speed_limit(s):
        near_end = s < sim["station_area_m"] or s > route.length - sim["station_area_m"]
        return v_station if near_end else v_cruise

    t, s, v = [0.0], [0.0], [0.0]
    stop_i, dwell_left = 0, 0.0
    while stop_i < len(stops):
        if dwell_left > 0:                       # standing at a station
            dwell_left -= dt
            t.append(t[-1] + dt); s.append(s[-1]); v.append(0.0)
            continue
        to_go = stops[stop_i] - s[-1]
        brake_dist = v[-1] ** 2 / (2 * d)
        if to_go <= 0.05 or (to_go <= brake_dist + v[-1] * dt and v[-1] < 0.3):
            v_new, s_new = 0.0, stops[stop_i]    # arrived
            stop_i += 1
            dwell_left = sim["dwell_s"] if stop_i < len(stops) else 0.0
        else:
            if to_go <= brake_dist + v[-1] * dt:
                v_new = max(v[-1] - d * dt, 0.3)              # braking for the stop
            elif v[-1] > speed_limit(s[-1]):
                v_new = max(v[-1] - d * dt, speed_limit(s[-1]))  # slow for a lower limit
            else:
                v_new = min(v[-1] + a * dt, speed_limit(s[-1]))
            s_new = min(s[-1] + 0.5 * (v[-1] + v_new) * dt, stops[stop_i])
        t.append(t[-1] + dt); s.append(s_new); v.append(v_new)

    t, s, v = np.array(t), np.array(s), np.array(v)
    return Truth(t=t, s=s, v=v, xy=route.xy(s))


# ---------------------------------------------------------------- defects
def place_defects(route: Route, truth: Truth, n: int, min_spacing: float, rng) -> Defects:
    margin = 200.0
    chosen = []
    while len(chosen) < n:
        c = rng.uniform(margin, route.length - margin)
        if all(abs(c - o) >= min_spacing for o in chosen):
            chosen.append(c)
    s = np.sort(np.array(chosen))
    # the inspection system logs the first moment the train reaches each defect
    t_detect = truth.t[np.searchsorted(truth.s, s)]
    return Defects(s=s, t_detect=t_detect, xy=route.xy(s))


# ---------------------------------------------------------------- sensors
def simulate_gnss(truth: Truth, g: dict, rng):
    step = int(round(1.0 / g["rate_hz"] / (truth.t[1] - truth.t[0])))
    idx = np.arange(0, len(truth.t), step)
    t, xy = truth.t[idx], truth.xy[idx].copy()

    # slowly drifting bias: first-order Gauss-Markov process per axis
    phi = np.exp(-1.0 / (g["rate_hz"] * g["bias_tau_s"]))
    bias = np.zeros((len(t), 2))
    bias[0] = rng.normal(0, g["bias_sigma_m"], 2)
    for k in range(1, len(t)):
        bias[k] = phi * bias[k - 1] + np.sqrt(1 - phi ** 2) * rng.normal(0, g["bias_sigma_m"], 2)

    noise = rng.normal(0, g["sigma_m"], (len(t), 2))
    is_out = rng.random(len(t)) < g["outlier_prob"]
    mag = rng.uniform(*g["outlier_range_m"], len(t))
    ang = rng.uniform(0, 2 * np.pi, len(t))
    jump = np.c_[mag * np.cos(ang), mag * np.sin(ang)] * is_out[:, None]
    meas = xy + bias + noise + jump

    # outages, e.g. a deep cutting: no fixes at all
    T = truth.t[-1]
    outages = [(o["start_frac"] * T, o["start_frac"] * T + o["duration_s"]) for o in g["outages"]]
    keep = np.ones(len(t), bool)
    for a, b in outages:
        keep &= ~((t >= a) & (t <= b))
    return t[keep], meas[keep], is_out[keep], outages


def simulate_odometer(truth: Truth, o: dict, rng):
    v = truth.v * (1 + o["scale_error"]) + rng.normal(0, o["sigma_mps"], len(truth.v))
    v[truth.v == 0] = 0.0          # a tachometer reads zero at standstill
    return truth.t.copy(), np.clip(v, 0, None)


def simulate_run(route: Route, cfg: dict, seed: int):
    rng = np.random.default_rng(seed)
    truth = simulate_truth(route, cfg["simulation"], cfg["route"]["intermediate_stop_frac"])
    defects = place_defects(route, truth, cfg["simulation"]["n_defects"],
                            cfg["simulation"]["defect_min_spacing_m"], rng)
    gt, gxy, gout, outages = simulate_gnss(truth, cfg["gnss"], rng)
    ot, ov = simulate_odometer(truth, cfg["odometer"], rng)
    return truth, defects, Sensors(gt, gxy, gout, outages, ot, ov)
