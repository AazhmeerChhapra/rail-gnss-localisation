# rail-gnss-localisation

**How much does fusing noisy GNSS with train odometry, filtering, and map-matching onto a real rail network graph improve the positional accuracy of defects found by an inspection train?**

A small, reproducible study built on **real OpenStreetMap rail geometry** (Derby to Long Eaton, Midland Main Line) and **simulated** sensor data. Everything runs on a laptop CPU in about 75 seconds.

> Honesty note: the track geometry is real (OpenStreetMap). The train motion, GNSS fixes, odometer readings and defects are **synthetic**. None of the numbers below come from real railway or inspection data.

## Why this matters

An inspection train (for example an ultrasonic rail-flaw detection unit) logs a defect at a moment in time. A maintenance team then has to walk out and find it. Railways locate assets by **track and distance along the line** (line reference plus mileage, or chainage), not by raw latitude and longitude. If the position is 30 m out, the team searches the wrong sleepers; if the defect is placed on the wrong one of two parallel tracks, they search the wrong line. Localisation accuracy therefore turns directly into time on track, cost and safety.

GNSS alone is not good enough: it is noisy (a few metres), drifts slowly, bounces off structures (multipath, tens of metres) and disappears in cuttings and tunnels. A wheel odometer is smooth but drifts as wheels wear. Each sensor covers the other's weakness, and the rail network itself is a strong constraint: the train can only be on the track.

## Results (9 runs x 30 defects at default settings)

Along-track error = distance along the true track between the estimated and true defect position. "Outage" rows are defects detected while GNSS was unavailable.

| Method | Period | RMSE (m) | Median (m) | p95 (m) | Max (m) | Within 5 m | Within 10 m | Inside 95% interval |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0. Odometer dead reckoning (reference) | all | 113.0 | 95.5 | 187.5 | 193.7 | 1% | 3% | n/a |
| 1. Raw GNSS (nearest fix in time) | normal | 8.8 | 5.5 | 18.1 | 31.8 | 48% | 79% | 78% |
| 1. Raw GNSS (nearest fix in time) | outage | 476.9 | 325.6 | 785.8 | 803.8 | 0% | 0% | 0% |
| 2. Kalman filter, GNSS only | normal | 62.0 | 3.0 | 13.9 | 670.5 | 71% | 90% | 77% |
| 2. Kalman filter, GNSS only | outage | 179.4 | 17.9 | 427.4 | 459.2 | 9% | 26% | 70% |
| 3. Kalman filter, GNSS + odometer | normal | 3.9 | 1.7 | 6.1 | 33.0 | 91% | 98% | 90% |
| 3. Kalman filter, GNSS + odometer | outage | 9.1 | 3.0 | 20.8 | 28.2 | 63% | 80% | 100% |
| 4. Map-matched 1D filter | normal | 2.4 | 1.6 | 4.8 | 9.0 | 96% | 100% | 92% |
| 4. Map-matched 1D filter | outage | 2.4 | 2.3 | 4.0 | 4.6 | 100% | 100% | 98% |
| **5. Map-matched 1D + RTS smoother** | **all** | **2.1** | **1.5** | **4.3** | **5.5** | **99%** | **100%** | **91%** |

Full table (including cross-track error and track identification) in [`results/results_table.md`](results/results_table.md).

Key findings:

- **Fusion is what makes outages survivable.** During GNSS outages, raw GNSS is useless (the nearest fix can be 30 s away) and a GNSS-only filter drifts to 179 m RMSE. Adding the odometer brings it to 9 m; map-matching brings it to 2.4 m.
- **The rail graph is the biggest single gain.** Constraining the estimate to the matched track and filtering in chainage space cuts the overall RMSE from 5.1 m (2D fusion) to 2.4 m, and removes cross-track error almost entirely.
- **Smoothing helps because inspection is post-processed.** Using later GNSS fixes too (Rauch-Tung-Striebel smoother) gives the best result, 2.1 m RMSE and a 5.5 m worst case.
- **The filter learns wheel wear.** Odometer dead reckoning alone drifts to 113 m RMSE at 1.5% scale error and 343 m at 5%. The fused filters are flat across the same range because they estimate the scale factor from GNSS.
- **The uncertainty is honest.** After modelling the slowly drifting GNSS bias as a filter state, about 91 to 93% of defects fall inside the filter's own 95% interval. Before that change it was 39 to 60%: the filter was overconfident.
- **An honest limitation: parallel tracks.** With 4 m GNSS noise, the map-matcher picks the correct one of two adjacent tracks (about 4 m apart) only about 63% of the time. Chainage is still right, but a real system needs more evidence (switch detection, IMU yaw at points, the inspection system's own line ID).

### Plots

| | |
|---|---|
| ![error over time](results/plots/error_over_time.png) | ![error CDF](results/plots/error_cdf.png) |
| ![outage](results/plots/outage.png) | ![sensitivity](results/plots/sensitivity.png) |

The interactive map [`results/map.html`](results/map.html) shows the network, the true path, raw GNSS fixes, the fused estimate, and every defect coloured by error with its 95% search circle.

## Method

```mermaid
flowchart LR
    OSM[OpenStreetMap rail ways<br/>Derby to Long Eaton] --> G[Graph: junctions + track segments<br/>BNG metres, kinematic turn rules]
    G --> R[Route 13.1 km]
    R --> SIM[Simulator: speed profile 10 Hz<br/>30 defects]
    SIM --> GNSS[GNSS 1 Hz<br/>noise + drifting bias +<br/>multipath + 2 outages]
    SIM --> ODO[Odometer 10 Hz<br/>1.5% scale error + noise]
    GNSS --> M1[1 Raw GNSS]
    GNSS --> M2[2 KF GNSS only]
    GNSS --> M3[3 EKF GNSS + odometer]
    ODO --> M3
    GNSS --> HMM[HMM map-matching<br/>Viterbi on kinematic graph]
    HMM --> M4[4 1D chainage filter<br/>odometer + GNSS + bias state]
    ODO --> M4
    M4 --> M5[5 RTS smoother]
    M1 & M2 & M3 & M4 & M5 --> EV[Defects as edge_id + chainage<br/>errors, uncertainty, twin layer]
```

**1. Rail network as a graph** (`graph.py`). Railway ways (`railway=rail`, no `service` tag, so main lines only) are downloaded from the Overpass API, or read from the bundled snapshot. Ways are split at junctions; each piece becomes an edge with its geometry in British National Grid (EPSG:27700), so all maths is in metres. Result: 316 nodes, 324 edges, 114 km of track. **Linear referencing** turns any point into `(edge_id, chainage)` and back. **Kinematic routing**: a train can only pass through points at a shallow angle, so routes and map-matching run on a directed graph of `(edge, direction)` states that forbids turns sharper than 45 degrees. A plain shortest path on the undirected graph produced routes that ran into a junction and straight back out.

**2. Simulation** (`simulate.py`). The train accelerates at 0.5 m/s2, runs at up to 100 km/h (50 km/h near stations), brakes at 0.6 m/s2 for an intermediate stop with a 30 s dwell, then runs to Long Eaton. 30 defects are placed at random chainages, at least 100 m apart; the inspection system logs each one when the train reaches it. GNSS at 1 Hz has 4 m white noise per axis, a Gauss-Markov bias (2 m, 300 s time constant), 3% multipath outliers of 20 to 50 m, and two outages (45 s and 60 s). The odometer at 10 Hz reads 1.5% high with 0.05 m/s noise and reads exactly zero at standstill.

**3. Estimators** (`kalman.py`, `mapmatch.py`), all written from scratch in NumPy:

1. **Raw GNSS**: the fix nearest in time to each detection.
2. **Kalman filter, GNSS only**: constant-velocity model in 2D, state `[x, y, vx, vy]`, white-noise acceleration process noise.
3. **Extended Kalman filter, GNSS + odometer**: adds the odometer scale error to the state; the odometer measures `|v| * (1 + k)`, a nonlinear measurement, so it uses an EKF update. Zero-velocity updates at standstill, and the last heading is remembered through stops.
4. **Map-matched 1D filter**: an HMM map-matcher in the style of Newson and Krumm (2009) finds which tracks were used (Viterbi over candidate positions, Gaussian emission, exponential transition on the difference between track distance and straight-line distance, measured on the kinematic graph). Then a 1D Kalman filter runs in route chainage with state `[s, c, b]`: position, odometer correction factor, and along-track GNSS bias. The odometer is the control input, GNSS projected onto the route is the measurement.
5. **Map-matched 1D + RTS smoother**: the same filter with a backward Rauch-Tung-Striebel pass. Fair here, because defects are localised after the run.

All GNSS updates use **innovation gating**: a fix whose normalised innovation squared exceeds the 99.9% chi-square value (13.82 for 2D, 10.83 for 1D) is rejected as multipath. If several consecutive fixes are rejected, the filter assumes it has diverged and resets.

**Why the 1D filter rather than map-matching the 2D output directly?** The HMM answers "which track"; it is a discrete decision and is good at it. The 1D filter answers "how far along"; it is continuous, uses the odometer as a smooth motion model and fixes the motion to the track, so cross-track error cannot build up on curves during outages (compare rows 3 and 4). The trade-off: the 1D filter needs the route first, so it is a two-pass method, and a wrong track choice cannot be corrected by the 1D filter.

**4. Evaluation** (`evaluate.py`). Each method's defect estimate is expressed as `(edge_id, chainage)`. Errors are measured against the true route: along-track (main metric), cross-track, track identification, and calibration (fraction inside the filter's 95% interval). Results are split into normal and outage periods. The sensitivity study varies GNSS noise (2 to 12 m) and odometer scale error (0.5% to 5%) over 8 seeds each.

**5. Prototype localisation layer for a digital twin** (`twin.py`). This is deliberately modest, not a full digital twin:
- `results/twin/track_segments.geojson` and `.parquet`: a track asset register (segment id, OSM way, line name, length, geometry).
- `results/twin/defects_latest.geojson`: defects from the latest run as `(edge_id, chainage)` with a 95% search radius from the Kalman covariance.
- `results/twin/run_history.parquet`: every run appended (idempotent per run id), so repeat detections can be compared over time.
- `results/map.html`: the interactive folium map.

## How to run

Requires Python 3.12 or newer. Everything stays inside a virtual environment; nothing is installed system-wide.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell)   |   source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt

python scripts/run_experiment.py          # all results, plots, map and twin layer (about 75 s)
python -m pytest -q                       # 7 unit tests
```

Options: `--quick` skips the sensitivity study; `--refresh-osm` downloads fresh data from the Overpass API instead of using the bundled snapshot. All settings, including every noise level and the random seeds, are in [`config.yaml`](config.yaml). Every random draw comes from a seeded NumPy generator, so results reproduce exactly.

The walkthrough notebook [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) runs one inspection run step by step.

## Repository layout

```
config.yaml                  all parameters and seeds
data/derby_rail_osm.json     OpenStreetMap snapshot (ODbL), see data/README.md
src/railloc/
    graph.py                 OSM -> graph, linear referencing, kinematic routing
    simulate.py              speed profile, defects, GNSS and odometer simulation
    kalman.py                Kalman filter, 2D CV filter, EKF fusion, 1D chainage filter, RTS smoother
    mapmatch.py              HMM map-matcher (Viterbi) on the kinematic graph
    evaluate.py              estimators -> (edge_id, chainage), metrics, results table
    twin.py                  asset register, defect layer, run history, folium map
scripts/run_experiment.py    single entry point
tests/test_railloc.py        unit tests
notebooks/walkthrough.ipynb  one run, step by step
results/                     table, plots, map, twin layer
```

## Limitations

- **Synthetic sensors.** GNSS and odometer errors follow simple textbook models (Gaussian noise, Gauss-Markov bias, uniform multipath, a constant scale factor). Real GNSS error depends on satellite geometry, the environment and the receiver; real odometers also slip and slide under braking and traction, which is not modelled.
- **Real geometry, simplified topology.** OSM is accurate to roughly a metre or two and is not an engineering survey. Turn rules are approximated from geometry (45 degree threshold), not from real switch data.
- **No real inspection data.** Defects are points at random chainages, logged with a perfect timestamp. Real systems have trigger latency and sensor offsets along the vehicle.
- **Simple motion model.** Constant velocity in 2D; one train, one run, one 13 km route, daytime conditions.
- **Parallel tracks are not reliably separated** with GNSS alone (about 63% correct here).
- **Raw GNSS in outages** is measured as "nearest fix in time", which is deliberately the naive baseline.
- The map-matcher and the 1D filter are tuned on this simulator; with real data, noise parameters would need to be estimated from logs.

## What I would do with real Sperry data

- **Real GNSS and IMU logs**: replace the simulated noise with measured error statistics, add IMU (yaw rate, acceleration) to the EKF, and use raw GNSS quality indicators (satellite count, HDOP, fix type) to set the measurement noise per fix.
- **Ultrasonic inspection timestamps**: synchronise defect triggers with the positioning clock, model the along-vehicle offset of the probe, and use repeat detections of the same defect across runs to estimate localisation error without ground truth.
- **Learned measurement models**: learn GNSS error as a function of location and conditions (cuttings, bridges, stations) from historical runs, and feed it into the filter as a location-dependent noise level.
- **A graph neural network over the track graph** for map-matching at junctions and on parallel tracks, using switch positions and IMU yaw as features, compared honestly against the HMM baseline.
- **Linear referencing on the railway's own system** (ELR and mileage) instead of OSM edges, so outputs plug straight into asset management.

## Data and licence

Rail geometry (c) OpenStreetMap contributors, available under the Open Database Licence (ODbL), see [`data/README.md`](data/README.md).

## References

- P. Newson and J. Krumm, "Hidden Markov map matching through noise and sparseness", ACM SIGSPATIAL GIS, 2009.
- R. E. Kalman, "A new approach to linear filtering and prediction problems", 1960.
- H. E. Rauch, F. Tung and C. T. Striebel, "Maximum likelihood estimates of linear dynamic systems", AIAA Journal, 1965.
