"""Unit tests: linear referencing, Kalman filter, map-matcher and metrics."""
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from railloc.evaluate import summarise  # noqa: E402
from railloc.graph import Network, Route  # noqa: E402
from railloc.kalman import KalmanFilter, cv_matrices, run_chainage_filter  # noqa: E402
from railloc.mapmatch import MapMatcher  # noqa: E402


def add_edge(G, eid, u, v, coords):
    line = LineString(coords)
    G.add_edge(u, v, key=eid, edge_id=eid, from_node=u, to_node=v, geometry=line,
               length=line.length, osm_way=0, name="")


@pytest.fixture
def toy_net():
    """A straight main line A-B-C with a branch B-D that leaves at a shallow angle,
    plus a parallel track P-Q 30 m north of A-B."""
    G = nx.MultiGraph()
    for n, (x, y) in {"A": (0, 0), "B": (100, 0), "C": (200, 0), "D": (200, 40),
                      "P": (0, 30), "Q": (100, 30)}.items():
        G.add_node(n, x=x, y=y)
    add_edge(G, "e_ab", "A", "B", [(0, 0), (100, 0)])
    add_edge(G, "e_bc", "B", "C", [(100, 0), (200, 0)])
    add_edge(G, "e_bd", "B", "D", [(100, 0), (200, 40)])
    add_edge(G, "e_pq", "P", "Q", [(0, 30), (100, 30)])
    return Network(G)


def test_linear_referencing_round_trip(toy_net):
    for eid, ch in [("e_ab", 0.0), ("e_ab", 37.5), ("e_bc", 99.0), ("e_bd", 50.0)]:
        x, y = toy_net.point_at(eid, ch)
        e2, ch2, dist = toy_net.locate(x, y)
        assert e2 == eid and ch2 == pytest.approx(ch, abs=1e-6) and dist == pytest.approx(0, abs=1e-6)


def test_route_chainage_round_trip(toy_net):
    route = Route(toy_net, ["A", "B", "C"])
    assert route.length == pytest.approx(200)
    for s in [0, 50, 100, 150, 199.9]:
        eid, ch = route.to_edge(s)
        assert route.from_edge(eid, ch) == pytest.approx(s)
    # a point 3 m north of the line projects to the right chainage, positive cross-track (left)
    s, cross = route.project(120, 3)
    assert s == pytest.approx(120) and cross == pytest.approx(3)


def test_kalman_converges_on_constant_velocity():
    rng = np.random.default_rng(0)
    dt, v = 1.0, np.array([10.0, -5.0])
    F, Q = cv_matrices(dt, 0.01)
    kf = KalmanFilter([0, 0, 0, 0], np.diag([100, 100, 100, 100.0]))
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0.0]])
    R = np.eye(2) * 9.0
    for k in range(1, 200):
        kf.predict(F, Q)
        kf.update(v * k * dt + rng.normal(0, 3, 2), H, R)
    assert np.allclose(kf.x[2:], v, atol=0.3)                 # learns the velocity
    assert np.allclose(kf.x[:2], v * 199, atol=3.0)           # and the position
    assert np.trace(kf.P[:2, :2]) < 2 * 9.0                  # more certain than one fix


def test_gate_rejects_outlier():
    kf = KalmanFilter([0, 0], np.eye(2))
    ok, nis = kf.update(np.array([50.0, 0.0]), np.eye(2), np.eye(2), gate=13.82)
    assert not ok and nis > 13.82 and np.allclose(kf.x, 0)


def test_chainage_filter_learns_odometer_scale():
    t = np.arange(0, 300, 0.1)
    v_true = np.full_like(t, 20.0)
    odo = v_true * 1.03                                      # odometer reads 3 % high
    gt = np.arange(0, 300, 1.0)
    rng = np.random.default_rng(1)
    meas = 20.0 * gt + rng.normal(0, 3, len(gt))
    fp = dict(gnss_white_sigma_m=3.0, bias_sigma_m=0.5, bias_tau_s=300, odo_sigma_mps=0.1,
              scale_rw_sigma=1e-4, gate_chi2_1d=10.83, max_consecutive_rejects=5)
    s_hat, s_sig = run_chainage_filter(t, odo, gt, meas, fp, s0=0.0)
    assert abs(s_hat[-1] - 20.0 * t[-1]) < 3.0               # dead reckoning alone would be 180 m off


def test_map_matcher_picks_correct_edge(toy_net):
    # noisy points travelling A -> B -> D (the branch), never on the parallel track
    xs = np.linspace(5, 195, 20)
    pts = np.array([[x, 0.0] if x <= 100 else [x, (x - 100) * 0.4] for x in xs])
    pts += np.random.default_rng(2).normal(0, 2, pts.shape)
    mm = MapMatcher(toy_net, sigma_z=4.0, beta=3.0, radius=25.0)
    matched = [m[0] for m in mm.match(pts)]
    assert all(e == "e_ab" for e, x in zip(matched, xs) if x < 90)
    assert all(e == "e_bd" for e, x in zip(matched, xs) if x > 130)
    assert "e_pq" not in matched


def test_metrics_on_hand_made_example():
    df = pd.DataFrame({"along_err": [1.0, -2.0, 3.0, -4.0, 12.0], "cross_err": [0, 0, 0, 0, 0.0],
                       "sigma": [1.0, 1.0, 1.0, 1.0, 1.0], "correct_edge": [True] * 4 + [False]})
    s = summarise(df)
    assert s["RMSE (m)"] == pytest.approx(np.sqrt((1 + 4 + 9 + 16 + 144) / 5))
    assert s["median (m)"] == pytest.approx(3.0)
    assert s["max (m)"] == pytest.approx(12.0)
    assert s["within 5 m (%)"] == pytest.approx(80.0)
    assert s["within 10 m (%)"] == pytest.approx(80.0)
    assert s["correct track (%)"] == pytest.approx(80.0)
    assert s["inside 95% interval (%)"] == pytest.approx(20.0)   # only |1| <= 1.96
