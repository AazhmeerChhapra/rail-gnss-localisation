"""Rail network as a graph, plus linear referencing.

Nodes are junctions and line ends. Edges are track segments between them, each with a
LineString geometry in British National Grid (EPSG:27700), so every distance is in metres.

Linear referencing turns any point near the network into (edge_id, chainage), where
chainage is the distance in metres along the edge from its `from_node`. Railways locate
assets and defects the same way (line + mileage), not with raw coordinates.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import requests
from pyproj import Transformer
from shapely import wkt
from shapely.geometry import LineString, Point
from shapely.ops import substring
from shapely.strtree import STRtree

TO_BNG = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
TO_WGS = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)


# ---------------------------------------------------------------- download / load OSM
def overpass_query(bbox) -> str:
    s, w, n, e = bbox
    # main running lines only: railway=rail without a service tag (no sidings or yards)
    return (f'[out:json][timeout:90];way["railway"="rail"][!"service"]({s},{w},{n},{e});'
            '(._;>;);out body;')


def load_osm(cfg: dict, refresh: bool = False) -> dict:
    """Return Overpass JSON. Tries the live API only when asked, else the bundled snapshot."""
    snapshot = Path(cfg["osm"]["snapshot"])
    if refresh or not snapshot.exists():
        try:
            r = requests.post(cfg["osm"]["overpass_url"], data={"data": overpass_query(cfg["osm"]["bbox"])},
                              timeout=120)
            r.raise_for_status()
            osm = r.json()
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_text(json.dumps(osm))
            print(f"Downloaded fresh OSM data to {snapshot}")
            return osm
        except Exception as e:  # network blocked, server busy, ...
            if not snapshot.exists():
                raise RuntimeError(f"Overpass download failed ({e}) and no snapshot at {snapshot}")
            print(f"Overpass download failed ({e}); using bundled snapshot")
    return json.loads(snapshot.read_text())


# ---------------------------------------------------------------- build the graph
def build_graph(osm: dict) -> nx.MultiGraph:
    """Split OSM ways at junctions and turn every piece into an edge with geometry and length."""
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in osm["elements"] if e["type"] == "node"}
    ways = [e for e in osm["elements"] if e["type"] == "way"]

    # a node is a graph node if it ends a way or is shared by more than one way
    use = Counter(n for w in ways for n in set(w["nodes"]))
    ends = {w["nodes"][0] for w in ways} | {w["nodes"][-1] for w in ways}
    is_vertex = {n for n, c in use.items() if c > 1} | ends

    xy = {}
    lon, lat = zip(*nodes.values())
    xs, ys = TO_BNG.transform(lon, lat)
    for nid, x, y in zip(nodes, xs, ys):
        xy[nid] = (float(x), float(y))

    G = nx.MultiGraph(crs="EPSG:27700")
    for nid in is_vertex:
        G.add_node(str(nid), x=xy[nid][0], y=xy[nid][1])

    k = 0
    for w in ways:
        seq = [n for n in w["nodes"] if n in xy]
        start = 0
        for i in range(1, len(seq)):
            if seq[i] in is_vertex:
                part = seq[start:i + 1]
                if len(part) >= 2 and part[0] != part[-1]:
                    line = LineString([xy[n] for n in part])
                    G.add_edge(str(part[0]), str(part[-1]), key=f"e{k:04d}", edge_id=f"e{k:04d}",
                               from_node=str(part[0]), to_node=str(part[-1]),
                               geometry=line, length=float(line.length),
                               osm_way=int(w["id"]), name=w.get("tags", {}).get("name", ""))
                    k += 1
                start = i
    return G


def save_graphml(G: nx.MultiGraph, path) -> None:
    H = G.copy()
    for _, _, d in H.edges(data=True):
        d["geometry"] = d["geometry"].wkt
    nx.write_graphml(H, path)


def load_graphml(path) -> nx.MultiGraph:
    G = nx.read_graphml(path, force_multigraph=True)
    for _, _, d in G.edges(data=True):
        d["geometry"] = wkt.loads(d["geometry"])
        d["length"] = float(d["length"])
    for _, d in G.nodes(data=True):
        d["x"], d["y"] = float(d["x"]), float(d["y"])
    return G


# ---------------------------------------------------------------- linear referencing
class Network:
    """Wraps the graph with a spatial index and linear referencing helpers."""

    def __init__(self, G: nx.MultiGraph):
        self.G = G
        self.edges = {d["edge_id"]: d for _, _, d in G.edges(data=True)}
        self.ids = list(self.edges)
        self.tree = STRtree([self.edges[i]["geometry"] for i in self.ids])

    def locate(self, x: float, y: float, max_dist: float = np.inf):
        """Point -> (edge_id, chainage_m, distance_m) on the nearest edge."""
        p = Point(x, y)
        idx = self.tree.nearest(p)
        eid = self.ids[int(idx)]
        line = self.edges[eid]["geometry"]
        dist = line.distance(p)
        if dist > max_dist:
            return None
        return eid, float(line.project(p)), float(dist)

    def candidates(self, x: float, y: float, radius: float):
        """All edges within `radius` metres: list of (edge_id, chainage, distance)."""
        p = Point(x, y)
        out = []
        for idx in self.tree.query(p.buffer(radius)):
            eid = self.ids[int(idx)]
            line = self.edges[eid]["geometry"]
            d = line.distance(p)
            if d <= radius:
                out.append((eid, float(line.project(p)), float(d)))
        return out

    def point_at(self, edge_id: str, chainage: float):
        """(edge_id, chainage) -> (x, y). Chainage is clipped to the edge."""
        line = self.edges[edge_id]["geometry"]
        p = line.interpolate(float(np.clip(chainage, 0.0, line.length)))
        return float(p.x), float(p.y)


# ---------------------------------------------------------------- routes
@dataclass
class RouteEdge:
    edge_id: str
    forward: bool      # True if travelled from from_node to to_node
    start: float       # route chainage where this piece begins
    length: float      # length of the piece used (can be part of the edge)
    p0: float = 0.0    # progress along the edge, in the travel direction, where the piece begins


class Route:
    """An ordered path through the network with its own continuous chainage.

    Built either from a node path (consecutive nodes joined by edges) or from a list of
    (edge_id, forward) states. Consecutive states normally share a node; if they do not
    (a map-matcher jumping to a parallel track), the geometry simply joins them.
    """

    def __init__(self, net: Network, node_path: list[str] | None = None, states=None):
        """states: (edge_id, forward) or (edge_id, forward, p0, p1), where p0..p1 is the part of
        the edge used, measured along the travel direction (default: the whole edge)."""
        self.net = net
        if states is None:
            states = []
            for u, v in zip(node_path[:-1], node_path[1:]):
                d = min(net.G.get_edge_data(u, v).values(), key=lambda e: e["length"])
                states.append((d["edge_id"], d["from_node"] == u))
        self.items: list[RouteEdge] = []
        coords, s0 = [], 0.0
        for st in states:
            eid, fwd = st[0], st[1]
            line = net.edges[eid]["geometry"]
            L = line.length
            p0, p1 = (st[2], st[3]) if len(st) == 4 else (0.0, L)
            p0, p1 = float(np.clip(p0, 0, L)), float(np.clip(p1, 0, L))
            if p1 - p0 < 0.5:
                continue
            a, b = (p0, p1) if fwd else (L - p0, L - p1)       # edge chainage of piece ends
            piece = substring(line, min(a, b), max(a, b))
            pts = list(piece.coords) if fwd else list(piece.coords)[::-1]
            if coords:
                gap = Point(coords[-1]).distance(Point(pts[0]))
                s0 += gap
                coords.extend(pts if gap > 1e-6 else pts[1:])
            else:
                coords.extend(pts)
            self.items.append(RouteEdge(eid, fwd, s0, p1 - p0, p0))
            s0 += p1 - p0
        self.line = LineString(coords)
        self.length = float(self.line.length)
        self.starts = np.array([it.start for it in self.items])

    def to_edge(self, s: float):
        """Route chainage -> (edge_id, edge chainage from the edge's from_node)."""
        s = float(np.clip(s, 0.0, self.length))
        i = int(np.searchsorted(self.starts, s, side="right") - 1)
        it = self.items[i]
        prog = it.p0 + min(s - it.start, it.length)
        L = self.net.edges[it.edge_id]["length"]
        return it.edge_id, (prog if it.forward else L - prog)

    def from_edge(self, edge_id: str, chainage: float):
        """(edge_id, edge chainage) -> route chainage, or None if that point is not on the route."""
        L = self.net.edges[edge_id]["length"]
        for it in self.items:
            if it.edge_id == edge_id:
                prog = chainage if it.forward else L - chainage
                if it.p0 - 1e-6 <= prog <= it.p0 + it.length + 1e-6:
                    return it.start + prog - it.p0
        return None

    def xy(self, s):
        s = np.atleast_1d(np.clip(s, 0.0, self.length))
        pts = [self.line.interpolate(float(v)) for v in s]
        return np.array([[p.x, p.y] for p in pts])

    def project(self, x, y):
        """Point -> (route chainage, signed cross-track distance). Left of travel is positive."""
        p = Point(x, y)
        s = float(self.line.project(p))
        q = self.line.interpolate(s)
        a = self.line.interpolate(max(s - 1.0, 0.0))
        b = self.line.interpolate(min(s + 1.0, self.length))
        tx, ty = b.x - a.x, b.y - a.y
        side = np.sign(tx * (y - q.y) - ty * (x - q.x)) or 1.0
        return s, float(side * p.distance(q))


# ---------------------------------------------------------------- kinematic routing
def _heading(line: LineString, at_end: bool, forward: bool, look: float = 15.0):
    """Unit direction of travel at the start or end of an edge, in the travel direction."""
    L = line.length
    if forward:
        a, b = (max(L - look, 0), L) if at_end else (0, min(look, L))
    else:
        a, b = (min(look, L), 0) if at_end else (L, max(L - look, 0))
    p, q = line.interpolate(a), line.interpolate(b)
    v = np.array([q.x - p.x, q.y - p.y])
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def kinematic_graph(net: Network, max_turn_deg: float = 45.0) -> nx.DiGraph:
    """Directed graph over (edge_id, forward) states.

    A train can only pass from one track to another through a set of points (a switch),
    which allows a gentle change of direction, never a reversal or a sharp turn. So a move
    from edge e1 to edge e2 through node n is allowed only if the direction of travel turns
    by less than `max_turn_deg`. Plain shortest paths on the undirected graph ignore this and
    happily produce routes that run into a junction and come straight back out.
    """
    D = nx.DiGraph()
    cos_max = np.cos(np.radians(max_turn_deg))
    states = []
    for eid, d in net.edges.items():
        for fwd in (True, False):
            start, end = (d["from_node"], d["to_node"]) if fwd else (d["to_node"], d["from_node"])
            states.append((eid, fwd, start, end))
    by_start = {}
    for st in states:
        by_start.setdefault(st[2], []).append(st)
    for eid, fwd, start, end in states:
        h_in = _heading(net.edges[eid]["geometry"], at_end=True, forward=fwd)
        for eid2, fwd2, start2, end2 in by_start.get(end, []):
            if eid2 == eid:
                continue
            h_out = _heading(net.edges[eid2]["geometry"], at_end=False, forward=fwd2)
            if float(h_in @ h_out) >= cos_max:
                D.add_edge((eid, fwd), (eid2, fwd2), weight=net.edges[eid2]["length"])
    for eid, fwd, start, end in states:
        D.add_node((eid, fwd), start=start, end=end, length=net.edges[eid]["length"])
    return D


def nodes_near(net: Network, lonlat, radius: float):
    """Graph nodes within `radius` metres of a WGS84 point (parallel tracks give several)."""
    x, y = TO_BNG.transform(*lonlat)
    return [n for n, d in net.G.nodes(data=True) if np.hypot(d["x"] - x, d["y"] - y) <= radius]


def kinematic_path(net: Network, D: nx.DiGraph, start_nodes, end_nodes) -> list[str]:
    """Shortest node path from any start node to any end node that obeys the turn rule."""
    start_nodes, end_nodes = set(start_nodes), set(end_nodes)
    H = D.copy()
    for st, d in D.nodes(data=True):
        if d["start"] in start_nodes:
            H.add_edge("SRC", st, weight=d["length"])
        if d["end"] in end_nodes:
            H.add_edge(st, "DST", weight=0.0)
    seq = nx.shortest_path(H, "SRC", "DST", weight="weight")[1:-1]
    return [D.nodes[seq[0]]["start"]] + [D.nodes[st]["end"] for st in seq]


def route_between(net: Network, start_lonlat, end_lonlat, radius: float = 60.0) -> Route:
    """Shortest train-drivable path between two WGS84 points.

    Start and end may be on any track within `radius` metres, because at a station or on a
    multi-track line the nearest node is often on a track that does not lead the right way.
    """
    D = kinematic_graph(net)
    path = kinematic_path(net, D, nodes_near(net, start_lonlat, radius), nodes_near(net, end_lonlat, radius))
    return Route(net, path)
