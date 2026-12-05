"""HMM map-matching in the style of Newson and Krumm (2009), adapted to railways.

Hidden states are candidate positions near each observation: (edge, direction, progress).
  Emission:   how likely the observation is if the train is at that candidate.
              Gaussian in the distance between them (sigma_z).
  Transition: how likely a move between two candidates is. Exponential in the difference
              between the distance along the track and the straight-line distance (beta).
              A plausible move covers about the same distance either way.
Railway twist: distances along the track are measured on the kinematic graph (see
graph.kinematic_graph), so the matcher can only explain the data with moves a train can
make: forwards, through points at shallow angles, no reversals.
Viterbi finds the most likely sequence of candidates in one pass (dynamic programming).
"""
from __future__ import annotations

import networkx as nx
import numpy as np

from .graph import Network, Route, kinematic_graph

BACK_TOL = 15.0   # metres of apparent backwards motion tolerated on one edge (noise, standstill)
TELEPORT = 100.0  # log-penalty for a move a train cannot make; keeps one chain alive if all else fails


class MapMatcher:
    def __init__(self, net: Network, sigma_z: float, beta: float, radius: float, D=None):
        self.net, self.sigma_z, self.beta, self.radius = net, sigma_z, beta, radius
        self.D = D if D is not None else kinematic_graph(net)
        self._sp = {}

    def _state_dist(self, a, b):
        """Track distance from the END of state a to the START of state b (inf if not drivable)."""
        if a not in self._sp:
            self._sp[a] = nx.single_source_dijkstra_path_length(self.D, a, weight="weight")
        d = self._sp[a].get(b)
        return np.inf if d is None else d - self.D.nodes[b]["length"]

    def track_distance(self, c1, c2):
        """Drivable distance between two candidates (edge_id, forward, progress along travel)."""
        (e1, f1, p1), (e2, f2, p2) = c1, c2
        if e1 == e2 and f1 == f2 and p2 >= p1 - BACK_TOL:
            return abs(p2 - p1)
        L1 = self.net.edges[e1]["length"]
        return (L1 - p1) + self._state_dist((e1, f1), (e2, f2)) + p2

    def _direction(self, c):
        """Unit direction of travel of a candidate (edge_id, forward, progress)."""
        eid, fwd, prog = c
        line = self.net.edges[eid]["geometry"]
        ch = prog if fwd else line.length - prog
        a = line.interpolate(max(ch - 5, 0)); b = line.interpolate(min(ch + 5, line.length))
        v = np.array([b.x - a.x, b.y - a.y]) * (1 if fwd else -1)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    def candidates(self, x, y):
        out = []
        for eid, ch, dist in self.net.candidates(x, y, self.radius):
            L = self.net.edges[eid]["length"]
            out.append((eid, True, ch, dist))
            out.append((eid, False, L - ch, dist))   # progress measured in the travel direction
        return out

    def match(self, xy: np.ndarray):
        """Most likely candidate per observation: (edge_id, forward, progress) or None.

        Observations with no track within the search radius (multipath, for example) are
        skipped and the chain carries on from the previous observation.
        """
        cands = [self.candidates(x, y) for x, y in xy]
        back, scores, prev_k = {}, {}, {}
        last = None
        for k, cs in enumerate(cands):
            if not cs:
                continue
            em = np.array([-0.5 * (d / self.sigma_z) ** 2 for *_, d in cs])
            logp, bp = em, np.full(len(cs), -1)
            if last is not None:
                gc = float(np.hypot(*(xy[k] - xy[last])))
                trans = np.full((len(cands[last]), len(cs)), -np.inf)
                for i, (pe, pf, pp, _) in enumerate(cands[last]):
                    for j, (ce, cf, cp, _) in enumerate(cs):
                        dr = self.track_distance((pe, pf, pp), (ce, cf, cp))
                        if np.isfinite(dr):
                            trans[i, j] = -abs(dr - gc) / self.beta
                        elif self._direction((pe, pf, pp)) @ self._direction((ce, cf, cp)) > 0.7:
                            trans[i, j] = -TELEPORT   # hop to a nearby track, same direction of travel
                tot = scores[last][:, None] + trans
                bp = np.argmax(tot, axis=0)
                logp = tot[bp, np.arange(len(cs))] + em
            back[k], scores[k], prev_k[k] = bp, logp, last
            last = k

        out = [None] * len(cands)
        k, j = last, None
        while k is not None:
            if j is None:
                j = int(np.argmax(scores[k]))          # best final state of this chain
            e, f, p, _ = cands[k][j]
            out[k] = (e, f, p)
            jp = int(back[k][j])
            j = None if jp < 0 else jp
            k = prev_k[k]
        return out

    def _point(self, m):
        eid, fwd, prog = m
        L = self.net.edges[eid]["length"]
        return np.array(self.net.point_at(eid, prog if fwd else L - prog))

    def _fill(self, a, b, max_len):
        """Drivable states from a to b (excluding a), or None if absent or longer than max_len."""
        try:
            hop = nx.shortest_path(self.D, a, b, weight="weight")
        except nx.NetworkXNoPath:
            return None
        between = sum(self.D.nodes[h]["length"] for h in hop[1:-1])
        return hop[1:] if between <= max_len else None

    def route(self, matches) -> Route:
        """Join the matched states into one drivable route.

        Gaps are filled with the shortest drivable path when it is not a long detour.
        When the matcher hopped to a parallel track that is not reachable from the current
        one, we back up one or two edges and re-route onto the new track from the previous
        junction, so the route never runs backwards. Only if that fails are the two states
        joined directly.
        """
        seq = []
        for m in matches:
            if m and (not seq or seq[-1][:2] != m[:2]):
                seq.append(m)
        detour = TELEPORT * self.beta
        states = [seq[0][:2]]
        for prev, cur in zip(seq[:-1], seq[1:]):
            st = cur[:2]
            if len(states[-1]) == 4 and states[-1][:2] == prev[:2]:
                pass   # still on a partially used edge; handled below like any other state
            gc = float(np.linalg.norm(self._point(cur) - self._point(prev)))
            fill = self._fill(states[-1][:2], st, gc + detour)
            if fill is not None:
                states.extend(fill)
                continue
            for back in (1, 2, 3):
                if len(states) <= back:
                    break
                popped = sum(self.D.nodes[x[:2]]["length"] for x in states[-back:])
                fill = self._fill(states[-1 - back][:2], st, popped + detour)
                if fill is not None:
                    states = states[:-back] + fill
                    break
            else:
                # unavoidable hop between tracks: cut the old edge where we left it and
                # start the new edge where we joined it
                e, f = states[-1][:2]
                p0 = states[-1][2] if len(states[-1]) == 4 else 0.0
                states[-1] = (e, f, p0, prev[2])
                states.append((st[0], st[1], cur[2], self.net.edges[st[0]]["length"]))
        return Route(self.net, states=states)
