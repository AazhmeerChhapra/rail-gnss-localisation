"""A prototype localisation layer for a digital twin (deliberately modest).

It keeps three things:
  1. A track asset register: every track segment with its id, line name and length,
     saved as GeoJSON (for GIS tools) and Parquet (for analytics).
  2. The localised defects of each run: (edge_id, chainage) plus an uncertainty taken from
     the Kalman filter covariance, so a maintenance team knows how far to search.
  3. Run history: defects from every run are appended, so repeat detections of the same
     defect across runs can be compared over time.
Plus an interactive folium map to look at it all.
"""
from __future__ import annotations

from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

from .graph import TO_WGS, Network


def asset_register(net: Network) -> gpd.GeoDataFrame:
    rows = [dict(edge_id=e, osm_way=d["osm_way"], line_name=d["name"], length_m=round(d["length"], 2),
                 from_node=d["from_node"], to_node=d["to_node"], geometry=d["geometry"])
            for e, d in net.edges.items()]
    return gpd.GeoDataFrame(rows, crs="EPSG:27700")


def save_register(net: Network, out_dir: Path) -> gpd.GeoDataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    reg = asset_register(net)
    reg.to_crs("EPSG:4326").to_file(out_dir / "track_segments.geojson", driver="GeoJSON")
    reg.to_parquet(out_dir / "track_segments.parquet")
    return reg


def defect_layer(df: pd.DataFrame, method: str) -> gpd.GeoDataFrame:
    """Defects as localised by one method, with a 95 % search radius from the filter covariance."""
    d = df[df.method == method].copy()
    d["search_radius_95_m"] = 1.96 * d["sigma"]
    keep = ["run_id", "method", "defect", "t_detect", "est_edge", "est_chainage", "search_radius_95_m",
            "along_err", "true_edge", "true_chainage", "in_outage"]
    return gpd.GeoDataFrame(d[keep], geometry=[Point(x, y) for x, y in zip(d.est_x, d.est_y)], crs="EPSG:27700")


def append_history(layer: gpd.GeoDataFrame, path: Path) -> pd.DataFrame:
    """Append a run to the history file; re-running the same run_id replaces it (idempotent)."""
    new = pd.DataFrame(layer.drop(columns="geometry"))
    if path.exists():
        old = pd.read_parquet(path)
        new = pd.concat([old[~old.run_id.isin(new.run_id.unique())], new], ignore_index=True)
    new.to_parquet(path, index=False)
    return new


def _ll(xy):
    lon, lat = TO_WGS.transform(np.asarray(xy)[:, 0], np.asarray(xy)[:, 1])
    return list(zip(lat, lon))


def folium_map(net, route, truth, sensors, est, df, method, path: Path):
    centre = _ll(route.xy([route.length / 2]))[0]
    m = folium.Map(location=centre, zoom_start=13, tiles="OpenStreetMap", control_scale=True)

    net_fg = folium.FeatureGroup("Rail network (OSM)")
    for e, d in net.edges.items():
        folium.PolyLine(_ll(np.array(d["geometry"].coords)), color="#555555", weight=2, opacity=0.6,
                        tooltip=f"{e} {d['name']} ({d['length']:.0f} m)").add_to(net_fg)
    net_fg.add_to(m)

    step = 10
    folium.PolyLine(_ll(truth.xy[::step]), color="#000000", weight=3, tooltip="True path").add_to(
        folium.FeatureGroup("True path").add_to(m))
    raw_fg = folium.FeatureGroup("Raw GNSS fixes", show=False).add_to(m)
    for (lat, lon), bad in zip(_ll(sensors.gnss_xy), sensors.gnss_is_outlier):
        folium.CircleMarker((lat, lon), radius=2, color="#d62728" if bad else "#ff7f0e", fill=True,
                            tooltip="multipath outlier" if bad else "GNSS fix").add_to(raw_fg)
    folium.PolyLine(_ll(est["kf_fused"]["traj_xy"][::step]), color="#1f77b4", weight=2,
                    tooltip="Fused estimate (KF, GNSS + odometer)").add_to(folium.FeatureGroup("Fused estimate").add_to(m))

    d = df[df.method == method]
    fg = folium.FeatureGroup(f"Defects ({method})").add_to(m)
    for _, r in d.iterrows():
        err = abs(r.along_err)
        colour = "#2ca02c" if err <= 5 else "#ff7f0e" if err <= 10 else "#d62728"
        (lat, lon), = _ll([[r.est_x, r.est_y]])
        folium.Circle((lat, lon), radius=max(1.96 * r.sigma, 1.0), color=colour, fill=False, weight=1).add_to(fg)
        folium.CircleMarker((lat, lon), radius=5, color=colour, fill=True, fill_opacity=0.9,
                            tooltip=(f"Defect {r.defect}: {r.est_edge} @ {r.est_chainage:.1f} m, "
                                     f"error {r.along_err:+.1f} m, 95% radius {1.96 * r.sigma:.1f} m"
                                     + (" (GNSS outage)" if r.in_outage else ""))).add_to(fg)
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(str(path))
