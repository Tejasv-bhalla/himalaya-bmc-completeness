"""Study region from the Himalayan frontal thrust in HimaTibetMap (Styron et al. 2010; D08).

The Himalayan front is traced from west to east as:
  Salt Range Frontal Fault -> unnamed thrust (73.8-76.0 E, Jammu sector) -> Main Frontal Thrust segments.
Distances are computed in an azimuthal equidistant projection centred on the arc (85 E, 29 N);
over the arc (< 1,300 km from the centre) scale errors stay within a few percent for buffer distances.

Signed distance: positive north of the front (hinterland), negative south (foreland).
"""

from __future__ import annotations

import json

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from .paths import RAW

HTM = RAW / "himatibetmap" / "repo" / "geojson"
LON0, LAT0 = 85.0, 29.0
R_EARTH = 6371.0


def project(lon, lat, lon0: float = LON0, lat0: float = LAT0):
    """Azimuthal equidistant projection (km). Works on scalars or arrays."""
    lon, lat = np.deg2rad(np.asarray(lon, float)), np.deg2rad(np.asarray(lat, float))
    l0, p0 = np.deg2rad(lon0), np.deg2rad(lat0)
    cosc = np.sin(p0) * np.sin(lat) + np.cos(p0) * np.cos(lat) * np.cos(lon - l0)
    c = np.arccos(np.clip(cosc, -1, 1))
    k = np.where(c > 0, c / np.where(np.sin(c) == 0, 1, np.sin(c)), 1.0)
    x = R_EARTH * k * np.cos(lat) * np.sin(lon - l0)
    y = R_EARTH * k * (np.cos(p0) * np.sin(lat) - np.sin(p0) * np.cos(lat) * np.cos(lon - l0))
    return x, y


def unproject(x, y, lon0: float = LON0, lat0: float = LAT0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    l0, p0 = np.deg2rad(lon0), np.deg2rad(lat0)
    rho = np.hypot(x, y)
    c = rho / R_EARTH
    with np.errstate(invalid="ignore", divide="ignore"):
        lat = np.arcsin(np.cos(c) * np.sin(p0) + np.where(rho > 0, y * np.sin(c) * np.cos(p0) / rho, 0))
        lon = l0 + np.arctan2(x * np.sin(c), rho * np.cos(p0) * np.cos(c) - y * np.sin(p0) * np.sin(c))
    return np.rad2deg(lon), np.rad2deg(lat)


def front_segments() -> list[dict]:
    """Frontal thrust features used, west to east, with their HimaTibetMap metadata."""
    g = json.load(open(HTM / "HimaTibetMap.geojson"))
    out = []
    for f in g["features"]:
        p, geom = f["properties"], f["geometry"]
        if geom["type"] != "LineString":
            continue
        c = np.asarray(geom["coordinates"], float)[:, :2]
        name = p.get("Name")
        bridge = (name is None and "thrust" in (p.get("Type") or "")
                  and c[:, 0].min() > 73.5 and c[:, 0].max() < 76.1
                  and c[:, 1].min() > 31.5 and c[:, 1].max() < 33.5)
        if name in ("Main Frontal Thrust", "Salt Range Frontal Fault") or bridge:
            if c[0, 0] > c[-1, 0]:
                c = c[::-1]
            out.append({"name": name or "unnamed thrust (Jammu sector bridge)", "id": p.get("Id"),
                        "source": p.get("Source"), "coords": c})
    return sorted(out, key=lambda s: s["coords"][:, 0].min())


def front_line() -> LineString:
    """One continuous west-to-east line through all frontal segments (km, projected)."""
    pts = np.vstack([s["coords"] for s in front_segments()])
    x, y = project(pts[:, 0], pts[:, 1])
    return LineString(np.column_stack([x, y]))


def signed_distance(lon, lat, line: LineString | None = None) -> np.ndarray:
    """km from the front; positive to the north (left of the west-to-east line), negative south."""
    line = line or front_line()
    x, y = project(lon, lat)
    out = np.empty(len(x))
    for i, (a, b) in enumerate(zip(x, y)):
        p = Point(a, b)
        s = line.project(p)
        q = line.interpolate(s)
        q2 = line.interpolate(min(s + 1.0, line.length))
        q1 = line.interpolate(max(s - 1.0, 0.0))
        cross = (q2.x - q1.x) * (b - q.y) - (q2.y - q1.y) * (a - q.x)
        out[i] = np.sign(cross) * p.distance(line)
    return out


def along_arc(lon, lat, line: LineString | None = None) -> np.ndarray:
    """km along the front from its western end, of the nearest point on the front."""
    line = line or front_line()
    x, y = project(lon, lat)
    return np.array([line.project(Point(a, b)) for a, b in zip(x, y)])


def arc_polygon(south_km: float, north_km: float, line: LineString | None = None) -> Polygon:
    """Band from south_km south of the front to north_km north of it (open ends; see study_region)."""
    line = line or front_line()
    north = line.offset_curve(north_km, join_style="round")   # positive offset = left = north
    south = line.offset_curve(-south_km, join_style="round")
    ring = list(south.coords) + list(north.coords)[::-1]
    poly = Polygon(ring)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly


def in_study_region(lon, lat, south_km: float = 50.0, north_km: float = 250.0,
                    line: LineString | None = None) -> np.ndarray:
    """The study region (D08): inside the band AND the nearest point on the front is not one of its
    two end points (points beyond the ends only see the front from one side). Used for events and cells."""
    line = line or front_line()
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    aa = along_arc(lon, lat, line)
    return inside(lon, lat, arc_polygon(south_km, north_km, line)) & (aa > 0.5) & (aa < line.length - 0.5)


def study_region_polygon(south_km: float = 50.0, north_km: float = 250.0, res_deg: float = 0.02) -> Polygon:
    """Polygon of in_study_region for maps and export: the band minus the zones beyond the front's ends,
    traced on a res_deg grid (boundary accurate to about res_deg)."""
    from shapely.geometry import box as sbox

    line = front_line()
    band = arc_polygon(south_km, north_km, line)
    xy = polygon_lonlat(band)
    lo = np.arange(xy[:, 0].min() - res_deg, xy[:, 0].max() + res_deg, res_deg)
    la = np.arange(xy[:, 1].min() - res_deg, xy[:, 1].max() + res_deg, res_deg)
    LO, LA = (a.ravel() for a in np.meshgrid(lo, la))
    inband = inside(LO, LA, band)
    aa = np.full(LO.size, np.nan)
    aa[inband] = along_arc(LO[inband], LA[inband], line)
    beyond = inband & ((aa <= 0.5) | (aa >= line.length - 0.5))
    if not beyond.any():
        return band
    h = res_deg / 2
    sq = []
    for a, b in zip(LO[beyond], LA[beyond]):
        x, y = project(np.array([a - h, a + h, a + h, a - h]), np.array([b - h, b - h, b + h, b + h]))
        sq.append(Polygon(np.column_stack([x, y])))
    poly = band.difference(unary_union(sq).buffer(1e-6))
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    return poly


def polygon_lonlat(poly: Polygon) -> np.ndarray:
    x, y = np.asarray(poly.exterior.coords).T
    lon, lat = unproject(x, y)
    return np.column_stack([lon, lat])


def inside(lon, lat, poly: Polygon) -> np.ndarray:
    from shapely import contains_xy
    x, y = project(lon, lat)
    return contains_xy(poly, x, y)


__all__ = ["project", "unproject", "front_segments", "front_line", "signed_distance", "along_arc",
           "arc_polygon", "polygon_lonlat", "inside", "in_study_region", "study_region_polygon", "unary_union"]
