"""Bayesian Magnitude of Completeness (Mignan et al., 2011).

Port of rseismNet R/bmc.R (commit 34264097f3c1fe3ca5f78d8ae673599903418e1c).

Differences from R are deliberate, listed here, and switchable where they change numbers:
  * Extra diagnostic columns (n_events, d_kth, radius_km, prior_only) are returned.
  * R's sapply matrix-collapse bug (bootstrap crash when every cell has >= nmin events)
    is not reproduced.
  * bmc_prior(support="data") falls back to the calibrated prior with the *requested* kth
    (R hard-codes kth=4); set r_compat_fallback=True to reproduce R. Fallbacks are recorded.
  * The calibrated-prior residual line in R lacks parentheses; this only shifts residuals
    by a constant, so sigma (an SD) is identical. Implemented with correct parentheses.
  * support="data" uses scipy curve_fit instead of R nls (optimisers differ). Fits with
    c1 <= 0 or c2 <= 0 are rejected as non-physical (require_physical=True) and fall back.
  * R labels a calibrated prior support="default" and nests the fallback result inside
    params; here support is "calibrated" / "calibrated(fallback)" with a reason string.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from .fmd import mc_val
from .rcompat import r_round, r_sd, r_seq

EARTH_RADIUS_FAST_KM = 6378.1  # rseismNet d.geogr2km "fast"
EARTH_RADIUS_HAV_M = 6378137.0  # geosphere::distHaversine default

TAIWAN_PRIOR = {
    3: {"c1": 4.81, "c2": 0.0883, "c3": -4.36, "sigma": 0.19},
    4: {"c1": 5.96, "c2": 0.0803, "c3": -5.80, "sigma": 0.18},
    5: {"c1": 9.42, "c2": 0.0598, "c3": -9.60, "sigma": 0.18},
}


# ---------------------------------------------------------------- distances
def dist_km(lon0: float, lat0: float, lons, lats, method: str = "fast") -> np.ndarray:
    """Distance (km) from one point to many. Port of rseismNet::d.geogr2km."""
    lons = np.asarray(lons, dtype=float)
    lats = np.asarray(lats, dtype=float)
    if method == "fast":
        lat_km = EARTH_RADIUS_FAST_KM * math.pi / 180
        lon_km = EARTH_RADIUS_FAST_KM * math.cos(lat0 * math.pi / 180) * math.pi / 180
        return np.sqrt(((lon0 - lons) * lon_km) ** 2 + ((lat0 - lats) * lat_km) ** 2)
    if method == "haversine":
        p1, p2 = math.radians(lat0), np.radians(lats)
        dlat = p2 - p1
        dlon = np.radians(lons) - math.radians(lon0)
        a = np.sin(dlat / 2) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
        return 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a)) * EARTH_RADIUS_HAV_M * 1e-3
    raise ValueError(f"unknown distance method {method!r}")


def kth_nearest(grid: pd.DataFrame, stations: pd.DataFrame, kth: int, method: str) -> np.ndarray:
    """Distance from each grid cell centre to its kth nearest station (NaN if < kth stations)."""
    st_lon, st_lat = stations["lon"].to_numpy(float), stations["lat"].to_numpy(float)
    out = np.full(len(grid), np.nan)
    if len(stations) < kth:
        return out
    for i, (lo, la) in enumerate(zip(grid["lon"].to_numpy(), grid["lat"].to_numpy())):
        d = dist_km(lo, la, st_lon, st_lat, method)
        out[i] = np.partition(d, kth - 1)[kth - 1]
    return out


# ---------------------------------------------------------------- grid
def make_grid(box, dbin: float) -> pd.DataFrame:
    """expand.grid(lon = seq(box[0], box[1], dbin), lat = seq(box[2], box[3], dbin)); lon fastest."""
    lon = r_seq(box[0], box[1], dbin)
    lat = r_seq(box[2], box[3], dbin)
    LON, LAT = np.meshgrid(lon, lat)  # rows = lat, cols = lon -> ravel gives lon fastest
    return pd.DataFrame({"lon": LON.ravel(), "lat": LAT.ravel()})


def default_box(seism: pd.DataFrame) -> list[float]:
    return [
        math.floor(seism["lon"].min()), math.ceil(seism["lon"].max()),
        math.floor(seism["lat"].min()), math.ceil(seism["lat"].max()),
    ]


def prior_radius(d_kth: np.ndarray, params: dict, dbin: float) -> np.ndarray:
    """Optimal sampling radius R = (d_high - d_low)/2 (paper Eq. for Delta d), floored at the
    half cell diagonal Rmin = sqrt(2)*dbin/2*111 km. NaN where the power is undefined."""
    c1, c2, c3, s = params["c1"], params["c2"], params["c3"], params["sigma"]
    mc_pred = c1 * d_kth**c2 + c3
    with np.errstate(invalid="ignore"):
        dlow = (((mc_pred - s) - c3) / c1) ** (1 / c2)
        dhigh = (((mc_pred + s) - c3) / c1) ** (1 / c2)
    R = (dhigh - dlow) / 2
    rmin = math.sqrt(2) * dbin / 2 * 111
    R = np.where(R <= rmin, rmin, R)  # NaN stays NaN (comparison is False), as in R
    return R


# ---------------------------------------------------------------- observed Mc
def mc_geogr(
    seism: pd.DataFrame,
    method: str = "mode",
    mapping: str = "circle.opt",
    mbin: float = 0.1,
    box=None,
    dbin: float | None = None,
    nmin: int | None = None,
    R: float = 30.0,
    stations: pd.DataFrame | None = None,
    kth: int = 4,
    params: dict | None = None,
    dist_calc: str = "fast",
    n_bootstrap: int = 0,
    rng: np.random.Generator | None = None,
    grid: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Map observed Mc per grid cell. Port of rseismNet::mc.geogr.

    Returns lon, lat, mc_obs, sigma_obs plus n_events, d_kth, radius_km.
    `grid` (lon, lat cell centres) replaces the box grid, e.g. to keep only cells inside a study
    polygon (project extension; with grid=None behaviour is identical to R). `dbin` is still needed
    for the minimum radius.
    """
    if box is None:
        box = default_box(seism)
    if dbin is None:
        dbin = (box[1] - box[0]) / 10
    if nmin is None:
        nmin = 4 if method == "mode" else 50
    rng = rng if rng is not None else np.random.default_rng()

    grid = make_grid(box, dbin) if grid is None else grid[["lon", "lat"]].reset_index(drop=True)
    n = len(grid)
    ev_lon, ev_lat = seism["lon"].to_numpy(float), seism["lat"].to_numpy(float)
    mags = seism["m"].to_numpy(float)
    d_kth = np.full(n, np.nan)
    radius = np.full(n, np.nan)

    if mapping == "grid":
        members = [
            np.nonzero(
                (ev_lon >= lo - dbin / 2) & (ev_lon < lo + dbin / 2)
                & (ev_lat >= la - dbin / 2) & (ev_lat < la + dbin / 2)
            )[0]
            for lo, la in zip(grid["lon"], grid["lat"])
        ]
    elif mapping in ("circle.cst", "circle.opt"):
        if mapping == "circle.cst":
            radius[:] = R
        else:
            if stations is None:
                raise ValueError("circle.opt needs stations")
            d_kth = kth_nearest(grid, stations, kth, dist_calc)
            p = params if params is not None else TAIWAN_PRIOR[kth]
            radius = prior_radius(d_kth, p, dbin)
        members = []
        for i, (lo, la) in enumerate(zip(grid["lon"], grid["lat"])):
            r = dist_km(lo, la, ev_lon, ev_lat, dist_calc)
            members.append(np.nonzero(r <= radius[i])[0])  # NaN radius -> no events
    else:
        raise ValueError(f"unknown mapping {mapping!r}")

    n_ev = np.array([len(ix) for ix in members])
    mc_obs = np.full(n, np.nan)
    sigma_obs = np.full(n, np.nan)
    digits = int(round(math.log10(1 / mbin)))
    for i, ix in enumerate(members):
        if len(ix) < nmin:
            continue
        mi = mags[ix]
        if n_bootstrap > 0:
            boots = np.array([
                mc_val(rng.choice(mi, size=mi.size, replace=True), method, mbin)
                for _ in range(n_bootstrap)
            ])
            mc_obs[i] = r_round(np.nanmean(boots), digits)
            sigma_obs[i] = r_sd(boots)
        else:
            mc_obs[i] = mc_val(mi, method, mbin)

    out = grid.copy()
    out["mc_obs"] = mc_obs
    out["sigma_obs"] = sigma_obs
    out["n_events"] = n_ev
    out["d_kth"] = d_kth
    out["radius_km"] = radius
    return out


# ---------------------------------------------------------------- prior
def _powerlaw(d, c1, c2, c3):
    return c1 * d**c2 + c3


def bmc_prior(
    mc_obs: pd.DataFrame,
    stations: pd.DataFrame,
    kth: int = 4,
    support: str = "calibrated",
    dist_calc: str = "fast",
    r_compat_fallback: bool = False,
    require_physical: bool = True,
) -> tuple[dict, pd.DataFrame]:
    """Fit or calibrate the prior Mc_pred = c1*d_k^c2 + c3. Port of rseismNet::bmc.prior.

    Returns (params, data) where data = mc_obs with a d_kth column. params has
    c1, c2, c3, sigma, kth, support, n_fit, fallback.
    """
    d_kth = kth_nearest(mc_obs, stations, kth, dist_calc)
    mc = mc_obs["mc_obs"].to_numpy(float)
    ok = ~np.isnan(mc) & ~np.isnan(d_kth)

    if support == "default":
        params = dict(TAIWAN_PRIOR[kth])
    elif support == "calibrated":
        params = dict(TAIWAN_PRIOR[kth])
        resid = mc - _powerlaw(d_kth, params["c1"], params["c2"], params["c3"])
        params["c3"] = params["c3"] + np.nanmean(resid[ok])
        resid_cal = mc - _powerlaw(d_kth, params["c1"], params["c2"], params["c3"])
        params["sigma"] = r_sd(resid_cal[ok])
    elif support == "data":
        params = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt, _ = curve_fit(_powerlaw, d_kth[ok], mc[ok], p0=[1.0, 0.5, -1.0], maxfev=10000)
            if not np.all(np.isfinite(popt)):
                raise RuntimeError("non-finite fit")
            if require_physical and (popt[0] <= 0 or popt[1] <= 0):
                # Mc must increase with station distance: c1 > 0 and c2 > 0. Seen on the
                # rseismNet reference data, where R's nls failed and scipy returned c1 < 0, c2 ~ 0.
                raise RuntimeError(f"non-physical fit c1={popt[0]:.3g}, c2={popt[1]:.3g}")
            resid = mc[ok] - _powerlaw(d_kth[ok], *popt)
            params = {"c1": popt[0], "c2": popt[1], "c3": popt[2], "sigma": r_sd(resid)}
        except (RuntimeError, ValueError, TypeError) as e:
            fb_k = 4 if r_compat_fallback else kth
            params, _ = bmc_prior(mc_obs, stations, fb_k, "calibrated", dist_calc)
            params["fallback"] = f"data fit failed ({e}); calibrated kth={fb_k} used"
            data = mc_obs.copy()
            data["d_kth"] = d_kth
            params["support"] = "calibrated(fallback)"
            return params, data
    else:
        raise ValueError(f"unknown support {support!r}")

    params.update(kth=kth, support=support, n_fit=int(ok.sum()))
    params.setdefault("fallback", None)
    data = mc_obs.copy()
    data["d_kth"] = d_kth
    return params, data


def mc_pred_from(params: dict, d_kth) -> np.ndarray:
    return _powerlaw(np.asarray(d_kth, float), params["c1"], params["c2"], params["c3"])


# ---------------------------------------------------------------- posterior
def bmc_bayes(mc_obs: pd.DataFrame, mc_pred, sigma_pred) -> pd.DataFrame:
    """Gaussian prior x Gaussian likelihood. Port of rseismNet::bmc.bayes.

    Where mc_obs or sigma_obs is missing, the posterior equals the prior (prior_only=True).
    """
    mo = mc_obs["mc_obs"].to_numpy(float)
    so = mc_obs["sigma_obs"].to_numpy(float)
    mp = np.asarray(mc_pred, float)
    sp = np.asarray(sigma_pred, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        post = (mp * so**2 + mo * sp**2) / (sp**2 + so**2)
        spost = np.sqrt((sp**2 * so**2) / (sp**2 + so**2))
    prior_only = np.isnan(post)
    post = np.where(prior_only, mp, post)
    spost = np.where(prior_only, sp, spost)
    out = mc_obs.copy()
    out["mc_pred"] = mp
    out["sigma_pred"] = sp
    out["mc_post"] = post
    out["sigma_post"] = spost
    out["prior_only"] = prior_only
    return out


def bmc(
    seism: pd.DataFrame,
    stations: pd.DataFrame,
    mbin: float = 0.1,
    box=None,
    dbin: float | None = None,
    kth: int = 4,
    dist_calc: str = "fast",
    n_bootstrap: int = 200,
    rng: np.random.Generator | None = None,
) -> tuple[pd.DataFrame, dict]:
    """The rseismNet::bmc 'fast' wrapper: optimised observed map with default prior radii,
    calibrated prior, Bayesian combination. Returns (result, prior_params)."""
    obs = mc_geogr(seism, "mode", "circle.opt", mbin=mbin, box=box, dbin=dbin, nmin=4,
                   stations=stations, kth=kth, dist_calc=dist_calc,
                   n_bootstrap=n_bootstrap, rng=rng)
    params, data = bmc_prior(obs, stations, kth=kth, support="calibrated", dist_calc=dist_calc)
    mp = mc_pred_from(params, data["d_kth"])
    res = bmc_bayes(obs, mp, np.full(len(obs), params["sigma"]))
    return res, params
