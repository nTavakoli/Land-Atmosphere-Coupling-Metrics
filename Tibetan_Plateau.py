#!/usr/bin/env python
# coding: utf-8

"""
Plot representative CCI-GLEAM soil-moisture / evaporative-fraction relationships
at 5-10 grid cells over the Tibetan Plateau.

This script follows the same segmented-regression / BIC logic as the user's
CCI-GLEAM regime code, but only fits a small number of Tibetan Plateau grid cells.

Outputs
-------
1. Tibetan_Plateau_CCI_GLEAM_gridpoints.png
2. Tibetan_Plateau_CCI_GLEAM_gridpoints.pdf
3. Tibetan_Plateau_CCI_GLEAM_selected_points.csv

Selection modes
---------------
SELECTION_MODE = "fixed"
    Uses spatially distributed, pre-defined Tibetan Plateau target coordinates.
    This is recommended for a reviewer response because point selection is not
    conditioned on the resulting regime.

SELECTION_MODE = "auto_001"
    Uses the existing regime NetCDF to select spatially distributed grid cells
    classified as candidate 001. This is useful if you specifically want to show
    what candidate-001 scatter clouds look like across the Plateau.
"""

import os
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from scipy import optimize

warnings.filterwarnings("ignore")

# =============================================================================
# USER SETTINGS
# =============================================================================

CCI_ROOT = "/projects/COLA/land/CCI/v09.1/COMBINED"
GLEAM_DIR = "/projects/COLA/land/Nazanin/Paper/Datasets_res0.25/GLEAM"
REGIME_FILE = (
    "/projects/COLA/land/Nazanin/Paper/Dataset/Regime/"
    "Regime_SM_EF_CCI_GLEAM_0.25.nc"
)

OUTPUT_DIR = "/scratch/ntavakol/Dissertation/Dissertation18/Netcdf_files/Paper2"

START_DATE = "1980-01-01"
END_DATE = "2023-12-31"
MONTHS = [5, 6, 7, 8, 9]  # MJJAS, consistent with the >23N regime analysis
N_MIN = 670

# Choose between "fixed" and "auto_001".
SELECTION_MODE = "fixed"
N_POINTS = 8                 # anywhere from 5 to 10 is reasonable
MIN_SEPARATION_DEG = 2.5     # used only for auto_001

# Spatially distributed targets across the Tibetan Plateau.
# These are TARGET locations; the nearest common CCI/GLEAM 0.25-deg cell is used.
# Edit these if you prefer other locations.
FIXED_POINTS = [
    (32.0, 80.0, "W1"),
    (34.5, 83.5, "W2"),
    (31.0, 87.0, "CW1"),
    (35.0, 89.5, "CW2"),
    (32.5, 92.5, "C1"),
    (35.0, 95.0, "C2"),
    (31.5, 98.0, "E1"),
    (33.5, 101.0, "E2"),
]

# Approximate bounding box used only by auto_001 selection.
TP_LAT_MIN = 27.0
TP_LAT_MAX = 38.0
TP_LON_MIN = 75.0
TP_LON_MAX = 105.0

SHOW_SECOND_BEST = True
POINT_SIZE = 10
POINT_ALPHA = 0.22
BEST_LINEWIDTH = 2.8
SECOND_LINEWIDTH = 2.0

# =============================================================================
# MODEL DEFINITIONS -- same structure as your regime code
# =============================================================================

def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def model_110(theta, alpha_1, theta_w):
    return np.where(theta < theta_w, 0.0, alpha_1 * (theta - theta_w))


def model_011(theta, theta_w, delta, alpha_1):
    theta_star = theta_w + delta
    c = alpha_1 * (theta_star - theta_w)
    return np.where(theta < theta_star, alpha_1 * (theta - theta_w), c)


def model_111(theta, theta_w, delta, alpha_1):
    theta_star = theta_w + delta
    c = alpha_1 * (theta_star - theta_w)
    return np.piecewise(
        theta,
        [
            theta < theta_w,
            (theta_w <= theta) & (theta < theta_star),
            theta >= theta_star,
        ],
        [
            lambda t: 0.0,
            lambda t: alpha_1 * (t - theta_w),
            lambda t: c,
        ],
    )


MODEL_LABEL = {
    1: "001",
    2: "011",
    3: "111",
    4: "010",
    5: "110",
    6: "100",
}

MODEL_CODE_FROM_LABEL = {v: k for k, v in MODEL_LABEL.items()}


# =============================================================================
# SINGLE-GRID-CELL FIT
# =============================================================================

def fit_grid_point(SM_data, EF_data, N_min=N_MIN):
    """Fit the six candidate classes using the same logic as the supplied code.

    Returns
    -------
    dict or None
        A dictionary with cleaned data, parameters, BICs, RMSEs, best model,
        second-best model, and Delta-BIC.
    """

    SM_data = np.asarray(SM_data, dtype=float)
    EF_data = np.asarray(EF_data, dtype=float)

    valid_mask = np.isfinite(SM_data) & np.isfinite(EF_data)
    sm = SM_data[valid_mask]
    ef = EF_data[valid_mask]

    N = len(sm)
    if N == 0 or N < N_min:
        return None

    max_sm_value = np.max(sm)
    max_sm_count = np.sum(sm == max_sm_value)
    fraction_max_sm = (max_sm_count / N) * 100.0

    if fraction_max_sm >= 50.0:
        keep = sm < max_sm_value
        sm = sm[keep]
        ef = ef[keep]
        N = len(sm)
        if N == 0 or N < N_min:
            return None

    result = {
        "N": N,
        "fraction_max_SM": fraction_max_sm,
        "sm": sm,
        "ef": ef,
        "BIC_001": np.nan,
        "BIC_010": np.nan,
        "BIC_110": np.nan,
        "BIC_011": np.nan,
        "BIC_111": np.nan,
        "RMSE_001": np.nan,
        "RMSE_010": np.nan,
        "RMSE_110": np.nan,
        "RMSE_011": np.nan,
        "RMSE_111": np.nan,
        "RMSE_100": np.nan,
        "wp_010": np.nan,
        "wp_110": np.nan,
        "wp_011": np.nan,
        "wp_111": np.nan,
        "csm_011": np.nan,
        "csm_111": np.nan,
        "alpha_010": np.nan,
        "alpha_110": np.nan,
        "alpha_011": np.nan,
        "alpha_111": np.nan,
        "EFmax_001": np.nan,
        "EFmax_100": np.nan,
    }

    # -------------------------------------------------------------------------
    # 001: horizontal fit
    # -------------------------------------------------------------------------
    try:
        y_mean = np.mean(ef)
        pred = np.full_like(ef, y_mean)
        rss = np.sum((ef - pred) ** 2)
        result["EFmax_001"] = y_mean
        result["RMSE_001"] = rmse(ef, pred)
        if rss > 0 and np.isfinite(rss):
            k = 1
            result["BIC_001"] = N * np.log(rss / N) + k * np.log(N)
    except Exception:
        pass

    # -------------------------------------------------------------------------
    # 010: linear regression, positive slope, inferred wp in [0.01, 0.30]
    # -------------------------------------------------------------------------
    try:
        reg = LinearRegression()
        x = sm.reshape(-1, 1)
        reg.fit(x, ef)
        intercept = float(reg.intercept_)
        slope = float(reg.coef_[0])
        result["alpha_010"] = slope

        if slope > 0:
            wp = -intercept / slope
            if 0.01 <= wp <= 0.30:
                pred = reg.predict(x)
                rss = np.sum((ef - pred) ** 2)
                result["wp_010"] = wp
                result["RMSE_010"] = rmse(ef, pred)
                if rss > 0 and np.isfinite(rss):
                    k = 2
                    result["BIC_010"] = N * np.log(rss / N) + k * np.log(N)
    except Exception:
        pass

    # -------------------------------------------------------------------------
    # 110
    # -------------------------------------------------------------------------
    try:
        p0 = [1.0, np.min(sm)]
        popt, _ = optimize.curve_fit(
            model_110,
            sm,
            ef,
            p0=p0,
            bounds=([0.0, np.min(sm)], [np.inf, np.max(sm)]),
            maxfev=20000,
        )
        alpha, wp = popt
        pred = model_110(sm, *popt)
        rss = np.sum((ef - pred) ** 2)
        result["alpha_110"] = alpha
        result["wp_110"] = wp
        result["RMSE_110"] = rmse(ef, pred)

        if rss > 0 and np.isfinite(rss) and 0.01 <= wp <= 0.30:
            dry_points = np.sum(sm <= wp)
            wet_points = np.sum(sm > wp)
            # Preserves the CURRENT supplied code: >=3 points on each side.
            if dry_points >= 3 and wet_points >= 3:
                k = 2
                result["BIC_110"] = N * np.log(rss / N) + k * np.log(N)
    except Exception:
        pass

    # -------------------------------------------------------------------------
    # 011
    # -------------------------------------------------------------------------
    try:
        p0 = [
            np.min(sm),
            max((np.max(sm) - np.min(sm)) / 2.0, 1e-5),
            1.0,
        ]
        popt, _ = optimize.curve_fit(
            model_011,
            sm,
            ef,
            p0=p0,
            bounds=(
                [np.min(sm), 1e-6, 0.0],
                [np.max(sm), max(np.max(sm) - np.min(sm), 1e-6), np.inf],
            ),
            maxfev=30000,
        )
        wp, delta, alpha = popt
        csm = wp + delta
        pred = model_011(sm, *popt)
        rss = np.sum((ef - pred) ** 2)

        result["wp_011"] = wp
        result["csm_011"] = csm
        result["alpha_011"] = alpha
        result["RMSE_011"] = rmse(ef, pred)

        if rss > 0 and np.isfinite(rss) and 0.01 <= wp <= 0.30:
            wet_points = np.sum(sm > csm)
            trans_points = np.sum((sm >= wp) & (sm <= csm))
            if wet_points >= 10 and trans_points >= 10:
                k = 3
                result["BIC_011"] = N * np.log(rss / N) + k * np.log(N)
    except Exception:
        pass

    # -------------------------------------------------------------------------
    # 111
    # -------------------------------------------------------------------------
    try:
        p0 = [
            np.min(sm),
            max((np.max(sm) - np.min(sm)) / 2.0, 1e-5),
            1.0,
        ]
        popt, _ = optimize.curve_fit(
            model_111,
            sm,
            ef,
            p0=p0,
            bounds=(
                [np.min(sm), 1e-6, 0.0],
                [np.max(sm), max(np.max(sm) - np.min(sm), 1e-6), np.inf],
            ),
            maxfev=30000,
        )
        wp, delta, alpha = popt
        csm = wp + delta
        pred = model_111(sm, *popt)
        rss = np.sum((ef - pred) ** 2)

        result["wp_111"] = wp
        result["csm_111"] = csm
        result["alpha_111"] = alpha
        result["RMSE_111"] = rmse(ef, pred)

        if rss > 0 and np.isfinite(rss) and 0.01 <= wp <= 0.30:
            wet_points = np.sum(sm > csm)
            dry_points = np.sum(sm < wp)
            trans_points = np.sum((sm >= wp) & (sm <= csm))
            if wet_points >= 10 and dry_points >= 3 and trans_points >= 10:
                k = 3
                result["BIC_111"] = N * np.log(rss / N) + k * np.log(N)
    except Exception:
        pass

    # -------------------------------------------------------------------------
    # Best model based on BIC among 001, 011, 111, 010, 110
    # -------------------------------------------------------------------------
    candidate_bics = {
        1: result["BIC_001"],
        2: result["BIC_011"],
        3: result["BIC_111"],
        4: result["BIC_010"],
        5: result["BIC_110"],
    }
    finite = {k: v for k, v in candidate_bics.items() if np.isfinite(v)}
    if not finite:
        return None

    ordered = sorted(finite.items(), key=lambda kv: kv[1])
    best_code = ordered[0][0]
    best_bic = ordered[0][1]
    second_code = ordered[1][0] if len(ordered) > 1 else None
    second_bic = ordered[1][1] if len(ordered) > 1 else np.nan

    # Special 100 reclassification from 001, exactly as in supplied code.
    if best_code == 1:
        condition_mask = (ef <= 0.2) & (sm <= 0.1)
        fraction_condition = (np.sum(condition_mask) / N) * 100.0
        if fraction_condition >= 50.0:
            best_code = 6
            result["EFmax_100"] = result["EFmax_001"]
            result["RMSE_100"] = result["RMSE_001"]

    result["best_code"] = best_code
    result["best_label"] = MODEL_LABEL[best_code]
    result["best_bic"] = best_bic
    result["second_code"] = second_code
    result["second_label"] = MODEL_LABEL[second_code] if second_code is not None else None
    result["second_bic"] = second_bic
    result["delta_bic"] = second_bic - best_bic if np.isfinite(second_bic) else np.nan

    return result


# =============================================================================
# PREDICT A MODEL ON AN X GRID
# =============================================================================

def predict_model(x, fit, model_code):
    x = np.asarray(x, dtype=float)

    # 001 and 100 are the same horizontal fit; 100 is a physical reclassification.
    if model_code in (1, 6):
        y0 = fit["EFmax_001"]
        return np.full_like(x, y0, dtype=float)

    if model_code == 4:  # 010
        slope = fit["alpha_010"]
        wp = fit["wp_010"]
        if not (np.isfinite(slope) and np.isfinite(wp)):
            return None
        return slope * (x - wp)

    if model_code == 5:  # 110
        alpha = fit["alpha_110"]
        wp = fit["wp_110"]
        if not (np.isfinite(alpha) and np.isfinite(wp)):
            return None
        return model_110(x, alpha, wp)

    if model_code == 2:  # 011
        alpha = fit["alpha_011"]
        wp = fit["wp_011"]
        csm = fit["csm_011"]
        if not all(np.isfinite([alpha, wp, csm])):
            return None
        delta = csm - wp
        return model_011(x, wp, delta, alpha)

    if model_code == 3:  # 111
        alpha = fit["alpha_111"]
        wp = fit["wp_111"]
        csm = fit["csm_111"]
        if not all(np.isfinite([alpha, wp, csm])):
            return None
        delta = csm - wp
        return model_111(x, wp, delta, alpha)

    return None


# =============================================================================
# DATA LOADING HELPERS
# =============================================================================

def subset_lat(da_or_ds, lat_min, lat_max):
    """Subset latitude correctly whether the coordinate is ascending or descending."""
    lat = da_or_ds["lat"]
    if float(lat[0]) < float(lat[-1]):
        return da_or_ds.sel(lat=slice(lat_min, lat_max))
    return da_or_ds.sel(lat=slice(lat_max, lat_min))


def load_cci_gleam_tp():
    print("Collecting CCI files...")
    cci_files = []
    for year in range(1980, 2024):
        cci_files.extend(
            glob.glob(
                os.path.join(
                    CCI_ROOT,
                    str(year),
                    "ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-*.nc",
                )
            )
        )
    cci_files = sorted(cci_files)
    if not cci_files:
        raise FileNotFoundError("No CCI soil-moisture files found.")

    print(f"Found {len(cci_files)} CCI files.")
    sm_ds = xr.open_mfdataset(
        cci_files,
        combine="by_coords",
        preprocess=lambda x: x.sortby("time"),
        chunks=None,
    )

    ef_files = sorted(glob.glob(os.path.join(GLEAM_DIR, "EF_*_GLEAM_v4.1a.nc")))
    if not ef_files:
        raise FileNotFoundError("No GLEAM EF files found.")

    print(f"Found {len(ef_files)} GLEAM EF files.")
    ef_ds = xr.open_mfdataset(
        ef_files,
        combine="by_coords",
        preprocess=lambda x: x.sortby("time"),
        chunks=None,
    )

    if "sm" not in sm_ds:
        raise KeyError(f"Variable 'sm' not found in CCI dataset. Variables: {list(sm_ds.data_vars)}")
    if "EF" not in ef_ds:
        raise KeyError(f"Variable 'EF' not found in GLEAM dataset. Variables: {list(ef_ds.data_vars)}")

    sm = sm_ds["sm"].sel(time=slice(START_DATE, END_DATE))
    ef = ef_ds["EF"].sel(time=slice(START_DATE, END_DATE))

    # Round coordinates just as in your regime script.
    sm = sm.assign_coords(lat=sm["lat"].round(4), lon=sm["lon"].round(4))
    ef = ef.assign_coords(lat=ef["lat"].round(4), lon=ef["lon"].round(4))

    # Restrict to a Tibetan Plateau bounding box BEFORE alignment for efficiency.
    sm = subset_lat(sm, TP_LAT_MIN, TP_LAT_MAX).sel(lon=slice(TP_LON_MIN, TP_LON_MAX))
    ef = subset_lat(ef, TP_LAT_MIN, TP_LAT_MAX).sel(lon=slice(TP_LON_MIN, TP_LON_MAX))

    # Warm season only: MJJAS.
    sm = sm.where(sm["time.month"].isin(MONTHS), drop=True)
    ef = ef.where(ef["time.month"].isin(MONTHS), drop=True)

    # Match the common time/space coordinates.
    sm, ef = xr.align(sm, ef, join="inner")

    print("Aligned CCI/GLEAM dimensions:")
    print("  SM:", sm.sizes)
    print("  EF:", ef.sizes)

    return sm, ef


# =============================================================================
# POINT SELECTION
# =============================================================================

def nearest_unique_fixed_points(sm):
    """Snap fixed target coordinates to unique grid cells."""
    selected = []
    used = set()

    for lat0, lon0, label in FIXED_POINTS[:N_POINTS]:
        cell = sm.sel(lat=lat0, lon=lon0, method="nearest")
        lat = float(cell["lat"].values)
        lon = float(cell["lon"].values)
        key = (lat, lon)
        if key in used:
            continue
        used.add(key)
        selected.append({"lat": lat, "lon": lon, "site": label})

    if len(selected) < min(N_POINTS, len(FIXED_POINTS)):
        print("Warning: some target coordinates snapped to duplicate cells.")

    return selected


def _distance_deg(p1, p2):
    """Approximate geographic distance in degrees, longitude scaled by cos(latitude)."""
    lat1, lon1 = p1
    lat2, lon2 = p2
    mean_lat = np.deg2rad((lat1 + lat2) / 2.0)
    dx = (lon1 - lon2) * np.cos(mean_lat)
    dy = lat1 - lat2
    return np.sqrt(dx * dx + dy * dy)


def select_auto_001_points(sm):
    """Select spatially spread candidate-001 points from the existing regime NetCDF."""
    if not os.path.exists(REGIME_FILE):
        raise FileNotFoundError(
            f"SELECTION_MODE='auto_001' requires the existing regime file:\n{REGIME_FILE}"
        )

    reg = xr.open_dataset(REGIME_FILE)
    if "Best_Model_BIC" not in reg:
        raise KeyError("Best_Model_BIC not found in regime NetCDF.")

    reg = subset_lat(reg, TP_LAT_MIN, TP_LAT_MAX).sel(lon=slice(TP_LON_MIN, TP_LON_MAX))

    # Candidate 001 and, when present, adequate N.
    mask = reg["Best_Model_BIC"] == 1
    if "N" in reg:
        mask = mask & (reg["N"] >= N_MIN)

    # Restrict to cells also available in the aligned plotting data.
    reg = reg.sel(lat=sm["lat"], lon=sm["lon"])
    mask = mask.sel(lat=sm["lat"], lon=sm["lon"])

    # Delta-BIC: second-smallest valid BIC minus BIC_001.
    bic_names = ["BIC_010", "BIC_110", "BIC_011", "BIC_111"]
    available_bics = [name for name in bic_names if name in reg]

    if "BIC_001 or BIC_100" in reg and available_bics:
        others = xr.concat([reg[name] for name in available_bics], dim="candidate")
        second = others.min("candidate", skipna=True)
        delta = second - reg["BIC_001 or BIC_100"]
    else:
        delta = xr.full_like(reg["Best_Model_BIC"], np.nan, dtype=float)

    lat2d, lon2d = xr.broadcast(reg["lat"], reg["lon"])
    lat_vals = lat2d.where(mask).values.ravel()
    lon_vals = lon2d.where(mask).values.ravel()
    delta_vals = delta.where(mask).values.ravel()

    valid = np.isfinite(lat_vals) & np.isfinite(lon_vals)
    lat_vals = lat_vals[valid]
    lon_vals = lon_vals[valid]
    delta_vals = delta_vals[valid]

    if len(lat_vals) == 0:
        raise RuntimeError("No candidate-001 cells found in the Tibetan Plateau bounding box.")

    candidates = [
        {"lat": float(la), "lon": float(lo), "delta_bic_map": float(db) if np.isfinite(db) else np.nan}
        for la, lo, db in zip(lat_vals, lon_vals, delta_vals)
    ]

    # Start with strongest available Delta-BIC; if Delta-BIC is all NaN, use central point.
    finite_db = [c for c in candidates if np.isfinite(c["delta_bic_map"])]
    if finite_db:
        first = max(finite_db, key=lambda c: c["delta_bic_map"])
    else:
        center = ((TP_LAT_MIN + TP_LAT_MAX) / 2.0, (TP_LON_MIN + TP_LON_MAX) / 2.0)
        first = min(candidates, key=lambda c: _distance_deg((c["lat"], c["lon"]), center))

    selected = [first]

    # Greedy farthest-point sampling for spatial spread.
    remaining = [c for c in candidates if not (c["lat"] == first["lat"] and c["lon"] == first["lon"])]

    while len(selected) < N_POINTS and remaining:
        # Prefer candidates with at least MIN_SEPARATION_DEG from all selected cells.
        scored = []
        for c in remaining:
            dmin = min(
                _distance_deg((c["lat"], c["lon"]), (s["lat"], s["lon"]))
                for s in selected
            )
            scored.append((dmin, c))

        eligible = [(d, c) for d, c in scored if d >= MIN_SEPARATION_DEG]
        if eligible:
            # Among widely separated points, favor stronger Delta-BIC slightly.
            def rank(item):
                d, c = item
                db = c["delta_bic_map"] if np.isfinite(c["delta_bic_map"]) else 0.0
                return (d, db)

            _, chosen = max(eligible, key=rank)
        else:
            _, chosen = max(scored, key=lambda item: item[0])

        selected.append(chosen)
        remaining = [
            c for c in remaining
            if not (c["lat"] == chosen["lat"] and c["lon"] == chosen["lon"])
        ]

    for i, c in enumerate(selected, start=1):
        c["site"] = f"P{i}"

    return selected


# =============================================================================
# EXTRACT, FIT, AND PLOT
# =============================================================================

def extract_point_data(sm, ef, point):
    sm_pt = sm.sel(lat=point["lat"], lon=point["lon"], method="nearest")
    ef_pt = ef.sel(lat=point["lat"], lon=point["lon"], method="nearest")
    sm_pt, ef_pt = xr.align(sm_pt, ef_pt, join="inner")

    valid = np.isfinite(sm_pt.values) & np.isfinite(ef_pt.values)

    return {
        "sm": np.asarray(sm_pt.values)[valid],
        "ef": np.asarray(ef_pt.values)[valid],
        "time": pd.DatetimeIndex(sm_pt["time"].values[valid]),
        "lat": float(sm_pt["lat"].values),
        "lon": float(sm_pt["lon"].values),
    }


def make_figure(sm, ef, selected_points):
    fitted = []

    for p in selected_points:
        data = extract_point_data(sm, ef, p)
        fit = fit_grid_point(data["sm"], data["ef"], N_min=N_MIN)
        if fit is None:
            print(
                f"Skipping {p['site']} ({data['lat']:.2f}, {data['lon']:.2f}): "
                f"fewer than N_MIN={N_MIN} valid observations or no valid fit."
            )
            continue

        # Recreate the exact cleaning mask for time/month values so point colors match fit data.
        raw_sm = data["sm"]
        raw_ef = data["ef"]
        raw_time = data["time"]

        max_sm = np.max(raw_sm)
        frac_max = (np.sum(raw_sm == max_sm) / len(raw_sm)) * 100.0
        if frac_max >= 50.0:
            keep = raw_sm < max_sm
            clean_time = raw_time[keep]
        else:
            clean_time = raw_time

        record = {
            **p,
            **data,
            "clean_time": clean_time,
            "fit": fit,
        }
        fitted.append(record)

    if len(fitted) == 0:
        raise RuntimeError("No selected Tibetan Plateau points had a valid fit.")

    # SM (x-axis) range fixed to 0-1 as requested.
    xmin = 0.0
    xmax = 1.0

    n = len(fitted)
    ncols = 4 if n >= 7 else 3
    nrows = int(np.ceil(n / ncols))

    # NOTE: map/location panel removed -- figure now contains only the
    # scatter panels (plus a shared month legend at the bottom).
    fig = plt.figure(figsize=(4.2 * ncols, 3.8 * nrows + 1.0))
    gs = fig.add_gridspec(
        nrows,
        ncols,
        hspace=0.42,
        wspace=0.28,
    )

    month_names = {5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep"}
    month_handles = []

    # -------------------------------------------------------------------------
    # Scatter panels
    # -------------------------------------------------------------------------
    for i, r in enumerate(fitted):
        row = i // ncols
        col = i % ncols
        ax = fig.add_subplot(gs[row, col])

        fit = r["fit"]
        sm_clean = fit["sm"]
        ef_clean = fit["ef"]
        months = r["clean_time"].month.values

        panel_handles = []
        for month in MONTHS:
            mask = months == month
            h = ax.scatter(
                sm_clean[mask],
                ef_clean[mask],
                s=POINT_SIZE,
                alpha=POINT_ALPHA,
                label=month_names[month],
            )
            panel_handles.append(h)

        if i == 0:
            month_handles = panel_handles

        xline = np.linspace(xmin, xmax, 500)
        ybest = predict_model(xline, fit, fit["best_code"])
        if ybest is not None:
            ax.plot(
                xline,
                ybest,
                linewidth=BEST_LINEWIDTH,
                label=f"Best: {fit['best_label']}",
            )

        if SHOW_SECOND_BEST and fit["second_code"] is not None:
            ysecond = predict_model(xline, fit, fit["second_code"])
            if ysecond is not None:
                ax.plot(
                    xline,
                    ysecond,
                    linestyle="--",
                    linewidth=SECOND_LINEWIDTH,
                    label=f"2nd: {fit['second_label']}",
                )

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.20)

        if col == 0:
            ax.set_ylabel("Evaporative fraction")
        if row == nrows - 1:
            ax.set_xlabel("CCI surface soil moisture (m³ m⁻³)")

        # Title: site, coordinates, best model, and N only
        # (delta-BIC and second-best model removed from the title).
        ax.set_title(
            f"{r['site']}: {r['lat']:.2f}°N, {r['lon']:.2f}°E\n"
            f"best={fit['best_label']}, N={fit['N']}",
            fontsize=10,
        )

    # Turn off unused panel slots.
    for j in range(len(fitted), nrows * ncols):
        row = j // ncols
        col = j % ncols
        ax = fig.add_subplot(gs[row, col])
        ax.axis("off")

    # One common month legend.
    if month_handles:
        fig.legend(
            month_handles,
            [month_names[m] for m in MONTHS],
            loc="lower center",
            ncol=5,
            frameon=False,
            bbox_to_anchor=(0.5, 0.01),
            title="Month",
        )

    fig.suptitle(
        "CCI-GLEAM warm-season SM-EF relationships over the Tibetan Plateau (MJJAS, 1980-2023)",
        y=0.995,
        fontsize=15,
    )
    fig.subplots_adjust(bottom=0.12, top=0.92)

    return fig, fitted


def save_summary_csv(fitted, out_csv):
    rows = []
    for r in fitted:
        fit = r["fit"]
        rows.append(
            {
                "site": r["site"],
                "lat": r["lat"],
                "lon": r["lon"],
                "N": fit["N"],
                "best_model": fit["best_label"],
                "second_best_model": fit["second_label"],
                "best_BIC": fit["best_bic"],
                "second_best_BIC": fit["second_bic"],
                "delta_BIC": fit["delta_bic"],
                "BIC_001": fit["BIC_001"],
                "BIC_010": fit["BIC_010"],
                "BIC_110": fit["BIC_110"],
                "BIC_011": fit["BIC_011"],
                "BIC_111": fit["BIC_111"],
                "wp_010": fit["wp_010"],
                "wp_110": fit["wp_110"],
                "wp_011": fit["wp_011"],
                "wp_111": fit["wp_111"],
                "csm_011": fit["csm_011"],
                "csm_111": fit["csm_111"],
            }
        )

    pd.DataFrame(rows).to_csv(out_csv, index=False)


# =============================================================================
# MAIN
# =============================================================================

def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    sm, ef = load_cci_gleam_tp()

    if SELECTION_MODE.lower() == "fixed":
        selected = nearest_unique_fixed_points(sm)
    elif SELECTION_MODE.lower() == "auto_001":
        selected = select_auto_001_points(sm)
    else:
        raise ValueError("SELECTION_MODE must be 'fixed' or 'auto_001'.")

    print("\nSelected grid cells:")
    for p in selected:
        extra = ""
        if "delta_bic_map" in p and np.isfinite(p["delta_bic_map"]):
            extra = f", map ΔBIC={p['delta_bic_map']:.2f}"
        print(f"  {p['site']}: {p['lat']:.2f}°N, {p['lon']:.2f}°E{extra}")

    fig, fitted = make_figure(sm, ef, selected)

    out_png = os.path.join(OUTPUT_DIR, "Tibetan_Plateau_CCI_GLEAM_gridpoints.png")
    #out_pdf = os.path.join(OUTPUT_DIR, "Tibetan_Plateau_CCI_GLEAM_gridpoints.pdf")
    out_csv = os.path.join(OUTPUT_DIR, "Tibetan_Plateau_CCI_GLEAM_selected_points.csv")

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    save_summary_csv(fitted, out_csv)
    plt.close(fig)

    print("\nSaved:")
    print(" ", out_png)
    #print(" ", out_pdf)
    print(" ", out_csv)

    print("\nFinal fitted grid-cell summary:")
    for r in fitted:
        fit = r["fit"]
        print(
            f"  {r['site']}: ({r['lat']:.2f}, {r['lon']:.2f}) "
            f"best={fit['best_label']}, second={fit['second_label']}, "
            f"N={fit['N']}, ΔBIC={fit['delta_bic']:.2f}"
        )


if __name__ == "__main__":
    main()