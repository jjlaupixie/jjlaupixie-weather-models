import argparse
import os
import shutil
import warnings
from datetime import datetime, timedelta, timezone

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from herbie import Herbie

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration (3-Model Severe Suite — Balanced Speed & Range)
# ---------------------------------------------------------------------------
BASE_OUT_DIR = "docs/images"

DOMAINS = {
    "conus": (-126, -66, 23, 50),
    "midwest": (-98, -78, 34, 46),
    "ohio": (-88.5, -79.5, 36.5, 42.8),
    "chicago": (-91.5, -84.0, 39.5, 44.5),
    "milwaukee": (-91.5, -85.0, 41.0, 45.5),
    "oklahoma": (-103.5, -93.5, 33.0, 38.0),
    "tennessee": (-91.0, -81.0, 33.8, 37.8),
}

MODELS_CONFIG = {
    "hrrr": {
        "product": "sfc",
        "fxx_main": list(range(0, 19)) + [21, 24, 27, 30, 36, 42, 48],
    },
    "rrfs": {
        "product": "prslev",
        "fxx_main": list(range(0, 19, 2)) + list(range(21, 49, 3)) + list(range(54, 85, 6)),
    },
    "gfs": {
        "product": "pgrb2.0p25",
        "fxx_main": list(range(0, 49, 3)) + list(range(54, 121, 6)) + list(range(132, 241, 12)),
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_latest_cycle_utc(hours_back=5):
    now = datetime.now(timezone.utc) - timedelta(hours=hours_back)
    hour = 12 if now.hour >= 12 else 0
    return datetime(now.year, now.month, now.day, hour, 0)


def find_latest_available_cycle(model, product, probe_fxx=12, max_lookback_cycles=4):
    """Walk back 12h at a time until we find a cycle that actually exists on AWS."""
    base = get_latest_cycle_utc(hours_back=5)
    for i in range(max_lookback_cycles):
        cand = base - timedelta(hours=12 * i)
        try:
            H = Herbie(cand, model=model, product=product, fxx=probe_fxx)
            if H.idx is not None:
                return cand
        except Exception:
            continue
    return base


def to_celsius(arr):
    """Only convert Kelvin -> Celsius when values are realistically in Kelvin."""
    return arr - 273.15 if np.nanmedian(arr) > 100.0 else arr


def safe_herbie_xarray(H, search, **kwargs):
    res = H.xarray(search, remove_grib=False, **kwargs)
    if isinstance(res, list):
        if len(res) == 0:
            raise ValueError(f"Empty dataset list for search={search}")
        return xr.merge(res, compat="override", join="outer")
    return res


def get_lat_lon(ds):
    lat_name = "latitude" if "latitude" in ds.coords else "lat"
    lon_name = "longitude" if "longitude" in ds.coords else "lon"
    lat = np.asarray(ds[lat_name].values, dtype=float)
    lon = np.asarray(ds[lon_name].values, dtype=float)
    if np.nanmax(lon) > 180:
        lon = ((lon + 180) % 360) - 180
    return lon, lat


def normalize_grid(lon, lat, *arrays):
    out = list(arrays)
    if lon.ndim == 1 and np.any(np.diff(lon) < 0):
        idx = np.argsort(lon)
        lon = lon[idx]
        for i, arr in enumerate(out):
            if arr is not None and arr.ndim == 2 and arr.shape[1] == len(idx):
                out[i] = arr[:, idx]
    return (lon, lat, *out)


def get_var(ds, candidates):
    for name in candidates:
        if name in ds.data_vars:
            arr = np.asarray(ds[name].squeeze().values, dtype=float)
            while arr.ndim > 2:
                arr = arr[0]
            return arr
    # Fallback: pick first 2D data var if exact name differs slightly
    if len(ds.data_vars) == 1:
        k = next(iter(ds.data_vars))
        arr = np.asarray(ds[k].squeeze().values, dtype=float)
        while arr.ndim > 2:
            arr = arr[0]
        return arr
    raise KeyError(f"None of {candidates} found in {list(ds.data_vars)}")


def calc_feels_like_f(t_f, rh_pct, wind_mph):
    feels = t_f.copy()
    wc_mask = (t_f <= 50.0) & (wind_mph > 3.0)
    if np.any(wc_mask):
        v_pow = np.power(np.maximum(wind_mph[wc_mask], 3.0), 0.16)
        feels[wc_mask] = (
            35.74
            + 0.6215 * t_f[wc_mask]
            - 35.75 * v_pow
            + 0.4275 * t_f[wc_mask] * v_pow
        )
    hi_mask = t_f >= 80.0
    if np.any(hi_mask) and rh_pct is not None:
        t = t_f[hi_mask]
        r = np.clip(rh_pct[hi_mask], 0, 100)
        feels[hi_mask] = (
            -42.379
            + 2.04901523 * t
            + 10.14333127 * r
            - 0.22475541 * t * r
            - 0.00683783 * t * t
            - 0.05481717 * r * r
            + 0.00122874 * t * t * r
            + 0.00085282 * t * r * r
            - 0.00000199 * t * t * r * r
        )
    return feels


def calc_rh_from_t_td_c(t_c, td_c):
    es = np.exp((17.625 * t_c) / (243.04 + t_c))
    e = np.exp((17.625 * td_c) / (243.04 + td_c))
    return np.clip(100.0 * (e / es), 0.0, 100.0)


def calc_kuchera_ratio(t_sfc_c):
    slr = np.where(t_sfc_c > -2.0, 10.0, 12.0 + 2.0 * (-2.0 - t_sfc_c))
    return np.clip(slr, 5.0, 22.0)


def cleanup_old_runs(model, current_run_str):
    model_dir = os.path.join(BASE_OUT_DIR, model)
    if not os.path.isdir(model_dir):
        return
    runs = sorted(
        d for d in os.listdir(model_dir) if os.path.isdir(os.path.join(model_dir, d))
    )
    if current_run_str in runs:
        for old in runs:
            if old != current_run_str:
                shutil.rmtree(os.path.join(model_dir, old), ignore_errors=True)


def make_base_ax(extent):
    fig = plt.figure(figsize=(10, 6.5), dpi=120)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f4f4f0", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#dce9f5", zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.6, zorder=3)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.7, zorder=3)
    ax.add_feature(
        cfeature.STATES.with_scale("50m"),
        linewidth=0.45,
        edgecolor="#444444",
        zorder=3,
    )
    return fig, ax


def plot_grid_numbers(ax, lon, lat, data, extent, target_cols=12, target_rows=9):
    lon_min, lon_max, lat_min, lat_max = extent
    if lon.ndim == 1:
        lon2d, lat2d = np.meshgrid(lon, lat)
    else:
        lon2d, lat2d = lon, lat

    mask = (
        (lon2d >= lon_min + 0.2)
        & (lon2d <= lon_max - 0.2)
        & (lat2d >= lat_min + 0.2)
        & (lat2d <= lat_max - 0.2)
        & np.isfinite(data)
    )
    if not np.any(mask):
        return

    dlon = (lon_max - lon_min) / target_cols
    dlat = (lat_max - lat_min) / target_rows
    placed = set()

    y_idx, x_idx = np.where(mask)
    stride = max(1, len(y_idx) // 3500)
    for yi, xi in zip(y_idx[::stride], x_idx[::stride]):
        lx = lon2d[yi, xi]
        ly = lat2d[yi, xi]
        bin_key = (int((lx - lon_min) / dlon), int((ly - lat_min) / dlat))
        if bin_key in placed:
            continue
        placed.add(bin_key)
        val = int(round(data[yi, xi]))
        ax.text(
            lx,
            ly,
            f"{val}",
            fontsize=7.2,
            fontweight="bold",
            color="#111111",
            ha="center",
            va="center",
            transform=ccrs.PlateCarree(),
            zorder=5,
        )


def plot_all_domains(
    model,
    run_str,
    fxx,
    param,
    lon,
    lat,
    data,
    title,
    unit,
    cmap,
    levels,
    contour_data=None,
    contour_dashed=None,
    wind_uv=None,
    show_numbers=False,
):
    c_arr = contour_data[0] if contour_data is not None else None
    d_arr = contour_dashed[0] if contour_dashed is not None else None
    u_arr = wind_uv[0] if wind_uv is not None else None
    v_arr = wind_uv[1] if wind_uv is not None else None

    lon, lat, data, c_arr, d_arr, u_arr, v_arr = normalize_grid(
        lon, lat, data, c_arr, d_arr, u_arr, v_arr
    )

    out_dir = os.path.join(BASE_OUT_DIR, model, run_str)
    os.makedirs(out_dir, exist_ok=True)

    for domain_name, extent in DOMAINS.items():
        out_path = os.path.join(out_dir, f"{param}_{domain_name}_f{fxx:03d}.png")
        fig, ax = make_base_ax(extent)
        try:
            cf = ax.contourf(
                lon,
                lat,
                data,
                levels=levels,
                cmap=cmap,
                extend="both",
                transform=ccrs.PlateCarree(),
                zorder=1,
            )
            cbar = fig.colorbar(
                cf, ax=ax, orientation="horizontal", pad=0.03, aspect=40, shrink=0.88
            )
            cbar.set_label(unit, fontsize=9)

            if contour_data is not None and c_arr is not None:
                _, c_levels, c_color = contour_data
                cs = ax.contour(
                    lon,
                    lat,
                    c_arr,
                    levels=c_levels,
                    colors=c_color,
                    linewidths=1.0,
                    transform=ccrs.PlateCarree(),
                    zorder=4,
                )
                ax.clabel(cs, inline=True, fontsize=6.8, fmt="%d")

            if contour_dashed is not None and d_arr is not None:
                _, d_levels, d_colors = contour_dashed
                ds_c = ax.contour(
                    lon,
                    lat,
                    d_arr,
                    levels=d_levels,
                    colors=d_colors,
                    linewidths=0.75,
                    linestyles="dashed",
                    transform=ccrs.PlateCarree(),
                    zorder=2,
                )
                ax.clabel(ds_c, inline=True, fontsize=6.5, fmt="%d")

            if wind_uv is not None and u_arr is not None and v_arr is not None:
                ny, nx = u_arr.shape
                step = max(1, min(ny, nx) // 22)
                if lon.ndim == 1:
                    lon2d, lat2d = np.meshgrid(lon, lat)
                else:
                    lon2d, lat2d = lon, lat
                ax.barbs(
                    lon2d[::step, ::step],
                    lat2d[::step, ::step],
                    u_arr[::step, ::step],
                    v_arr[::step, ::step],
                    length=4.5,
                    linewidth=0.55,
                    color="#1a1a1a",
                    transform=ccrs.PlateCarree(),
                    zorder=4,
                )

            if show_numbers:
                plot_grid_numbers(ax, lon, lat, data, extent)

            ax.set_title(
                f"{model.upper()} | {run_str} | F{fxx:03d} | {title}",
                fontsize=11,
                fontweight="bold",
                pad=8,
            )
            fig.savefig(out_path, bbox_inches="tight", pad_inches=0.1)
        finally:
            plt.close(fig)


# ---------------------------------------------------------------------------
# Categorical Precipitation Type Overlay (Pivotal-Style 4-Strip Legend)
# ---------------------------------------------------------------------------
PTYPE_DBZ_LEVELS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
PTYPE_SPECS = [
    (
        "Rain",
        [
            "#b5e8b5", "#86d686", "#58c458", "#2eb02e", "#199419", "#0f6e0f",
            "#e6e600", "#ffbf00", "#ff8000", "#e62e00", "#a60000",
        ],
    ),
    (
        "Snow",
        [
            "#c2e2ff", "#99ccff", "#6eb4fa", "#469bf5", "#247ce0", "#135ec2",
            "#0b4399", "#3b28a8", "#5c1eb5", "#7a14a6", "#990099",
        ],
    ),
    (
        "Frzr",
        [
            "#fbd0e2", "#f5a6c7", "#ee7aab", "#e54e8f", "#d12a79", "#b31964",
            "#910d4f", "#70063b", "#52002a", "#38001c", "#210010",
        ],
    ),
    (
        "Sleet",
        [
            "#ffe0c2", "#ffc794", "#ffad66", "#ff9138", "#f06d06", "#d95700",
            "#ba4300", "#993200", "#7a2400", "#5c1800", "#3d0e00",
        ],
    ),
]


def _plot_categorical_ptype(ax, lon, lat, field, rain_mask, snow_mask, frzr_mask, sleet_mask, min_val=5.0, levels=None):
    if levels is None:
        levels = PTYPE_DBZ_LEVELS
    masks = [rain_mask, snow_mask, frzr_mask, sleet_mask]
    for mask, (_label, colors) in zip(masks, PTYPE_SPECS):
        if mask is None:
            continue
        vals = np.where(mask & (field >= min_val), field, np.nan)
        if np.any(np.isfinite(vals)):
            cmap = mcolors.ListedColormap(colors)
            norm = mcolors.BoundaryNorm(levels, cmap.N)
            ax.contourf(
                lon, lat, vals, levels=levels, cmap=cmap, norm=norm,
                extend="max", transform=ccrs.PlateCarree(), zorder=1,
            )


def _add_ptype_legend_bar(fig, unit_label="dBZ"):
    strip_w = 0.17
    gap = 0.045
    total_w = 4 * strip_w + 3 * gap
    x0 = (1.0 - total_w) / 2.0
    y0 = 0.035
    h = 0.022
    tick_indices = [0, 2, 4, 6, 8, 10, 11]
    tick_labels = ["5", "15", "25", "35", "45", "55", "60+"]

    for i, (label, colors) in enumerate(PTYPE_SPECS):
        left = x0 + i * (strip_w + gap)
        cax = fig.add_axes([left, y0, strip_w, h])
        cmap = mcolors.ListedColormap(colors)
        norm = mcolors.BoundaryNorm(np.arange(len(colors) + 1), cmap.N)
        cb = plt.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cmap),
            cax=cax, orientation="horizontal",
        )
        cb.set_ticks(tick_indices)
        cb.set_ticklabels(tick_labels)
        cax.tick_params(labelsize=6.0, pad=1, length=2)
        cax.set_title(f"{label} ({unit_label})", fontsize=7.5, fontweight="bold", pad=2)


def plot_ptype_rate_mslp_thickness(model, H, run_str, fxx, mslp_search=":(PRMSL|MSLMA):"):
    try:
        mode_label = "Reflectivity (dBZ)"
        try:
            ds_r = safe_herbie_xarray(H, ":REFC:")
            lon, lat = get_lat_lon(ds_r)
            field = get_var(ds_r, ["refc"])
            min_val = 5.0
        except Exception:
            ds_p = safe_herbie_xarray(H, ":PRATE:")
            lon, lat = get_lat_lon(ds_p)
            prate_inhr = get_var(ds_p, ["prate"]) * 3600.0 / 25.4
            field = np.where(prate_inhr >= 0.005, np.clip(10.0 + 35.0 * np.sqrt(prate_inhr), 5.0, 60.0), 0.0)
            min_val = 5.0
            mode_label = "Precip Rate Proxy"

        rain_m = snow_m = frzr_m = sleet_m = None
        try:
            ds_c = safe_herbie_xarray(H, ":(CRAIN|CSNOW|CFRZR|CICEP):")
            if any(k in ds_c.data_vars for k in ["crain", "csnow", "cfrzr", "cicep"]):
                rain_m = get_var(ds_c, ["crain"]) > 0.5 if "crain" in ds_c.data_vars else None
                snow_m = get_var(ds_c, ["csnow"]) > 0.5 if "csnow" in ds_c.data_vars else None
                frzr_m = get_var(ds_c, ["cfrzr"]) > 0.5 if "cfrzr" in ds_c.data_vars else None
                sleet_m = get_var(ds_c, ["cicep"]) > 0.5 if "cicep" in ds_c.data_vars else None
        except Exception:
            pass

        if rain_m is None and snow_m is None:
            try:
                ds_t = safe_herbie_xarray(H, ":TMP:2 m")
                t2m_f = to_celsius(get_var(ds_t, ["t2m", "t"])) * 9 / 5 + 32
                rain_m = t2m_f > 32.0
                snow_m = t2m_f <= 32.0
            except Exception:
                rain_m = np.ones_like(field, dtype=bool)

        mslp = thick = None
        try:
            ds_m = safe_herbie_xarray(H, mslp_search)
            mslp = get_var(ds_m, ["prmsl", "mslma"]) / 100.0
        except Exception:
            pass
        try:
            ds_z1000 = safe_herbie_xarray(H, ":HGT:1000 mb")
            ds_z500 = safe_herbie_xarray(H, ":HGT:500 mb")
            thick = (get_var(ds_z500, ["gh", "z"]) - get_var(ds_z1000, ["gh", "z"])) / 10.0
        except Exception:
            pass

        lon_orig = lon.copy()
        lon, lat, field, mslp, thick = normalize_grid(lon, lat, field, mslp, thick)
        if lon_orig.ndim == 1 and np.any(np.diff(lon_orig) < 0):
            idx = np.argsort(lon_orig)
            if rain_m is not None and rain_m.shape[1] == len(idx):
                rain_m = rain_m[:, idx]
            if snow_m is not None and snow_m.shape[1] == len(idx):
                snow_m = snow_m[:, idx]
            if frzr_m is not None and frzr_m.shape[1] == len(idx):
                frzr_m = frzr_m[:, idx]
            if sleet_m is not None and sleet_m.shape[1] == len(idx):
                sleet_m = sleet_m[:, idx]

        out_dir = os.path.join(BASE_OUT_DIR, model, run_str)
        os.makedirs(out_dir, exist_ok=True)

        for domain_name, extent in DOMAINS.items():
            out_path = os.path.join(out_dir, f"ptype_rate_{domain_name}_f{fxx:03d}.png")
            fig, ax = make_base_ax(extent)
            fig.subplots_adjust(bottom=0.11, top=0.92, left=0.04, right=0.96)
            try:
                _plot_categorical_ptype(ax, lon, lat, field, rain_m, snow_m, frzr_m, sleet_m, min_val=min_val)

                if mslp is not None:
                    cs = ax.contour(
                        lon, lat, mslp, levels=np.arange(956, 1052, 2),
                        colors="#111111", linewidths=0.75, transform=ccrs.PlateCarree(), zorder=2,
                    )
                    ax.clabel(cs, inline=True, fontsize=6.8, fmt="%d")

                if thick is not None:
                    t_levels = np.arange(492, 588, 6)
                    t_colors = ["#1f4fd8" if lvl <= 540 else "#c82333" for lvl in t_levels]
                    ds_c = ax.contour(
                        lon, lat, thick, levels=t_levels, colors=t_colors,
                        linewidths=0.75, linestyles="dashed", transform=ccrs.PlateCarree(), zorder=2,
                    )
                    ax.clabel(ds_c, inline=True, fontsize=6.5, fmt="%d")

                ax.set_title(
                    f"{model.upper()} | {run_str} | F{fxx:03d} | Precip Type, {mode_label}, MSLP & 1000-500 Thickness",
                    fontsize=10.5, fontweight="bold", pad=8,
                )
                _add_ptype_legend_bar(fig, unit_label="dBZ")
                fig.savefig(out_path, bbox_inches="tight", pad_inches=0.1)
            finally:
                plt.close(fig)
    except Exception as e:
        print(f"Skipped {model} ptype_rate F{fxx:03d}: {e}")


# ---------------------------------------------------------------------------
# Reusable Parameter Blocks (All 11 Requested Parameters)
# ---------------------------------------------------------------------------
def plot_temp_dew_feels(model, H, run_str, fxx):
    try:
        ds_t = safe_herbie_xarray(H, ":TMP:2 m")
        lon, lat = get_lat_lon(ds_t)
        t2m_c = to_celsius(get_var(ds_t, ["t2m", "t"]))
        t2m_f = t2m_c * 9 / 5 + 32

        u_kt = v_kt = wind_mph = None
        try:
            ds_u = safe_herbie_xarray(H, ":UGRD:10 m")
            ds_v = safe_herbie_xarray(H, ":VGRD:10 m")
            u_ms = get_var(ds_u, ["u10", "u"])
            v_ms = get_var(ds_v, ["v10", "v"])
            u_kt = u_ms * 1.94384
            v_kt = v_ms * 1.94384
            wind_mph = np.hypot(u_ms, v_ms) * 2.23694
        except Exception:
            pass

        plot_all_domains(
            model, run_str, fxx, "t2m_wind", lon, lat, t2m_f,
            "2m AGL Temperature (°F) & 10m Wind", "°F", "RdYlBu_r", np.arange(-20, 110, 5),
            wind_uv=(u_kt, v_kt) if u_kt is not None else None,
            show_numbers=True,
        )

        rh = None
        try:
            ds_d = safe_herbie_xarray(H, ":DPT:2 m")
            d2m_c = to_celsius(get_var(ds_d, ["d2m", "dpt"]))
            plot_all_domains(
                model, run_str, fxx, "d2m_wind", lon, lat, d2m_c * 9 / 5 + 32,
                "2m Dew Point (°F) & 10m Wind", "°F", "BrBG", np.arange(0, 82, 4),
                wind_uv=(u_kt, v_kt) if u_kt is not None else None,
            )
            rh = calc_rh_from_t_td_c(t2m_c, d2m_c)
        except Exception:
            pass

        if wind_mph is not None:
            feels_f = calc_feels_like_f(t2m_f, rh, wind_mph)
            plot_all_domains(
                model, run_str, fxx, "feels", lon, lat, feels_f,
                "2m Wind Chill / Heat Index (°F)", "°F", "RdYlBu_r",
                np.arange(-30, 115, 5),
                show_numbers=True,
            )
    except Exception as e:
        print(f"Skipped {model} surface suite F{fxx:03d}: {e}")


def plot_severe_suite(model, H, run_str, fxx):
    # 1. Composite Reflectivity (REFC)
    refc_raw = lon_r = lat_r = None
    try:
        ds_r = safe_herbie_xarray(H, ":REFC:")
        lon_r, lat_r = get_lat_lon(ds_r)
        refc_raw = get_var(ds_r, ["refc"])
        refc = np.where(refc_raw < 5, np.nan, refc_raw)
        plot_all_domains(
            model, run_str, fxx, "refc", lon_r, lat_r, refc,
            "Composite Reflectivity", "dBZ", "turbo", np.arange(5, 75, 5),
        )
    except Exception as e:
        print(f"Skipped {model} refc F{fxx:03d}: {e}")

    # 2. Reflectivity + Updraft Helicity > 75 (HRRR & RRFS)
    if refc_raw is not None:
        try:
            ds_uh = safe_herbie_xarray(H, ":MXUPHL:.*5000")
            uh = get_var(ds_uh, ["mxuphl", "unknown"])
            plot_all_domains(
                model, run_str, fxx, "refc_uh", lon_r, lat_r,
                np.where(refc_raw < 5, np.nan, refc_raw),
                "Composite Reflectivity & UH > 75 m²/s²", "dBZ", "turbo",
                np.arange(5, 75, 5),
                contour_data=(uh, [75, 125, 200], ["#000000"]),
            )
        except Exception as e:
            print(f"Skipped {model} refc_uh F{fxx:03d}: {e}")

    # 3. 1 km AGL Reflectivity (REFD:1000 m)
    try:
        ds_d1 = safe_herbie_xarray(H, ":REFD:1000 m")
        lon_d1, lat_d1 = get_lat_lon(ds_d1)
        refd = get_var(ds_d1, ["refd"])
        plot_all_domains(
            model, run_str, fxx, "refd1km", lon_d1, lat_d1,
            np.where(refd < 5, np.nan, refd),
            "1 km AGL Reflectivity", "dBZ", "turbo", np.arange(5, 75, 5),
        )
    except Exception as e:
        print(f"Skipped {model} refd1km F{fxx:03d}: {e}")

    # 4. SBCAPE
    sbcape = lon_s = lat_s = None
    try:
        ds_c = safe_herbie_xarray(H, ":CAPE:surface")
        lon_s, lat_s = get_lat_lon(ds_c)
        sbcape = get_var(ds_c, ["cape"])
        plot_all_domains(
            model, run_str, fxx, "cape", lon_s, lat_s, np.where(sbcape < 50, np.nan, sbcape),
            "Surface-Based CAPE (J/kg)", "J/kg", "YlOrRd",
            [100, 250, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000],
        )
    except Exception as e:
        print(f"Skipped {model} cape F{fxx:03d}: {e}")

    # 5. MUCAPE
    try:
        ds_mc = safe_herbie_xarray(H, ":CAPE:180-0 mb")
        lon_m, lat_m = get_lat_lon(ds_mc)
        mucape = get_var(ds_mc, ["cape"])
        plot_all_domains(
            model, run_str, fxx, "mucape", lon_m, lat_m, np.where(mucape < 50, np.nan, mucape),
            "Most Unstable CAPE (J/kg)", "J/kg", "YlOrRd",
            [100, 250, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000],
        )
    except Exception as e:
        print(f"Skipped {model} mucape F{fxx:03d}: {e}")

    # 6. Bulk Shear: Surface-500 mb (0-6 km proxy, with wind barbs)
    shear_ms = None
    try:
        ds_u10 = safe_herbie_xarray(H, ":UGRD:10 m")
        ds_v10 = safe_herbie_xarray(H, ":VGRD:10 m")
        ds_u500 = safe_herbie_xarray(H, ":UGRD:500 mb")
        ds_v500 = safe_herbie_xarray(H, ":VGRD:500 mb")
        lon_sh, lat_sh = get_lat_lon(ds_u500)
        du_ms = get_var(ds_u500, ["u"]) - get_var(ds_u10, ["u10", "u"])
        dv_ms = get_var(ds_v500, ["v"]) - get_var(ds_v10, ["v10", "v"])
        shear_ms = np.hypot(du_ms, dv_ms)
        du_kt, dv_kt = du_ms * 1.94384, dv_ms * 1.94384
        shear_kt = shear_ms * 1.94384
        plot_all_domains(
            model, run_str, fxx, "shear06", lon_sh, lat_sh, shear_kt,
            "Bulk Shear: 0-6 km / Sfc-500 mb (kt)", "kt", "PuRd", np.arange(10, 95, 5),
            wind_uv=(du_kt, dv_kt),
        )
    except Exception as e:
        print(f"Skipped {model} shear06 F{fxx:03d}: {e}")

    # 7. SRH 0-3 km AGL
    srh = None
    try:
        ds_sr = safe_herbie_xarray(H, ":HLCY:3000-0 m")
        lon_sr, lat_sr = get_lat_lon(ds_sr)
        srh = get_var(ds_sr, ["hlcy"])
        plot_all_domains(
            model, run_str, fxx, "srh3", lon_sr, lat_sr, srh,
            "0-3 km SRH (m²/s²)", "m²/s²", "PuRd", np.arange(0, 550, 50),
        )
    except Exception as e:
        print(f"Skipped {model} srh3 F{fxx:03d}: {e}")

    # 8. Significant Tornado Parameter (SigTor / STP — simplified classic formula)
    if sbcape is not None and srh is not None and shear_ms is not None:
        try:
            lcl_term = np.ones_like(sbcape)
            try:
                ds_t2 = safe_herbie_xarray(H, ":TMP:2 m")
                ds_d2 = safe_herbie_xarray(H, ":DPT:2 m")
                lcl_m = 125.0 * np.maximum(get_var(ds_t2, ["t2m", "t"]) - get_var(ds_d2, ["d2m", "dpt"]), 0.0)
                lcl_term = np.clip((2000.0 - lcl_m) / 1000.0, 0.0, 1.0)
            except Exception:
                pass
            shear_term = np.clip(shear_ms / 20.0, 0.0, 1.5)
            stp = (sbcape / 1500.0) * (np.maximum(srh, 0.0) / 150.0) * shear_term * lcl_term
            plot_all_domains(
                model, run_str, fxx, "stp", lon_s, lat_s, np.where(stp < 0.25, np.nan, stp),
                "Significant Tornado Parameter (SigTor)", "STP", "magma_r",
                [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0],
            )
        except Exception as e:
            print(f"Skipped {model} stp F{fxx:03d}: {e}")

    # 9. 850 mb Temp (°C)
    try:
        ds_t850 = safe_herbie_xarray(H, ":TMP:850 mb")
        lon8, lat8 = get_lat_lon(ds_t850)
        t850_c = to_celsius(get_var(ds_t850, ["t"]))
        plot_all_domains(
            model, run_str, fxx, "t850", lon8, lat8, t850_c,
            "850 mb Temperature (°C)", "°C", "RdYlBu_r", np.arange(-24, 28, 2),
            contour_dashed=(t850_c, [0], ["#000000"]),
        )
    except Exception as e:
        print(f"Skipped {model} t850 F{fxx:03d}: {e}")


def plot_snow_suite(model, H, run_str, fxx):
    if fxx == 0:
        return
    try:
        ds_st = safe_herbie_xarray(H, ":WEASD:")
        lon, lat = get_lat_lon(ds_st)
        weasd_in = get_var(ds_st, ["sdwe", "weasd"]) / 25.4
        snow_10 = np.where(weasd_in * 10.0 < 0.25, np.nan, weasd_in * 10.0)
        plot_all_domains(
            model, run_str, fxx, "snow_tot", lon, lat, snow_10,
            "Total Snowfall 10:1 (in)", "in", "PuBu",
            [0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 18, 24],
        )

        try:
            ds_t = safe_herbie_xarray(H, ":TMP:2 m")
            t_c = to_celsius(get_var(ds_t, ["t2m", "t"]))
            kuch_in = weasd_in * calc_kuchera_ratio(t_c)
            kuch_in = np.where(kuch_in < 0.25, np.nan, kuch_in)
            plot_all_domains(
                model, run_str, fxx, "snow_kuchera", lon, lat, kuch_in,
                "Total Snowfall Kuchera Est. (in)", "in", "PuBu",
                [0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 18, 24],
            )
        except Exception as e:
            print(f"Skipped {model} snow_kuchera F{fxx:03d}: {e}")
    except Exception as e:
        print(f"Skipped {model} snow_tot F{fxx:03d}: {e}")


# ---------------------------------------------------------------------------
# Model Runners
# ---------------------------------------------------------------------------
def run_hrrr(run_dt, run_str):
    for fxx in MODELS_CONFIG["hrrr"]["fxx_main"]:
        try:
            H = Herbie(run_dt, model="hrrr", product="sfc", fxx=fxx)
            if H.idx is None:
                continue
        except Exception:
            continue
        plot_temp_dew_feels("hrrr", H, run_str, fxx)
        plot_ptype_rate_mslp_thickness("hrrr", H, run_str, fxx, mslp_search=":MSLMA:")
        plot_severe_suite("hrrr", H, run_str, fxx)
        plot_snow_suite("hrrr", H, run_str, fxx)


def run_rrfs(run_dt, run_str):
    actual_dt = find_latest_available_cycle("rrfs", "prslev", probe_fxx=12)
    actual_str = actual_dt.strftime("%Y-%m-%d_%Hz")
    if actual_dt != run_dt:
        print(f"RRFS: using completed cycle {actual_str} (instead of {run_str})")

    logged_inv = False
    for fxx in MODELS_CONFIG["rrfs"]["fxx_main"]:
        H = None
        for prod in ("prslev", "natlev"):
            try:
                cand = Herbie(actual_dt, model="rrfs", product=prod, fxx=fxx)
                if cand.idx is not None:
                    H = cand
                    break
            except Exception:
                continue
        if H is None:
            print(f"Skipping rrfs F{fxx:03d}: unavailable")
            continue

        # One-time inventory printout so we can fix every remaining RRFS Errno 2
        if not logged_inv and fxx >= 6:
            logged_inv = True
            try:
                inv = H.inventory()
                print("=== RRFS INVENTORY SAMPLE (F{:03d}) ===".format(fxx))
                cols = [c for c in ["variable", "level", "search_this"] if c in inv.columns]
                print(inv[cols].head(80).to_string())
            except Exception as e:
                print(f"Could not print RRFS inventory: {e}")

        plot_temp_dew_feels("rrfs", H, actual_str, fxx)
        plot_ptype_rate_mslp_thickness("rrfs", H, actual_str, fxx)
        plot_severe_suite("rrfs", H, actual_str, fxx)
        plot_snow_suite("rrfs", H, actual_str, fxx)


def run_gfs(run_dt, run_str):
    actual_dt = find_latest_available_cycle("gfs", "pgrb2.0p25", probe_fxx=12)
    actual_str = actual_dt.strftime("%Y-%m-%d_%Hz")
    if actual_dt != run_dt:
        print(f"GFS: using completed cycle {actual_str} (instead of {run_str})")

    for fxx in MODELS_CONFIG["gfs"]["fxx_main"]:
        try:
            H = Herbie(actual_dt, model="gfs", product="pgrb2.0p25", fxx=fxx)
            if H.idx is None:
                continue
        except Exception:
            continue
        plot_temp_dew_feels("gfs", H, actual_str, fxx)
        plot_ptype_rate_mslp_thickness("gfs", H, actual_str, fxx, mslp_search=":PRMSL:")
        plot_severe_suite("gfs", H, actual_str, fxx)
        plot_snow_suite("gfs", H, actual_str, fxx)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
GROUPS = {
    "hrrr": [("hrrr", run_hrrr)],
    "rrfs": [("rrfs", run_rrfs)],
    "gfs": [("gfs", run_gfs)],
    "all": [
        ("hrrr", run_hrrr),
        ("rrfs", run_rrfs),
        ("gfs", run_gfs),
    ],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default="all", choices=list(GROUPS.keys()))
    args = parser.parse_args()

    run_dt = get_latest_cycle_utc(hours_back=5)
    run_str = run_dt.strftime("%Y-%m-%d_%Hz")
    print(f"Building severe weather model maps for cycle: {run_str} (group={args.group})")

    for model_name, fn in GROUPS[args.group]:
        print(f"--- Running {model_name.upper()} ---")
        fn(run_dt, run_str)
        cleanup_old_runs(model_name, run_str)


if __name__ == "__main__":
    main()