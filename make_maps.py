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


def find_rrfs_herbie(cycle_dt, fxx):
    """Prefer prslev; fall back to natlev if prslev index is missing."""
    for prod in ("prslev", "natlev"):
        try:
            H = Herbie(cycle_dt, model="rrfs", product=prod, fxx=fxx)
            if H.idx is not None:
                return H, prod
        except Exception:
            continue
    return None, None


def verify_rrfs_inventory(H, pattern="REFC|REFD|CAPE|HLCY|WEASD|PRATE|UPHL|CRAIN|CSNOW|CFRZR|CICEP"):
    """Log matching GRIB2 inventory lines for RRFS subset verification."""
    try:
        inv = H.inventory(search=pattern)
        if inv is not None and len(inv) > 0:
            print(f"[RRFS] F{H.fxx:03d} verified {len(inv)} fields in {H.product}")
            return inv
    except Exception as e:
        print(f"[RRFS] F{H.fxx:03d} inventory check warning: {e}")
    return None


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
        ds_ref = safe_herbie_xarray(H, ":REFC:")
        lon, lat = get_lat_lon(ds_ref)
        refc = get_var(ds_ref, ["refc", "unknown"])

        # Precipitation type masks
        rain_m = np.ones_like(refc, dtype=bool)
        snow_m = np.zeros_like(refc, dtype=bool)
        frzr_m = np.zeros_like(refc, dtype=bool)
        sleet_m = np.zeros_like(refc, dtype=bool)
        try:
            ds_pt = safe_herbie_xarray(H, ":(CRAIN|CSNOW|CFRZR|CICEP):surface")
            rain_m = get_var(ds_pt, ["crain"]) > 0.5 if "crain" in ds_pt.data_vars else rain_m
            snow_m = get_var(ds_pt, ["csnow"]) > 0.5 if "csnow" in ds_pt.data_vars else snow_m
            frzr_m = get_var(ds_pt, ["cfrzr"]) > 0.5 if "cfrzr" in ds_pt.data_vars else frzr_m
            sleet_m = get_var(ds_pt, ["cicep"]) > 0.5 if "cicep" in ds_pt.data_vars else sleet_m
        except Exception:
            try:
                ds_t = safe_herbie_xarray(H, ":TMP:2 m above ground")
                t2c = to_celsius(get_var(ds_t, ["t2m", "t"]))
                snow_m = t2c <= 0.0
                rain_m = ~snow_m
            except Exception:
                pass

        # MSLP
        mslp = None
        try:
            ds_p = safe_herbie_xarray(H, mslp_search)
            mslp = get_var(ds_p, ["prmsl", "mslma", "msl"]) / 100.0
        except Exception:
            pass

        # 1000-500 mb thickness (dm)
        thick = None
        try:
            ds_500 = safe_herbie_xarray(H, ":HGT:500 mb")
            ds_1000 = safe_herbie_xarray(H, ":HGT:1000 mb")
            thick = (get_var(ds_500, ["gh", "hgt"]) - get_var(ds_1000, ["gh", "hgt"])) / 10.0
        except Exception:
            pass

        lon, lat, refc, mslp, thick = normalize_grid(lon, lat, refc, mslp, thick)
        out_dir = os.path.join(BASE_OUT_DIR, model, run_str)
        os.makedirs(out_dir, exist_ok=True)

        for domain_name, extent in DOMAINS.items():
            out_path = os.path.join(out_dir, f"ptype_rate_{domain_name}_f{fxx:03d}.png")
            fig, ax = make_base_ax(extent)
            try:
                _plot_categorical_ptype(ax, lon, lat, refc, rain_m, snow_m, frzr_m, sleet_m)
                if mslp is not None:
                    cs = ax.contour(
                        lon, lat, mslp, levels=np.arange(940, 1056, 4),
                        colors="#111111", linewidths=1.0, transform=ccrs.PlateCarree(), zorder=4,
                    )
                    ax.clabel(cs, inline=True, fontsize=6.8, fmt="%d")
                if thick is not None:
                    cs_b = ax.contour(
                        lon, lat, thick, levels=[510, 516, 522, 528, 534, 540],
                        colors="#1d4ed8", linewidths=0.75, linestyles="dashed",
                        transform=ccrs.PlateCarree(), zorder=2,
                    )
                    ax.clabel(cs_b, inline=True, fontsize=6.3, fmt="%d")
                    cs_r = ax.contour(
                        lon, lat, thick, levels=[546, 552, 558, 564, 570, 576, 582],
                        colors="#dc2626", linewidths=0.75, linestyles="dashed",
                        transform=ccrs.PlateCarree(), zorder=2,
                    )
                    ax.clabel(cs_r, inline=True, fontsize=6.3, fmt="%d")

                _add_ptype_legend_bar(fig, "dBZ")
                ax.set_title(
                    f"{model.upper()} | {run_str} | F{fxx:03d} | Precip Type, MSLP (mb) & 1000-500mb Thickness",
                    fontsize=10.5, fontweight="bold", pad=8,
                )
                fig.savefig(out_path, bbox_inches="tight", pad_inches=0.1)
            finally:
                plt.close(fig)
    except Exception as e:
        print(f"[{model.upper()}] F{fxx:03d} ptype_rate skipped: {e}")


# ---------------------------------------------------------------------------
# Standard Parameter Suite Plotters
# ---------------------------------------------------------------------------
DBZ_LEVELS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70]
CAPE_LEVELS = [100, 250, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 5000]
SHEAR_LEVELS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
SRH_LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 800]
STP_LEVELS = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]


def process_fxx(model, H, run_str, fxx, include_meso=True):
    # 1. ptype_rate
    plot_ptype_rate_mslp_thickness(model, H, run_str, fxx)

    # 2. refc & 4. refc_uh
    try:
        ds_ref = safe_herbie_xarray(H, ":REFC:")
        lon, lat = get_lat_lon(ds_ref)
        refc = get_var(ds_ref, ["refc", "unknown"])
        plot_all_domains(
            model, run_str, fxx, "refc", lon, lat, refc,
            "Composite Reflectivity", "dBZ", "turbo", DBZ_LEVELS,
        )
        if include_meso:
            try:
                ds_uh = safe_herbie_xarray(H, ":MXUPHL:5000-2000 m above ground")
                uh = get_var(ds_uh, ["mxuphl", "unknown"])
                plot_all_domains(
                    model, run_str, fxx, "refc_uh", lon, lat, refc,
                    "Composite Reflectivity & UH > 75 m²/s²", "dBZ", "turbo", DBZ_LEVELS,
                    contour_data=(uh, [75, 150, 250], "#111111"),
                )
            except Exception as e:
                print(f"[{model.upper()}] F{fxx:03d} refc_uh skipped: {e}")
    except Exception as e:
        print(f"[{model.upper()}] F{fxx:03d} refc skipped: {e}")

    # 3. refd1km (HRRR & RRFS)
    if include_meso:
        try:
            ds_r1 = safe_herbie_xarray(H, ":REFD:1000 m above ground")
            lon, lat = get_lat_lon(ds_r1)
            r1 = get_var(ds_r1, ["refd", "unknown"])
            plot_all_domains(
                model, run_str, fxx, "refd1km", lon, lat, r1,
                "1 km AGL Reflectivity", "dBZ", "turbo", DBZ_LEVELS,
            )
        except Exception as e:
            print(f"[{model.upper()}] F{fxx:03d} refd1km skipped: {e}")

    # 5. cape, 6. mucape, 8. srh3, 9. shear06, 7. stp
    cape_arr = None
    srh_arr = None
    try:
        ds_cape = safe_herbie_xarray(H, ":CAPE:surface")
        lon, lat = get_lat_lon(ds_cape)
        cape_arr = get_var(ds_cape, ["cape"])
        plot_all_domains(
            model, run_str, fxx, "cape", lon, lat, cape_arr,
            "Surface-Based CAPE", "J/kg", "YlOrRd", CAPE_LEVELS,
        )
    except Exception as e:
        print(f"[{model.upper()}] F{fxx:03d} cape skipped: {e}")

    try:
        ds_mu = safe_herbie_xarray(H, ":CAPE:180-0 mb above ground|:CAPE:255-0 mb above ground")
        lon, lat = get_lat_lon(ds_mu)
        mu = get_var(ds_mu, ["cape"])
        plot_all_domains(
            model, run_str, fxx, "mucape", lon, lat, mu,
            "Most Unstable CAPE", "J/kg", "YlOrRd", CAPE_LEVELS,
        )
    except Exception as e:
        print(f"[{model.upper()}] F{fxx:03d} mucape skipped: {e}")

    try:
        ds_srh = safe_herbie_xarray(H, ":HLCY:3000-0 m above ground")
        lon, lat = get_lat_lon(ds_srh)
        srh_arr = get_var(ds_srh, ["hlcy"])
        plot_all_domains(
            model, run_str, fxx, "srh3", lon, lat, srh_arr,
            "0-3 km Storm Relative Helicity", "m²/s²", "PuRd", SRH_LEVELS,
        )
    except Exception as e:
        print(f"[{model.upper()}] F{fxx:03d} srh3 skipped: {e}")

    u_sfc = v_sfc = None
    t2c = td2c = None
    try:
        ds_w = safe_herbie_xarray(H, ":(UGRD|VGRD):10 m above ground")
        lon_w, lat_w = get_lat_lon(ds_w)
        u_sfc = get_var(ds_w, ["u10", "u"])
        v_sfc = get_var(ds_w, ["v10", "v"])
    except Exception:
        lon_w = lat_w = None

    shear_kt = None
    try:
        ds_500w = safe_herbie_xarray(H, ":(UGRD|VGRD):500 mb")
        u500 = get_var(ds_500w, ["u", "u500"])
        v500 = get_var(ds_500w, ["v", "v500"])
        if u_sfc is not None and v_sfc is not None:
            du = u500 - u_sfc
            dv = v500 - v_sfc
            shear_kt = np.hypot(du, dv) * 1.94384
            plot_all_domains(
                model, run_str, fxx, "shear06", lon_w, lat_w, shear_kt,
                "Bulk Shear (Sfc–500 mb)", "kt", "cool", SHEAR_LEVELS,
                wind_uv=(du * 1.94384, dv * 1.94384),
            )
    except Exception as e:
        print(f"[{model.upper()}] F{fxx:03d} shear06 skipped: {e}")

    if cape_arr is not None and srh_arr is not None and shear_kt is not None:
        try:
            shear_ms = shear_kt / 1.94384
            stp = (cape_arr / 1500.0) * (np.maximum(srh_arr, 0.0) / 150.0) * np.clip(shear_ms / 20.0, 0.0, 1.5)
            plot_all_domains(
                model, run_str, fxx, "stp", lon_w, lat_w, stp,
                "Significant Tornado Parameter (Proxy)", "STP", "magma_r", STP_LEVELS,
            )
        except Exception as e:
            print(f"[{model.upper()}] F{fxx:03d} stp skipped: {e}")

    # 10. t2m_wind, 11. d2m_wind & feels
    try:
        ds_t = safe_herbie_xarray(H, ":TMP:2 m above ground")
        lon_t, lat_t = get_lat_lon(ds_t)
        t2c = to_celsius(get_var(ds_t, ["t2m", "t"]))
        t2f = t2c * 9.0 / 5.0 + 32.0
        wind_arg = (u_sfc * 1.94384, v_sfc * 1.94384) if (u_sfc is not None and v_sfc is not None) else None
        plot_all_domains(
            model, run_str, fxx, "t2m_wind", lon_t, lat_t, t2f,
            "2m Temperature & 10m Wind", "°F", "coolwarm", np.arange(-20, 112, 4),
            wind_uv=wind_arg, show_numbers=True,
        )
    except Exception as e:
        print(f"[{model.upper()}] F{fxx:03d} t2m_wind skipped: {e}")

    try:
        ds_d = safe_herbie_xarray(H, ":DPT:2 m above ground")
        lon_d, lat_d = get_lat_lon(ds_d)
        td2c = to_celsius(get_var(ds_d, ["d2m", "dpt"]))
        td2f = td2c * 9.0 / 5.0 + 32.0
        wind_arg = (u_sfc * 1.94384, v_sfc * 1.94384) if (u_sfc is not None and v_sfc is not None) else None
        plot_all_domains(
            model, run_str, fxx, "d2m_wind", lon_d, lat_d, td2f,
            "2m Dew Point & 10m Wind", "°F", "BrBG", np.arange(-10, 82, 4),
            wind_uv=wind_arg, show_numbers=True,
        )
    except Exception as e:
        print(f"[{model.upper()}] F{fxx:03d} d2m_wind skipped: {e}")

    if t2c is not None and u_sfc is not None and v_sfc is not None:
        try:
            wind_mph = np.hypot(u_sfc, v_sfc) * 2.23694
            rh = calc_rh_from_t_td_c(t2c, td2c) if td2c is not None else None
            feels = calc_feels_like_f(t2c * 9.0 / 5.0 + 32.0, rh, wind_mph)
            plot_all_domains(
                model, run_str, fxx, "feels", lon_w, lat_w, feels,
                "2m Wind Chill / Heat Index", "°F", "coolwarm", np.arange(-30, 116, 4),
                show_numbers=True,
            )
        except Exception as e:
            print(f"[{model.upper()}] F{fxx:03d} feels skipped: {e}")

    # Extras: snow_tot, snow_kuchera, t850
    try:
        ds_sn = safe_herbie_xarray(H, ":WEASD:surface")
        lon_s, lat_s = get_lat_lon(ds_sn)
        weasd_in = get_var(ds_sn, ["sd", "weasd"]) / 25.4
        snow_10 = np.maximum(weasd_in * 10.0, 0.0)
        plot_all_domains(
            model, run_str, fxx, "snow_tot", lon_s, lat_s, snow_10,
            "Total Snowfall (10:1 Ratio)", "in", "Blues", [0.1, 1, 2, 4, 6, 8, 12, 18, 24, 30],
        )
        if t2c is not None:
            slr = calc_kuchera_ratio(t2c)
            snow_k = np.maximum(weasd_in * slr, 0.0)
            plot_all_domains(
                model, run_str, fxx, "snow_kuchera", lon_s, lat_s, snow_k,
                "Total Snowfall (Kuchera Ratio)", "in", "Blues", [0.1, 1, 2, 4, 6, 8, 12, 18, 24, 30],
            )
    except Exception:
        pass

    try:
        ds_850 = safe_herbie_xarray(H, ":TMP:850 mb")
        lon_8, lat_8 = get_lat_lon(ds_850)
        t850 = to_celsius(get_var(ds_850, ["t", "t850"]))
        plot_all_domains(
            model, run_str, fxx, "t850", lon_8, lat_8, t850,
            "850 mb Temperature", "°C", "RdYlBu_r", np.arange(-24, 28, 2),
        )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def run_model(model):
    cfg = MODELS_CONFIG[model]
    cycle_dt = find_latest_available_cycle(model, cfg["product"])
    run_str = cycle_dt.strftime("%Y-%m-%d_%Hz")
    print(f"=== Running {model.upper()} for cycle {run_str} ===")

    cleanup_old_runs(model, run_str)
    include_meso = model in ("hrrr", "rrfs")

    for fxx in cfg["fxx_main"]:
        try:
            if model == "rrfs":
                H, prod = find_rrfs_herbie(cycle_dt, fxx)
                if H is None:
                    print(f"[RRFS] F{fxx:03d} unavailable in prslev or natlev, skipping.")
                    continue
                if fxx == cfg["fxx_main"][0]:
                    verify_rrfs_inventory(H)
            else:
                H = Herbie(cycle_dt, model=model, product=cfg["product"], fxx=fxx)
                if H.idx is None:
                    print(f"[{model.upper()}] F{fxx:03d} index missing, skipping.")
                    continue

            print(f"[{model.upper()}] Processing F{fxx:03d} ({H.product})...")
            process_fxx(model, H, run_str, fxx, include_meso=include_meso)
        except Exception as e:
            print(f"[{model.upper()}] F{fxx:03d} error: {e}")


def main():
    parser = argparse.ArgumentParser(description="StormDeck Weather Model Map Generator")
    parser.add_argument(
        "--group",
        choices=["hrrr", "rrfs", "gfs", "all"],
        default="all",
        help="Which model group to generate",
    )
    args = parser.parse_args()

    targets = ["hrrr", "rrfs", "gfs"] if args.group == "all" else [args.group]
    for m in targets:
        run_model(m)


if __name__ == "__main__":
    main()