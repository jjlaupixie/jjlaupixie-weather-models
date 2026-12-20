import os
import shutil
import warnings
from datetime import datetime, timedelta, timezone

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from herbie import Herbie

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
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
        "fxx_main": [0, 3, 6, 9, 12, 15, 18],
        "fxx_extra": [0, 6, 12, 18],
    },
    "rrfs": {
        "product": "prslev",
        "fxx_main": [6, 12, 24, 36, 48],
    },
    "refs": {
        "product": "mean",
        "fxx_main": [6, 12, 24, 36, 48],
    },
    "gfs": {
        "product": "pgrb2.0p25",
        "fxx_main": [6, 12, 24, 48, 72, 120],
        "fxx_extra": [12, 24, 48, 72, 120],
    },
    "gefs": {
        "product": "atmos.5",
        "fxx_main": [12, 24, 48, 72, 120],
    },
    "ifs": {
        "product": "oper",
        "fxx_main": [12, 24, 48, 72, 120],
    },
    "nbm": {
        "product": "co",
        "fxx_main": [6, 12, 24, 48, 72],
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_latest_cycle_utc(hours_back=2):
    """Return the most recent 00z or 12z UTC cycle."""
    now = datetime.now(timezone.utc) - timedelta(hours=hours_back)
    hour = 12 if now.hour >= 12 else 0
    return datetime(now.year, now.month, now.day, hour, 0)


def safe_herbie_xarray(H, search, **kwargs):
    """
    Call H.xarray() and always return a single xarray.Dataset.
    Handles cfgrib returning a list of hypercubes.
    """
    res = H.xarray(search, remove_grib=False, **kwargs)
    if isinstance(res, list):
        if len(res) == 0:
            raise ValueError(f"Empty dataset list for search={search}")
        return xr.merge(res, compat="override", join="outer")
    return res


def get_lat_lon(ds):
    """Extract lat/lon arrays and convert 0..360 longitudes to -180..180."""
    lat_name = "latitude" if "latitude" in ds.coords else "lat"
    lon_name = "longitude" if "longitude" in ds.coords else "lon"
    lat = np.asarray(ds[lat_name].values, dtype=float)
    lon = np.asarray(ds[lon_name].values, dtype=float)
    if np.nanmax(lon) > 180:
        lon = ((lon + 180) % 360) - 180
    return lon, lat


def normalize_grid(lon, lat, *arrays):
    """
    Ensure 1D longitudes (GFS, GEFS, IFS) are strictly ascending after
    wrapping from 0..360 to -180..180 so contourf() never draws streaks.
    """
    out = list(arrays)
    if lon.ndim == 1 and np.any(np.diff(lon) < 0):
        idx = np.argsort(lon)
        lon = lon[idx]
        for i, arr in enumerate(out):
            if arr is not None and arr.ndim == 2 and arr.shape[1] == len(idx):
                out[i] = arr[:, idx]
    return (lon, lat, *out)


def get_var(ds, candidates):
    """Return the first matching variable as a squeezed 2D numpy array."""
    for name in candidates:
        if name in ds.data_vars:
            arr = np.asarray(ds[name].squeeze().values, dtype=float)
            while arr.ndim > 2:
                arr = arr[0]
            return arr
    raise KeyError(f"None of {candidates} found in {list(ds.data_vars)}")


def calc_feels_like_f(t_f, rh_pct, wind_mph):
    """Compute NWS Wind Chill / Heat Index (°F) vectorized."""
    feels = t_f.copy()
    # Wind chill (T <= 50°F and V > 3 mph)
    wc_mask = (t_f <= 50.0) & (wind_mph > 3.0)
    if np.any(wc_mask):
        v_pow = np.power(np.maximum(wind_mph[wc_mask], 3.0), 0.16)
        feels[wc_mask] = (
            35.74
            + 0.6215 * t_f[wc_mask]
            - 35.75 * v_pow
            + 0.4275 * t_f[wc_mask] * v_pow
        )
    # Heat index (T >= 80°F)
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
    """Estimate relative humidity (%) from T and Td in Celsius."""
    es = np.exp((17.625 * t_c) / (243.04 + t_c))
    e = np.exp((17.625 * td_c) / (243.04 + td_c))
    return np.clip(100.0 * (e / es), 0.0, 100.0)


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
    ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.45, edgecolor="#555555", zorder=3)
    return fig, ax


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
    wind_uv=None,
):
    c_arr = contour_data[0] if contour_data is not None else None
    u_arr = wind_uv[0] if wind_uv is not None else None
    v_arr = wind_uv[1] if wind_uv is not None else None

    lon, lat, data, c_arr, u_arr, v_arr = normalize_grid(
        lon, lat, data, c_arr, u_arr, v_arr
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
                    linewidths=0.7,
                    transform=ccrs.PlateCarree(),
                    zorder=2,
                )
                ax.clabel(cs, inline=True, fontsize=7, fmt="%d")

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
                    linewidth=0.5,
                    color="#222222",
                    transform=ccrs.PlateCarree(),
                    zorder=4,
                )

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
# Model Runners
# ---------------------------------------------------------------------------
def run_hrrr(run_dt, run_str):
    cfg = MODELS_CONFIG["hrrr"]
    for fxx in cfg["fxx_main"]:
        H = Herbie(run_dt, model="hrrr", product="sfc", fxx=fxx)

        # 1. REFC
        try:
            ds = safe_herbie_xarray(H, ":REFC:entire atmosphere")
            lon, lat = get_lat_lon(ds)
            refc = get_var(ds, ["refc"])
            refc = np.where(refc < 5, np.nan, refc)
            plot_all_domains(
                "hrrr", run_str, fxx, "refc", lon, lat, refc,
                "Composite Reflectivity", "dBZ", "turbo", np.arange(5, 75, 5),
            )
        except Exception as e:
            print(f"Skipped hrrr refc F{fxx:03d}: {e}")

        # 2. T2M & Wind + Feels Like
        try:
            ds_t = safe_herbie_xarray(H, ":TMP:2 m above ground")
            ds_u = safe_herbie_xarray(H, ":UGRD:10 m above ground")
            ds_v = safe_herbie_xarray(H, ":VGRD:10 m above ground")
            lon, lat = get_lat_lon(ds_t)
            t2m_c = get_var(ds_t, ["t2m", "t"]) - 273.15
            t2m_f = t2m_c * 9 / 5 + 32
            u_ms = get_var(ds_u, ["u10", "u"])
            v_ms = get_var(ds_v, ["v10", "v"])
            u_kt = u_ms * 1.94384
            v_kt = v_ms * 1.94384
            plot_all_domains(
                "hrrr", run_str, fxx, "t2m_wind", lon, lat, t2m_f,
                "2m Temp (°F) & 10m Wind (kt)", "°F", "coolwarm", np.arange(-10, 105, 5),
                wind_uv=(u_kt, v_kt),
            )

            # D2M & Feels Like
            ds_d = safe_herbie_xarray(H, ":DPT:2 m above ground")
            d2m_c = get_var(ds_d, ["d2m", "dpt"]) - 273.15
            d2m_f = d2m_c * 9 / 5 + 32
            plot_all_domains(
                "hrrr", run_str, fxx, "d2m", lon, lat, d2m_f,
                "2m Dew Point (°F)", "°F", "BrBG", np.arange(0, 82, 4),
            )
            wind_mph = np.hypot(u_ms, v_ms) * 2.23694
            rh = calc_rh_from_t_td_c(t2m_c, d2m_c)
            feels_f = calc_feels_like_f(t2m_f, rh, wind_mph)
            plot_all_domains(
                "hrrr", run_str, fxx, "feels", lon, lat, feels_f,
                "Wind Chill / Heat Index (°F)", "°F", "coolwarm", np.arange(-25, 115, 5),
            )
        except Exception as e:
            print(f"Skipped hrrr t2m_wind/d2m/feels F{fxx:03d}: {e}")

        # 3. PRATE & MSLP
        try:
            ds_p = safe_herbie_xarray(H, ":(PRATE|MSLMA):")
            lon, lat = get_lat_lon(ds_p)
            prate = get_var(ds_p, ["prate"]) * 3600 / 25.4
            mslp = get_var(ds_p, ["mslma", "prmsl"]) / 100.0
            prate = np.where(prate < 0.01, np.nan, prate)
            plot_all_domains(
                "hrrr", run_str, fxx, "prate_mslp", lon, lat, prate,
                "Precip Rate (in/hr) & MSLP (hPa)", "in/hr", "YlGnBu",
                [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
                contour_data=(mslp, np.arange(960, 1048, 4), "#222222"),
            )
        except Exception as e:
            print(f"Skipped hrrr prate_mslp F{fxx:03d}: {e}")

        # 4. CAPE
        try:
            ds_c = safe_herbie_xarray(H, ":CAPE:surface")
            lon, lat = get_lat_lon(ds_c)
            cape = get_var(ds_c, ["cape"])
            cape = np.where(cape < 50, np.nan, cape)
            plot_all_domains(
                "hrrr", run_str, fxx, "cape", lon, lat, cape,
                "SBCAPE (J/kg)", "J/kg", "YlOrRd",
                [100, 250, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000],
            )
        except Exception as e:
            print(f"Skipped hrrr cape F{fxx:03d}: {e}")

        # 5. SRH 0-3 km
        try:
            ds_s = safe_herbie_xarray(H, ":HLCY:3000-0 m")
            lon, lat = get_lat_lon(ds_s)
            srh = get_var(ds_s, ["hlcy"])
            plot_all_domains(
                "hrrr", run_str, fxx, "srh3", lon, lat, srh,
                "0-3 km SRH (m²/s²)", "m²/s²", "PuRd", np.arange(0, 550, 50),
            )
        except Exception as e:
            print(f"Skipped hrrr srh3 F{fxx:03d}: {e}")

    # Extra hours: SNOD & Snow Tot
    for fxx in cfg["fxx_extra"]:
        H = Herbie(run_dt, model="hrrr", product="sfc", fxx=fxx)
        try:
            ds_sd = safe_herbie_xarray(H, ":SNOD:surface")
            lon, lat = get_lat_lon(ds_sd)
            snod_in = get_var(ds_sd, ["sde", "snod"]) * 39.3701
            snod_in = np.where(snod_in < 0.25, np.nan, snod_in)
            plot_all_domains(
                "hrrr", run_str, fxx, "snod", lon, lat, snod_in,
                "Snow Depth (in)", "in", "Blues",
                [0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 18, 24],
            )
        except Exception as e:
            print(f"Skipped hrrr snod F{fxx:03d}: {e}")

        if fxx > 0:
            try:
                ds_st = safe_herbie_xarray(H, ":WEASD:surface")
                lon, lat = get_lat_lon(ds_st)
                snow_in = get_var(ds_st, ["sdwe", "weasd"]) / 25.4 * 10.0
                snow_in = np.where(snow_in < 0.25, np.nan, snow_in)
                plot_all_domains(
                    "hrrr", run_str, fxx, "snow_tot", lon, lat, snow_in,
                    "Total Snowfall 10:1 (in)", "in", "PuBu",
                    [0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 18, 24],
                )
            except Exception as e:
                print(f"Skipped hrrr snow_tot F{fxx:03d}: {e}")


def run_rrfs(run_dt, run_str):
    cfg = MODELS_CONFIG["rrfs"]
    for fxx in cfg["fxx_main"]:
        H = Herbie(run_dt, model="rrfs", product="prslev", fxx=fxx)
        try:
            ds = safe_herbie_xarray(H, ":REFC:")
            lon, lat = get_lat_lon(ds)
            refc = get_var(ds, ["refc"])
            refc = np.where(refc < 5, np.nan, refc)
            plot_all_domains(
                "rrfs", run_str, fxx, "refc", lon, lat, refc,
                "Composite Reflectivity", "dBZ", "turbo", np.arange(5, 75, 5),
            )
        except Exception as e:
            print(f"Skipped rrfs refc F{fxx:03d}: {e}")

        try:
            ds_t = safe_herbie_xarray(H, ":TMP:2 m above ground")
            lon, lat = get_lat_lon(ds_t)
            t2m_f = (get_var(ds_t, ["t2m", "t"]) - 273.15) * 9 / 5 + 32
            plot_all_domains(
                "rrfs", run_str, fxx, "t2m", lon, lat, t2m_f,
                "2m Temperature (°F)", "°F", "coolwarm", np.arange(-10, 105, 5),
            )
        except Exception as e:
            print(f"Skipped rrfs t2m F{fxx:03d}: {e}")


def run_refs(run_dt, run_str):
    cfg = MODELS_CONFIG["refs"]
    for fxx in cfg["fxx_main"]:
        H = Herbie(run_dt, model="refs", product="mean", fxx=fxx)
        try:
            ds_t = safe_herbie_xarray(H, ":TMP:2 m above ground")
            lon, lat = get_lat_lon(ds_t)
            t2m_f = (get_var(ds_t, ["t2m", "t"]) - 273.15) * 9 / 5 + 32
            plot_all_domains(
                "refs", run_str, fxx, "t2m", lon, lat, t2m_f,
                "REFS Mean 2m Temp (°F)", "°F", "coolwarm", np.arange(-10, 105, 5),
            )
        except Exception as e:
            print(f"Skipped refs t2m F{fxx:03d}: {e}")


def run_gfs(run_dt, run_str):
    cfg = MODELS_CONFIG["gfs"]
    for fxx in cfg["fxx_main"]:
        H = Herbie(run_dt, model="gfs", product="pgrb2.0p25", fxx=fxx)

        # 1. PRATE & MSLP
        try:
            ds_p = safe_herbie_xarray(H, ":(PRATE|PRMSL):")
            lon, lat = get_lat_lon(ds_p)
            prate = get_var(ds_p, ["prate"]) * 3600 / 25.4
            mslp = get_var(ds_p, ["prmsl", "mslma"]) / 100.0
            prate = np.where(prate < 0.01, np.nan, prate)
            plot_all_domains(
                "gfs", run_str, fxx, "prate_mslp", lon, lat, prate,
                "Precip Rate (in/hr) & MSLP (hPa)", "in/hr", "YlGnBu",
                [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
                contour_data=(mslp, np.arange(960, 1048, 4), "#222222"),
            )
        except Exception as e:
            print(f"Skipped gfs prate_mslp F{fxx:03d}: {e}")

        # 2. T2M & Wind + Feels Like
        try:
            ds_t = safe_herbie_xarray(H, ":TMP:2 m above ground")
            ds_u = safe_herbie_xarray(H, ":UGRD:10 m above ground")
            ds_v = safe_herbie_xarray(H, ":VGRD:10 m above ground")
            lon, lat = get_lat_lon(ds_t)
            t2m_c = get_var(ds_t, ["t2m", "t"]) - 273.15
            t2m_f = t2m_c * 9 / 5 + 32
            u10_ms = get_var(ds_u, ["u10", "u"])
            v10_ms = get_var(ds_v, ["v10", "v"])
            u_kt = u10_ms * 1.94384
            v_kt = v10_ms * 1.94384
            plot_all_domains(
                "gfs", run_str, fxx, "t2m_wind", lon, lat, t2m_f,
                "2m Temp (°F) & 10m Wind (kt)", "°F", "coolwarm", np.arange(-10, 105, 5),
                wind_uv=(u_kt, v_kt),
            )

            ds_d = safe_herbie_xarray(H, ":DPT:2 m above ground")
            d2m_c = get_var(ds_d, ["d2m", "dpt"]) - 273.15
            wind_mph = np.hypot(u10_ms, v10_ms) * 2.23694
            rh = calc_rh_from_t_td_c(t2m_c, d2m_c)
            feels_f = calc_feels_like_f(t2m_f, rh, wind_mph)
            plot_all_domains(
                "gfs", run_str, fxx, "feels", lon, lat, feels_f,
                "Wind Chill / Heat Index (°F)", "°F", "coolwarm", np.arange(-25, 115, 5),
            )
        except Exception as e:
            print(f"Skipped gfs t2m_wind/feels F{fxx:03d}: {e}")

        # 3. Severe & Upper-Air Derived (F06-F72)
        if fxx <= 72:
            try:
                ds_r = safe_herbie_xarray(H, ":REFC:entire atmosphere")
                lon, lat = get_lat_lon(ds_r)
                refc = get_var(ds_r, ["refc"])
                refc = np.where(refc < 5, np.nan, refc)
                plot_all_domains(
                    "gfs", run_str, fxx, "refc", lon, lat, refc,
                    "Composite Reflectivity", "dBZ", "turbo", np.arange(5, 75, 5),
                )
            except Exception as e:
                print(f"Skipped gfs refc F{fxx:03d}: {e}")

            try:
                ds_c = safe_herbie_xarray(H, ":CAPE:surface")
                lon, lat = get_lat_lon(ds_c)
                cape = get_var(ds_c, ["cape"])
                cape = np.where(cape < 50, np.nan, cape)
                plot_all_domains(
                    "gfs", run_str, fxx, "cape", lon, lat, cape,
                    "SBCAPE (J/kg)", "J/kg", "YlOrRd",
                    [100, 250, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000],
                )
            except Exception as e:
                print(f"Skipped gfs cape F{fxx:03d}: {e}")

            # 0-6 km Bulk Shear (10m to 500 mb)
            try:
                ds_u10 = safe_herbie_xarray(H, ":UGRD:10 m above ground")
                ds_v10 = safe_herbie_xarray(H, ":VGRD:10 m above ground")
                ds_u500 = safe_herbie_xarray(H, ":UGRD:500 mb")
                ds_v500 = safe_herbie_xarray(H, ":VGRD:500 mb")
                lon, lat = get_lat_lon(ds_u500)
                du = get_var(ds_u500, ["u"]) - get_var(ds_u10, ["u10", "u"])
                dv = get_var(ds_v500, ["v"]) - get_var(ds_v10, ["v10", "v"])
                shear_kt = np.hypot(du, dv) * 1.94384
                plot_all_domains(
                    "gfs", run_str, fxx, "shear06", lon, lat, shear_kt,
                    "0-6 km Bulk Shear (kt)", "kt", "PuRd", np.arange(10, 95, 5),
                )
            except Exception as e:
                print(f"Skipped gfs shear06 F{fxx:03d}: {e}")

            # 700-500 mb Lapse Rate (°C/km)
            try:
                ds_t700 = safe_herbie_xarray(H, ":TMP:700 mb")
                ds_t500 = safe_herbie_xarray(H, ":TMP:500 mb")
                ds_z700 = safe_herbie_xarray(H, ":HGT:700 mb")
                ds_z500 = safe_herbie_xarray(H, ":HGT:500 mb")
                lon, lat = get_lat_lon(ds_t500)
                dt = get_var(ds_t700, ["t"]) - get_var(ds_t500, ["t"])
                dz_km = (get_var(ds_z500, ["gh", "z"]) - get_var(ds_z700, ["gh", "z"])) / 1000.0
                lr75 = np.where(dz_km > 0.5, dt / dz_km, np.nan)
                plot_all_domains(
                    "gfs", run_str, fxx, "lr75", lon, lat, lr75,
                    "700-500 mb Lapse Rate (°C/km)", "°C/km", "magma_r", np.arange(4.5, 9.5, 0.5),
                )
            except Exception as e:
                print(f"Skipped gfs lr75 F{fxx:03d}: {e}")

    for fxx in cfg["fxx_extra"]:
        H = Herbie(run_dt, model="gfs", product="pgrb2.0p25", fxx=fxx)
        try:
            ds_sd = safe_herbie_xarray(H, ":SNOD:surface")
            lon, lat = get_lat_lon(ds_sd)
            snod_in = get_var(ds_sd, ["sde", "snod"]) * 39.3701
            snod_in = np.where(snod_in < 0.25, np.nan, snod_in)
            plot_all_domains(
                "gfs", run_str, fxx, "snod", lon, lat, snod_in,
                "Snow Depth (in)", "in", "Blues",
                [0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 18, 24],
            )
        except Exception as e:
            print(f"Skipped gfs snod F{fxx:03d}: {e}")


def run_gefs(run_dt, run_str):
    cfg = MODELS_CONFIG["gefs"]
    for fxx in cfg["fxx_main"]:
        H = Herbie(run_dt, model="gefs", product="atmos.5", member="avg", fxx=fxx)
        try:
            ds_h = safe_herbie_xarray(H, ":HGT:500 mb")
            lon, lat = get_lat_lon(ds_h)
            h500 = get_var(ds_h, ["gh", "z"]) / 10.0
            plot_all_domains(
                "gefs", run_str, fxx, "h500", lon, lat, h500,
                "500 mb Height Mean (dam)", "dam", "viridis", np.arange(492, 600, 6),
            )
        except Exception as e:
            print(f"Skipped gefs h500 F{fxx:03d}: {e}")

        try:
            ds_t = safe_herbie_xarray(H, ":TMP:2 m above ground")
            lon, lat = get_lat_lon(ds_t)
            t2m_f = (get_var(ds_t, ["t2m", "t"]) - 273.15) * 9 / 5 + 32
            plot_all_domains(
                "gefs", run_str, fxx, "t2m", lon, lat, t2m_f,
                "2m Temp Mean (°F)", "°F", "coolwarm", np.arange(-10, 105, 5),
            )
        except Exception as e:
            print(f"Skipped gefs t2m F{fxx:03d}: {e}")


def run_ifs(run_dt, run_str):
    cfg = MODELS_CONFIG["ifs"]
    for fxx in cfg["fxx_main"]:
        try:
            H = Herbie(run_dt, model="ifs", product="oper", fxx=fxx)
            if H.idx is None:
                print(f"Skipped ifs t2m F{fxx:03d}: index not yet available")
                continue
            ds_t = safe_herbie_xarray(H, ":2t:")
            lon, lat = get_lat_lon(ds_t)
            t2m_f = (get_var(ds_t, ["t2m", "2t"]) - 273.15) * 9 / 5 + 32
            plot_all_domains(
                "ifs", run_str, fxx, "t2m", lon, lat, t2m_f,
                "IFS 2m Temp (°F)", "°F", "coolwarm", np.arange(-10, 105, 5),
            )
        except Exception as e:
            print(f"Skipped ifs t2m F{fxx:03d}: {e}")


def run_nbm(run_dt, run_str):
    cfg = MODELS_CONFIG["nbm"]
    for fxx in cfg["fxx_main"]:
        H = Herbie(run_dt, model="nbm", product="co", fxx=fxx)
        try:
            ds_t = safe_herbie_xarray(H, ":TMP:2 m above ground")
            lon, lat = get_lat_lon(ds_t)
            t2m_f = (get_var(ds_t, ["t2m", "t"]) - 273.15) * 9 / 5 + 32
            plot_all_domains(
                "nbm", run_str, fxx, "t2m", lon, lat, t2m_f,
                "NBM 2m Temp (°F)", "°F", "coolwarm", np.arange(-10, 105, 5),
            )
        except Exception as e:
            print(f"Skipped nbm t2m F{fxx:03d}: {e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    run_dt = get_latest_cycle_utc()
    run_str = run_dt.strftime("%Y-%m-%d_%Hz")
    print(f"Building weather model maps for cycle: {run_str}")

    runners = [
        ("hrrr", run_hrrr),
        ("rrfs", run_rrfs),
        ("refs", run_refs),
        ("gfs", run_gfs),
        ("gefs", run_gefs),
        ("ifs", run_ifs),
        ("nbm", run_nbm),
    ]

    for model_name, fn in runners:
        print(f"--- Running {model_name.upper()} ---")
        fn(run_dt, run_str)
        cleanup_old_runs(model_name, run_str)


if __name__ == "__main__":
    main()
