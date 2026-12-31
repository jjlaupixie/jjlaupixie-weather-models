import argparse
import os
import shutil
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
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

BASE_OUT_DIR = "docs/images"
CST = timezone(timedelta(hours=-6))

# Only CONUS (for pinch/wheel zooming) and Ohio
DOMAINS = {
    "conus": (-126.0, -66.0, 23.0, 50.0),
    "ohio": (-88.5, -79.5, 36.5, 42.8),
}

# Pre-build Cartopy features once so they are reused across every plot
FEAT_LAND = cfeature.LAND.with_scale("50m")
FEAT_OCEAN = cfeature.OCEAN.with_scale("50m")
FEAT_COAST = cfeature.COASTLINE.with_scale("50m")
FEAT_BORDERS = cfeature.BORDERS.with_scale("50m")
FEAT_STATES = cfeature.STATES.with_scale("50m")

MODELS_CONFIG = {
    "hrrr": {
        "product": "sfc",
        "fxx_main": list(range(0, 19)) + [21, 24, 27, 30, 36, 42, 48],
    },
    "rrfs": {
        "product": "prslev",
        "fxx_main": list(range(0, 19, 2)) + list(range(21, 49, 3)),
    },
    "gfs": {
        "product": "pgrb2.0p25",
        "fxx_main": list(range(0, 49, 3)),
    },
}


def find_latest_cycle_utc(model, product, max_hours_back=6):
    """Grab the freshest available cycle starting 1 hour ago (no 8-hour-old runs)."""
    now = datetime.now(timezone.utc)
    if model in ("hrrr", "rrfs"):
        start = (now - timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
        for back in range(max_hours_back):
            cand = start - timedelta(hours=back)
            try:
                H = Herbie(cand, model=model, product=product, fxx=0, priority=["aws"])
                if H.grib is not None:
                    return cand
            except Exception:
                continue
        return start
    else:
        ref = now - timedelta(hours=1)
        cycle_hour = (ref.hour // 6) * 6
        start = ref.replace(hour=cycle_hour, minute=0, second=0, microsecond=0)
        for back in range(0, 18, 6):
            cand = start - timedelta(hours=back)
            try:
                H = Herbie(cand, model=model, product=product, fxx=0, priority=["aws"])
                if H.grib is not None:
                    return cand
            except Exception:
                continue
        return start


def safe_herbie_xarray(H, search, **kwargs):
    res = H.xarray(search, remove_grib=False, **kwargs)
    if isinstance(res, list):
        if not res:
            raise ValueError(f"Empty dataset list for search={search}")
        return xr.merge(res, compat="override", join="outer")
    return res


def get_lat_lon(ds):
    lat_name = "latitude" if "latitude" in ds.coords else "lat"
    lon_name = "longitude" if "longitude" in ds.coords else "lon"
    lat = ds[lat_name].values
    lon = ds[lon_name].values
    if np.nanmax(lon) > 180:
        lon = ((lon + 180) % 360) - 180
    return lon, lat


def get_var(ds, candidates):
    for name in candidates:
        if name in ds.data_vars:
            arr = ds[name].squeeze().values
            while arr.ndim > 2:
                arr = arr[0]
            return arr
    raise KeyError(f"None of {candidates} found in {list(ds.data_vars)}")


def cleanup_old_runs(model, current_run_str):
    model_dir = os.path.join(BASE_OUT_DIR, model)
    if not os.path.isdir(model_dir):
        return
    for old in os.listdir(model_dir):
        if old != current_run_str:
            shutil.rmtree(os.path.join(model_dir, old), ignore_errors=True)


def plot_all_domains(model, run_dt, run_str, fxx, param, lon, lat, data, title, unit, cmap, levels, contour_data=None, wind_uv=None):
    out_dir = os.path.join(BASE_OUT_DIR, model, run_str)
    os.makedirs(out_dir, exist_ok=True)
    valid_utc = run_dt + timedelta(hours=fxx)
    valid_cst = valid_utc.astimezone(CST)

    is_refl = param in ("refc", "refd1km", "refc_uh")
    fig_bg = "#ffffff" if is_refl else "#14181f"
    txt_color = "#000000" if is_refl else "#e6edf3"

    for domain_name, extent in DOMAINS.items():
        out_path = os.path.join(out_dir, f"{param}_{domain_name}_f{fxx:03d}.png")
        fig = plt.figure(figsize=(10, 6.2), dpi=100, facecolor=fig_bg)
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.set_facecolor("#ffffff" if is_refl else "#1e2530")
        ax.add_feature(FEAT_LAND, facecolor="#ffffff" if is_refl else "#f4f4f0", zorder=0)
        ax.add_feature(FEAT_OCEAN, facecolor="#ffffff" if is_refl else "#dce9f5", zorder=0)
        ax.add_feature(FEAT_COAST, linewidth=0.6, zorder=3)
        ax.add_feature(FEAT_BORDERS, linewidth=0.7, zorder=3)
        ax.add_feature(FEAT_STATES, linewidth=0.45, edgecolor="#555555", zorder=3)
        try:
            cf = ax.contourf(
                lon, lat, data, levels=levels, cmap=cmap, extend="both",
                transform=ccrs.PlateCarree(), zorder=1,
            )
            cbar = fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.03, aspect=40, shrink=0.88)
            cbar.set_label(unit, fontsize=9, color=txt_color)
            cbar.ax.tick_params(colors=txt_color)

            if contour_data is not None:
                c_arr, c_levels, c_color = contour_data
                cs = ax.contour(
                    lon, lat, c_arr, levels=c_levels, colors=c_color, linewidths=0.7,
                    transform=ccrs.PlateCarree(), zorder=2,
                )
                ax.clabel(cs, inline=True, fontsize=7, fmt="%d")

            if wind_uv is not None:
                u, v = wind_uv
                ny, nx = u.shape
                step = max(1, min(ny, nx) // 22)
                lon2d, lat2d = np.meshgrid(lon, lat) if lon.ndim == 1 else (lon, lat)
                ax.barbs(
                    lon2d[::step, ::step], lat2d[::step, ::step],
                    u[::step, ::step], v[::step, ::step],
                    length=4.5, linewidth=0.5, color="#222222",
                    transform=ccrs.PlateCarree(), zorder=4,
                )

            ax.set_title(
                f"{model.upper()} | {title} | Init: {run_dt:%m/%d %HZ} | F{fxx:03d}\n"
                f"Valid: {valid_cst:%a %m/%d %I:%M %p} CST ({valid_utc:%HZ})",
                fontsize=10.5, fontweight="bold", color=txt_color, pad=8,
            )
            fig.savefig(out_path, bbox_inches="tight", pad_inches=0.08, facecolor=fig_bg)
        finally:
            plt.close(fig)


def process_single_hour(model, product, run_dt, run_str, fxx):
    try:
        H = Herbie(run_dt, model=model, product=product, fxx=fxx, priority=["aws"])
    except Exception as e:
        print(f"Skipped {model} F{fxx:03d}: {e}")
        return fxx, False

    print(f"[{model.upper()}] Processing F{fxx:03d} ({product})...")

    try:
        ds = safe_herbie_xarray(H, ":REFC:")
        lon, lat = get_lat_lon(ds)
        refc = get_var(ds, ["refc"])
        refc = np.where(refc < 5, np.nan, refc)
        plot_all_domains(model, run_dt, run_str, fxx, "refc", lon, lat, refc,
                         "Composite Reflectivity", "dBZ", "turbo", np.arange(5, 75, 5))
    except Exception as e:
        print(f"Skipped {model} refc F{fxx:03d}: {e}")

    try:
        ds_t = safe_herbie_xarray(H, ":TMP:2 m above ground")
        ds_u = safe_herbie_xarray(H, ":UGRD:10 m above ground")
        ds_v = safe_herbie_xarray(H, ":VGRD:10 m above ground")
        lon, lat = get_lat_lon(ds_t)
        raw_t = get_var(ds_t, ["t2m", "t"])
        t_c = raw_t - 273.15 if np.nanmedian(raw_t) > 100.0 else raw_t
        t2m_f = t_c * 9 / 5 + 32
        u_kt = get_var(ds_u, ["u10", "u"]) * 1.94384
        v_kt = get_var(ds_v, ["v10", "v"]) * 1.94384
        plot_all_domains(model, run_dt, run_str, fxx, "t2m_wind", lon, lat, t2m_f,
                         "2m Temp (°F) & 10m Wind (kt)", "°F", "coolwarm",
                         np.arange(-10, 105, 5), wind_uv=(u_kt, v_kt))
    except Exception as e:
        print(f"Skipped {model} t2m_wind F{fxx:03d}: {e}")

    try:
        mslp_key = "MSLMA" if model == "hrrr" else "PRMSL"
        ds_p = safe_herbie_xarray(H, f":(PRATE|{mslp_key}):")
        lon, lat = get_lat_lon(ds_p)
        prate = get_var(ds_p, ["prate"]) * 3600 / 25.4
        mslp = get_var(ds_p, ["mslma", "prmsl"]) / 100.0
        prate = np.where(prate < 0.01, np.nan, prate)
        plot_all_domains(model, run_dt, run_str, fxx, "prate_mslp", lon, lat, prate,
                         "Precip Rate (in/hr) & MSLP (hPa)", "in/hr", "YlGnBu",
                         [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
                         contour_data=(mslp, np.arange(960, 1048, 4), "#222222"))
    except Exception as e:
        print(f"Skipped {model} prate_mslp F{fxx:03d}: {e}")

    try:
        ds_c = safe_herbie_xarray(H, ":CAPE:surface")
        lon, lat = get_lat_lon(ds_c)
        cape = get_var(ds_c, ["cape"])
        cape = np.where(cape < 50, np.nan, cape)
        plot_all_domains(model, run_dt, run_str, fxx, "cape", lon, lat, cape,
                         "SBCAPE (J/kg)", "J/kg", "YlOrRd",
                         [100, 250, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000])
    except Exception as e:
        print(f"Skipped {model} cape F{fxx:03d}: {e}")

    try:
        ds_d = safe_herbie_xarray(H, ":DPT:2 m above ground")
        lon, lat = get_lat_lon(ds_d)
        raw_d = get_var(ds_d, ["d2m", "dpt"])
        d_c = raw_d - 273.15 if np.nanmedian(raw_d) > 100.0 else raw_d
        d2m_f = d_c * 9 / 5 + 32
        plot_all_domains(model, run_dt, run_str, fxx, "d2m", lon, lat, d2m_f,
                         "2m Dew Point (°F)", "°F", "BrBG", np.arange(0, 82, 4))
    except Exception as e:
        print(f"Skipped {model} d2m F{fxx:03d}: {e}")

    return fxx, True


def run_model_parallel(model):
    cfg = MODELS_CONFIG[model]
    product = cfg["product"]
    run_dt = find_latest_cycle_utc(model, product)
    run_str = run_dt.strftime("%Y-%m-%d_%Hz")
    workers = min(4, os.cpu_count() or 2)
    print(f"=== Running {model.upper()} for cycle {run_str} (parallel workers={workers}) ===")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(process_single_hour, model, product, run_dt, run_str, fxx)
            for fxx in cfg["fxx_main"]
        ]
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as e:
                print(f"Worker error in {model}: {e}")

    cleanup_old_runs(model, run_str)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default="all", choices=["hrrr", "rrfs", "gfs", "all"])
    args = parser.parse_args()

    groups = ["hrrr", "rrfs", "gfs"] if args.group == "all" else [args.group]
    for g in groups:
        run_model_parallel(g)


if __name__ == "__main__":
    main()