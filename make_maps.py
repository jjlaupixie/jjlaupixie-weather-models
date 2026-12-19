import os
import json
import shutil
from datetime import datetime, timedelta, timezone
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from herbie import Herbie

# All 7 regions: [West Lon, East Lon, South Lat, North Lat]
REGIONS = {
    "conus":     [-125.0, -66.0, 24.0, 50.0],
    "midwest":   [-96.5,  -80.0, 36.5, 47.0],
    "ohio":      [-85.5,  -80.0, 38.0, 42.3],
    "oklahoma":  [-103.5, -94.0, 33.5, 37.3],
    "chicago":   [-89.5,  -86.5, 40.8, 43.0],
    "milwaukee": [-89.5,  -86.5, 42.2, 44.3],
    "tennessee": [-90.5,  -81.5, 34.8, 37.0],
}

OUT_ROOT = "docs/images"
MANIFEST_PATH = "docs/manifest.json"
MAX_RUNS_KEEP = 4
os.makedirs(OUT_ROOT, exist_ok=True)

CST = timezone(timedelta(hours=-6))

# Shifted back 4 hrs so GFS/GEFS/ECMWF/NBM are guaranteed to be posted
now = datetime.now(timezone.utc) - timedelta(hours=4)
run_hour = (now.hour // 6) * 6
run_time = now.replace(hour=run_hour, minute=0, second=0, microsecond=0)
run_id = run_time.strftime("%Y-%m-%d_%Hz")
run_str = run_time.strftime("%Y-%m-%d %H:00")

# Parameter configurations (single GRIB2 fields + derived fields)
JOBS = [
    # --- HRRR (0–18h, fast storm timing & nowcasting) ---
    {"model": "hrrr", "product": "sfc", "param": "refc",     "type": "single", "search": "REFC:entire atmosphere", "hours": [0, 3, 6, 9, 12, 15, 18], "title": "Composite Reflectivity (dBZ)",        "cmap": "turbo"},
    {"model": "hrrr", "product": "sfc", "param": "t2m_wind", "type": "t2m_wind", "hours": [0, 3, 6, 9, 12, 15, 18], "title": "2m Temp (°F) & 10m Wind Barbs",       "cmap": "RdYlBu_r"},
    {"model": "hrrr", "product": "sfc", "param": "d2m",      "type": "single", "search": "DPT:2 m above ground",   "hours": [0, 3, 6, 9, 12, 15, 18], "title": "2m Dew Point (°F)",                   "cmap": "BrBG"},
    {"model": "hrrr", "product": "sfc", "param": "prate_mslp","type": "prate_mslp","hours": [0, 3, 6, 9, 12, 15, 18], "title": "Precip Rate & MSLP (mb)",           "cmap": "YlGnBu"},
    {"model": "hrrr", "product": "sfc", "param": "feels",    "type": "feels",  "hours": [0, 3, 6, 9, 12, 15, 18], "title": "Wind Chill / Heat Index (°F)",        "cmap": "RdYlBu_r"},
    {"model": "hrrr", "product": "sfc", "param": "cape",     "type": "single", "search": "CAPE:surface",           "hours": [0, 3, 6, 9, 12, 15, 18], "title": "Surface-Based CAPE (J/kg)",           "cmap": "plasma"},
    {"model": "hrrr", "product": "sfc", "param": "shear06",  "type": "shear06","hours": [0, 6, 12, 18],           "title": "0-6 km Bulk Shear (kt)",              "cmap": "magma_r"},
    {"model": "hrrr", "product": "prs", "param": "lr75",     "type": "lr75",   "hours": [0, 6, 12, 18],           "title": "700-500 mb Lapse Rate (°C/km)",       "cmap": "hot_r"},
    {"model": "hrrr", "product": "sfc", "param": "snow_tot", "type": "single", "search": "WEASD:surface",          "hours": [6, 12, 18],              "title": "Total Snowfall (10:1, in)",           "cmap": "PuBu"},
    {"model": "hrrr", "product": "sfc", "param": "snod",     "type": "single", "search": "SNOD:surface",           "hours": [0, 6, 12, 18],           "title": "Snow Depth (in)",                     "cmap": "Blues"},

    # --- RRFS (3 km multi-day) ---
    {"model": "rrfs", "product": "prslev", "param": "refc",     "type": "single",   "search": "REFC:entire atmosphere", "hours": [6, 12, 24, 36, 48], "title": "Composite Reflectivity (dBZ)", "cmap": "turbo"},
    {"model": "rrfs", "product": "prslev", "param": "t2m_wind", "type": "t2m_wind", "hours": [6, 12, 24, 36, 48], "title": "2m Temp (°F) & 10m Wind Barbs", "cmap": "RdYlBu_r"},
    {"model": "rrfs", "product": "prslev", "param": "cape",     "type": "single",   "search": "CAPE:surface",           "hours": [6, 12, 24, 36, 48], "title": "Surface-Based CAPE (J/kg)",    "cmap": "plasma"},
    {"model": "rrfs", "product": "prslev", "param": "snow_tot", "type": "single",   "search": "WEASD:surface",          "hours": [12, 24, 36, 48],    "title": "Total Snowfall (10:1, in)",    "cmap": "PuBu"},

    # --- REFS (3 km ensemble mean) ---
    {"model": "refs", "product": "mean", "param": "t2m",  "type": "single", "search": "TMP:2 m above ground",   "hours": [6, 12, 24, 36, 48], "title": "2m Temp Mean (°F)",     "cmap": "RdYlBu_r"},
    {"model": "refs", "product": "mean", "param": "refc", "type": "single", "search": "REFC:entire atmosphere", "hours": [6, 12, 24, 36, 48], "title": "Sim. Radar Mean (dBZ)", "cmap": "turbo"},

    # --- GFS (Synoptic / week ahead) ---
    {"model": "gfs", "product": "pgrb2.0p25", "param": "prate_mslp", "type": "prate_mslp", "hours": [6, 12, 24, 48, 72, 120], "title": "Precip Rate & MSLP (mb)",     "cmap": "YlGnBu"},
    {"model": "gfs", "product": "pgrb2.0p25", "param": "t2m_wind",   "type": "t2m_wind",   "hours": [6, 12, 24, 48, 72, 120], "title": "2m Temp (°F) & 10m Wind",     "cmap": "RdYlBu_r"},
    {"model": "gfs", "product": "pgrb2.0p25", "param": "d2m",        "type": "single",     "search": "DPT:2 m above ground",   "hours": [6, 12, 24, 48, 72],      "title": "2m Dew Point (°F)",           "cmap": "BrBG"},
    {"model": "gfs", "product": "pgrb2.0p25", "param": "refc",       "type": "single",     "search": "REFC:entire atmosphere", "hours": [6, 12, 24, 48, 72],      "title": "Composite Reflectivity (dBZ)", "cmap": "turbo"},
    {"model": "gfs", "product": "pgrb2.0p25", "param": "cape",       "type": "single",     "search": "CAPE:surface",           "hours": [6, 12, 24, 48, 72],      "title": "Surface-Based CAPE (J/kg)",   "cmap": "plasma"},
    {"model": "gfs", "product": "pgrb2.0p25", "param": "lr75",       "type": "lr75",       "hours": [12, 24, 48, 72],         "title": "700-500 mb Lapse Rate (°C/km)", "cmap": "hot_r"},
    {"model": "gfs", "product": "pgrb2.0p25", "param": "shear06",    "type": "shear06",    "hours": [12, 24, 48, 72],         "title": "0-6 km Bulk Shear (kt)",      "cmap": "magma_r"},
    {"model": "gfs", "product": "pgrb2.0p25", "param": "snow_tot",   "type": "single",     "search": "WEASD:surface",          "hours": [12, 24, 48, 72, 120],    "title": "Total Snowfall (10:1, in)",   "cmap": "PuBu"},
    {"model": "gfs", "product": "pgrb2.0p25", "param": "snod",       "type": "single",     "search": "SNOD:surface",           "hours": [12, 24, 48, 72, 120],    "title": "Snow Depth (in)",             "cmap": "Blues"},

    # --- GEFS (Global ensemble mean) ---
    {"model": "gefs", "product": "atmos.5", "param": "t2m",  "type": "single", "search": "TMP:2 m above ground", "hours": [12, 24, 48, 72, 120], "title": "2m Temp Mean (°F)",        "cmap": "RdYlBu_r", "member": "mean"},
    {"model": "gefs", "product": "atmos.5", "param": "h500", "type": "single", "search": "HGT:500 mb",           "hours": [12, 24, 48, 72, 120], "title": "500 mb Height Mean (dam)", "cmap": "viridis",  "member": "mean"},

    # --- ECMWF Open Data (Euro) ---
    {"model": "ifs", "product": "oper", "param": "t2m", "type": "single", "search": ":2t:", "hours": [12, 24, 48, 72, 120], "title": "2m Temperature (°F)", "cmap": "RdYlBu_r"},

    # --- NBM (National Blend of Models) ---
    {"model": "nbm", "product": "co", "param": "t2m", "type": "single", "search": ":TMP:2 m above ground:.*fcst$", "hours": [6, 12, 24, 48, 72], "title": "2m Temperature (°F)", "cmap": "RdYlBu_r"},
]

if os.path.exists(MANIFEST_PATH):
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)
else:
    manifest = {"models": {}}

def fetch_var(H, search):
    ds = H.xarray(search, remove_grib=False)
    v = list(ds.data_vars)[0]
    return ds[v], ds.longitude, ds.latitude

def get_grid_slice(lons, lats, data, extent, stride=1):
    lon_norm = ((lons + 180) % 360) - 180
    mask = (lon_norm >= extent[0]) & (lon_norm <= extent[1]) & (lats >= extent[2]) & (lats <= extent[3])
    return lon_norm, lats, data, mask

def render_region(ax, lons, lats, data, model, param, fxx, title, cmap, vmin, vmax,
                  u_wind=None, v_wind=None, mslp=None, plot_text=False):
    lon_norm = ((lons + 180) % 360) - 180
    ax.set_facecolor("#1e2530")
    ax.add_feature(cfeature.LAND, facecolor="#f4f6f8", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#d9e6f2", zorder=0)
    ax.add_feature(cfeature.STATES, linewidth=0.8, edgecolor="#333333", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=1.0, edgecolor="black", zorder=3)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=3)

    pcm = ax.pcolormesh(
        lon_norm, lats, data,
        transform=ccrs.PlateCarree(), cmap=cmap,
        vmin=vmin, vmax=vmax, shading="auto", zorder=2
    )

    if mslp is not None:
        levels = np.arange(956, 1052, 4)
        cs = ax.contour(lon_norm, lats, mslp, levels=levels, colors="black", linewidths=0.9, transform=ccrs.PlateCarree(), zorder=4)
        ax.clabel(cs, inline=True, fontsize=7, fmt="%d")

    if u_wind is not None and v_wind is not None:
        extent = ax.get_extent(crs=ccrs.PlateCarree())
        ny, nx = data.shape
        # Dynamic skip so barbs stay readable at any zoom
        skip = max(1, int(min(ny, nx) / 14))
        ax.barbs(
            lon_norm[::skip, ::skip], lats[::skip, ::skip],
            u_wind[::skip, ::skip], v_wind[::skip, ::skip],
            length=5, linewidth=0.6, color="#111111", transform=ccrs.PlateCarree(), zorder=5
        )

    if plot_text:
        extent = ax.get_extent(crs=ccrs.PlateCarree())
        ny, nx = data.shape
        step = max(1, int(min(ny, nx) / 11))
        for i in range(0, ny, step):
            for j in range(0, nx, step):
                lo, la, val = float(lon_norm.values[i, j]), float(lats.values[i, j]), float(data.values[i, j])
                if extent[0] <= lo <= extent[1] and extent[2] <= la <= extent[3] and np.isfinite(val):
                    ax.text(lo, la, f"{val:.0f}", fontsize=6.5, fontweight="bold",
                            color="black", ha="center", va="center",
                            bbox=dict(boxstyle="round,pad=0.1", fc="white", alpha=0.55, ec="none"),
                            transform=ccrs.PlateCarree(), zorder=6)
    return pcm

def save_all_regions(lons, lats, data, model, param, fxx, title, cmap, vmin=None, vmax=None,
                     u_wind=None, v_wind=None, mslp=None, plot_text=False):
    run_dir = os.path.join(OUT_ROOT, model, run_id)
    os.makedirs(run_dir, exist_ok=True)
    valid_utc = run_time + timedelta(hours=fxx)
    valid_cst = valid_utc.astimezone(CST)

    for reg_name, extent in REGIONS.items():
        fig = plt.figure(figsize=(10, 6.5), dpi=120, facecolor="#14181f")
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.set_extent(extent, crs=ccrs.PlateCarree())

        pcm = render_region(ax, lons, lats, data, model, param, fxx, title, cmap, vmin, vmax,
                            u_wind=u_wind, v_wind=v_wind, mslp=mslp, plot_text=plot_text)
        cbar = plt.colorbar(pcm, ax=ax, shrink=0.78, pad=0.02, label=title)
        cbar.ax.yaxis.label.set_color("#e6edf3")
        cbar.ax.tick_params(colors="#e6edf3")

        ax.set_title(
            f"{model.upper()} | {title} | Init: {run_time:%m/%d %HZ} | F{fxx:03d}\n"
            f"Valid: {valid_cst:%a %m/%d %I:%M %p} CST ({valid_utc:%HZ})",
            fontsize=11, fontweight="bold", color="#e6edf3", pad=10
        )
        out_path = os.path.join(run_dir, f"{param}_{reg_name}_f{fxx:03d}.png")
        plt.savefig(out_path, bbox_inches="tight", pad_inches=0.12, facecolor=fig.get_facecolor())
        plt.close(fig)

updated_models = {}

for job in JOBS:
    m, p, jtype = job["model"], job["param"], job["type"]
    kwargs = {"model": m, "product": job["product"], "priority": ["aws"]}
    if "member" in job:
        kwargs["member"] = job["member"]

    for fxx in job["hours"]:
        try:
            H = Herbie(run_str, fxx=fxx, **kwargs)
            if jtype == "single":
                data, lons, lats = fetch_var(H, job["search"])
                vmin, vmax = None, None
                if p in ("t2m", "d2m"):
                    data = (data - 273.15) * 9 / 5 + 32
                    vmin, vmax = (0, 85) if p == "t2m" else (0, 75)
                elif p == "refc":
                    data = data.where(data >= 5)
                    vmin, vmax = 0, 70
                elif p == "cape":
                    data = data.where(data >= 50)
                    vmin, vmax = 0, 4000
                elif p == "snow_tot":
                    data = (data / 2.54)  # kg/m² (~mm liquid) -> inches at 10:1
                    data = data.where(data >= 0.1)
                    vmin, vmax = 0, 18
                elif p == "snod":
                    data = data * 39.3701  # meters -> inches
                    data = data.where(data >= 0.1)
                    vmin, vmax = 0, 24
                elif p == "h500":
                    data = data / 10.0
                    vmin, vmax = 480, 600
                save_all_regions(lons, lats, data, m, p, fxx, job["title"], job["cmap"], vmin, vmax)

            elif jtype == "t2m_wind":
                t2m, lons, lats = fetch_var(H, "TMP:2 m above ground")
                u10, _, _ = fetch_var(H, "UGRD:10 m above ground")
                v10, _, _ = fetch_var(H, "VGRD:10 m above ground")
                t_f = (t2m - 273.15) * 9 / 5 + 32
                save_all_regions(lons, lats, t_f, m, p, fxx, job["title"], job["cmap"], 0, 90,
                                 u_wind=u10 * 1.94384, v_wind=v10 * 1.94384, plot_text=True)

            elif jtype == "prate_mslp":
                pr, lons, lats = fetch_var(H, "PRATE:surface")
                mslp_key = "MSLMA:mean sea level" if m == "hrrr" else "PRMSL:mean sea level"
                mslp, _, _ = fetch_var(H, mslp_key)
                pr_inhr = (pr * 3600 / 25.4).where((pr * 3600 / 25.4) >= 0.01)
                save_all_regions(lons, lats, pr_inhr, m, p, fxx, job["title"], job["cmap"], 0, 1.5, mslp=mslp / 100.0)

            elif jtype == "feels":
                t2m, lons, lats = fetch_var(H, "TMP:2 m above ground")
                u10, _, _ = fetch_var(H, "UGRD:10 m above ground")
                v10, _, _ = fetch_var(H, "VGRD:10 m above ground")
                t_f = (t2m - 273.15) * 9 / 5 + 32
                w_mph = np.sqrt(u10**2 + v10**2) * 2.23694
                # NWS Wind Chill formula (applies where T <= 50F and wind >= 3 mph)
                wc = 35.74 + 0.6215 * t_f - 35.75 * (w_mph ** 0.16) + 0.4275 * t_f * (w_mph ** 0.16)
                feels = np.where((t_f <= 50) & (w_mph >= 3), wc, t_f)
                save_all_regions(lons, lats, t2m.copy(data=feels), m, p, fxx, job["title"], job["cmap"], -20, 95)

            elif jtype == "shear06":
                u500, lons, lats = fetch_var(H, "UGRD:500 mb")
                v500, _, _ = fetch_var(H, "VGRD:500 mb")
                u10, _, _ = fetch_var(H, "UGRD:10 m above ground")
                v10, _, _ = fetch_var(H, "VGRD:10 m above ground")
                shear_kt = np.sqrt((u500 - u10)**2 + (v500 - v10)**2) * 1.94384
                save_all_regions(lons, lats, shear_kt, m, p, fxx, job["title"], job["cmap"], 0, 80)

            elif jtype == "lr75":
                t700, lons, lats = fetch_var(H, "TMP:700 mb")
                t500, _, _ = fetch_var(H, "TMP:500 mb")
                z700, _, _ = fetch_var(H, "HGT:700 mb")
                z500, _, _ = fetch_var(H, "HGT:500 mb")
                lr = (t700 - t500) / ((z500 - z700) / 1000.0)
                save_all_regions(lons, lats, lr, m, p, fxx, job["title"], job["cmap"], 4.0, 9.5)

            updated_models.setdefault(m, {}).setdefault(p, set()).add(fxx)
        except Exception as e:
            print(f"Skipped {m} {p} F{fxx:03d}: {e}")

for m, params_map in updated_models.items():
    m_entry = manifest["models"].setdefault(m, {})
    m_entry[run_id] = {p: sorted(list(hrs)) for p, hrs in params_map.items()}
    sorted_runs = sorted(m_entry.keys(), reverse=True)
    for old_run in sorted_runs[MAX_RUNS_KEEP:]:
        del m_entry[old_run]
        old_dir = os.path.join(OUT_ROOT, m, old_run)
        if os.path.exists(old_dir):
            shutil.rmtree(old_dir)

with open(MANIFEST_PATH, "w") as f:
    json.dump(manifest, f, indent=2)
