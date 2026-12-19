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

# Latest available 00/06/12/18Z cycle (shifted back 2 hrs for posting lag)
now = datetime.now(timezone.utc) - timedelta(hours=2)
run_hour = (now.hour // 6) * 6
run_time = now.replace(hour=run_hour, minute=0, second=0, microsecond=0)
run_id = run_time.strftime("%Y-%m-%d_%Hz")
run_str = run_time.strftime("%Y-%m-%d %H:00")

# Curated, high-value jobs only
JOBS = [
    # HRRR (Storm timing & nowcasting)
    {"model": "hrrr", "product": "sfc",        "param": "refc", "search": "REFC:entire atmosphere",        "hours": [0, 3, 6, 9, 12, 15, 18], "title": "Composite Reflectivity (dBZ)", "cmap": "turbo"},
    {"model": "hrrr", "product": "sfc",        "param": "t2m",  "search": "TMP:2 m above ground",          "hours": [0, 3, 6, 9, 12, 15, 18], "title": "2m Temperature (°F)",          "cmap": "RdYlBu_r"},
    {"model": "hrrr", "product": "sfc",        "param": "d2m",  "search": "DPT:2 m above ground",          "hours": [0, 3, 6, 9, 12, 15, 18], "title": "2m Dew Point (°F)",            "cmap": "BrBG"},
    {"model": "hrrr", "product": "sfc",        "param": "cape", "search": "CAPE:surface",                  "hours": [0, 3, 6, 9, 12, 15, 18], "title": "Surface-Based CAPE (J/kg)",    "cmap": "plasma"},
    {"model": "hrrr", "product": "sfc",        "param": "srh3", "search": "HLCY:3000-0 m above ground",    "hours": [0, 3, 6, 9, 12, 15, 18], "title": "0-3 km SRH (m²/s²)",           "cmap": "inferno"},

    # RRFS (Multi-day 3km mesoscale)
    {"model": "rrfs", "product": "prslev",     "param": "t2m",  "search": "TMP:2 m above ground",          "hours": [6, 12, 24, 36, 48],      "title": "2m Temperature (°F)",          "cmap": "RdYlBu_r"},
    {"model": "rrfs", "product": "prslev",     "param": "t850", "search": "TMP:850 mb",                    "hours": [6, 12, 24, 36, 48],      "title": "850 mb Temperature (°C)",      "cmap": "RdYlBu_r"},

    # REFS (3km regional ensemble mean)
    {"model": "refs", "product": "mean",       "param": "t2m",  "search": "TMP:2 m above ground",          "hours": [6, 12, 24, 36, 48],      "title": "2m Temp Mean (°F)",            "cmap": "RdYlBu_r"},
    {"model": "refs", "product": "mean",       "param": "refc", "search": "REFC:entire atmosphere",        "hours": [6, 12, 24, 36, 48],      "title": "Sim. Radar Mean (dBZ)",        "cmap": "turbo"},

    # GFS (Synoptic / week ahead)
    {"model": "gfs",  "product": "pgrb2.0p25", "param": "t2m",  "search": "TMP:2 m above ground",          "hours": [6, 12, 24, 48, 72, 120], "title": "2m Temperature (°F)",          "cmap": "RdYlBu_r"},
    {"model": "gfs",  "product": "pgrb2.0p25", "param": "t850", "search": "TMP:850 mb",                    "hours": [6, 12, 24, 48, 72, 120], "title": "850 mb Temperature (°C)",      "cmap": "RdYlBu_r"},
    {"model": "gfs",  "product": "pgrb2.0p25", "param": "h500", "search": "HGT:500 mb",                    "hours": [6, 12, 24, 48, 72, 120], "title": "500 mb Height (dam)",          "cmap": "viridis"},

    # GEFS (Global ensemble mean)
    {"model": "gefs", "product": "atmos.5",    "param": "t2m",  "search": "TMP:2 m above ground",          "hours": [6, 12, 24, 48, 72, 120], "title": "2m Temp Mean (°F)",            "cmap": "RdYlBu_r", "member": "mean"},
    {"model": "gefs", "product": "atmos.5",    "param": "h500", "search": "HGT:500 mb",                    "hours": [6, 12, 24, 48, 72, 120], "title": "500 mb Height Mean (dam)",     "cmap": "viridis",  "member": "mean"},

    # ECMWF Open Data (Euro)
    {"model": "ifs",  "product": "oper",       "param": "t2m",  "search": ":2t:",                          "hours": [6, 12, 24, 48, 72, 120], "title": "2m Temperature (°F)",          "cmap": "RdYlBu_r"},

    # NBM (National Blend of Models)
    {"model": "nbm",  "product": "co",         "param": "t2m",  "search": ":TMP:2 m above ground:.*fcst$", "hours": [6, 12, 24, 48, 72],      "title": "2m Temperature (°F)",          "cmap": "RdYlBu_r"},
]

if os.path.exists(MANIFEST_PATH):
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)
else:
    manifest = {"models": {}}

def plot_all_regions(ds, model, param, fxx, title, cmap):
    var = list(ds.data_vars)[0]
    data = ds[var]

    vmin, vmax, label = None, None, title
    if param in ("t2m", "d2m"):
        data = (data - 273.15) * 9 / 5 + 32
        vmin, vmax = (0, 80) if param == "t2m" else (0, 75)
    elif param == "t850":
        data = data - 273.15
        vmin, vmax = -20, 25
    elif param == "h500":
        data = data / 10.0
        vmin, vmax = 480, 600
    elif param == "refc":
        data = data.where(data >= 5)
        vmin, vmax = 0, 70
    elif param == "cape":
        data = data.where(data >= 50)
        vmin, vmax = 0, 4000
    elif param == "srh3":
        data = data.where(data >= 25)
        vmin, vmax = 0, 600

    run_dir = os.path.join(OUT_ROOT, model, run_id)
    os.makedirs(run_dir, exist_ok=True)

    for reg_name, extent in REGIONS.items():
        fig = plt.figure(figsize=(10, 6.5), dpi=120, facecolor="#14181f")
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.set_facecolor("#1e2530")

        ax.add_feature(cfeature.LAND, facecolor="#f4f6f8", zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor="#d9e6f2", zorder=0)
        ax.add_feature(cfeature.STATES, linewidth=0.8, edgecolor="#333333", zorder=3)
        ax.add_feature(cfeature.BORDERS, linewidth=1.0, edgecolor="black", zorder=3)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=3)

        pcm = ax.pcolormesh(
            ds.longitude, ds.latitude, data,
            transform=ccrs.PlateCarree(), cmap=cmap,
            vmin=vmin, vmax=vmax, shading="auto", zorder=2
        )
        cbar = plt.colorbar(pcm, ax=ax, shrink=0.78, pad=0.02, label=label)
        cbar.ax.yaxis.label.set_color("#e6edf3")
        cbar.ax.tick_params(colors="#e6edf3")

        valid_utc = run_time + timedelta(hours=fxx)
        valid_cst = valid_utc.astimezone(CST)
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
    m = job["model"]
    p = job["param"]
    kwargs = {"model": m, "product": job["product"]}
    if "member" in job:
        kwargs["member"] = job["member"]

    for fxx in job["hours"]:
        try:
            H = Herbie(run_str, fxx=fxx, **kwargs)
            ds = H.xarray(job["search"])
            plot_all_regions(ds, m, p, fxx, job["title"], job["cmap"])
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
