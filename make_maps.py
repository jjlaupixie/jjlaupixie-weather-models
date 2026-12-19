import os
from datetime import datetime, timedelta, timezone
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

OUT_DIR = "docs/images"
os.makedirs(OUT_DIR, exist_ok=True)

# Fixed CST offset (UTC-6)
CST = timezone(timedelta(hours=-6))

# Pick the most recent 00/06/12/18Z cycle (shifted back 2 hrs so data is posted)
now = datetime.now(timezone.utc) - timedelta(hours=2)
run_hour = (now.hour // 6) * 6
run_time = now.replace(hour=run_hour, minute=0, second=0, microsecond=0)
run_str = run_time.strftime("%Y-%m-%d %H:00")

# Configure what to pull (add/adjust hours & products anytime)
JOBS = [
    {"model": "hrrr", "product": "sfc",        "param": "t2m",  "search": "TMP:2 m above ground",         "hours": [0, 3, 6, 12], "cmap": "RdYlBu_r", "title": "2m Temp (°F)"},
    {"model": "hrrr", "product": "sfc",        "param": "refc", "search": "REFC:entire atmosphere",       "hours": [0, 3, 6, 12], "cmap": "NWSRef",   "title": "Sim. Radar (dBZ)"},
    {"model": "rrfs", "product": "prslev",     "param": "t2m",  "search": "TMP:2 m above ground",         "hours": [6, 12, 24],   "cmap": "RdYlBu_r", "title": "2m Temp (°F)"},
    {"model": "nbm",  "product": "co",         "param": "t2m",  "search": ":TMP:2 m above ground:.*fcst$", "hours": [6, 12, 24],  "cmap": "RdYlBu_r", "title": "2m Temp (°F)"},
    {"model": "gfs",  "product": "pgrb2.0p25", "param": "t2m",  "search": "TMP:2 m above ground",         "hours": [6, 12, 24],   "cmap": "RdYlBu_r", "title": "2m Temp (°F)"},
]

def plot_all_regions(ds, model, param, fxx, title, cmap):
    var = list(ds.data_vars)[0]
    data = ds[var]
    # Convert Kelvin to Fahrenheit for temperature fields
    if param == "t2m":
        data = (data - 273.15) * 9 / 5 + 32

    for reg_name, extent in REGIONS.items():
        fig = plt.figure(figsize=(10, 6.5), dpi=120)
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.set_extent(extent, crs=ccrs.PlateCarree())

        ax.add_feature(cfeature.STATES, linewidth=0.8, edgecolor="#333333")
        ax.add_feature(cfeature.BORDERS, linewidth=1.0, edgecolor="black")
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8)

        # Mask out clear air on radar and lock colorbar ranges
        if param == "refc":
            plot_data = data.where(data >= 5)
            use_cmap = "turbo"
            vmin, vmax = 0, 70
        elif param == "t2m":
            plot_data = data
            use_cmap = cmap
            vmin, vmax = 0, 80
        else:
            plot_data = data
            use_cmap = cmap
            vmin, vmax = None, None

        pcm = ax.pcolormesh(
            ds.longitude, ds.latitude, plot_data,
            transform=ccrs.PlateCarree(), cmap=use_cmap,
            vmin=vmin, vmax=vmax, shading="auto"
        )
        plt.colorbar(pcm, ax=ax, shrink=0.78, pad=0.02, label=title)

        valid_utc = run_time + timedelta(hours=fxx)
        valid_cst = valid_utc.astimezone(CST)
        ax.set_title(
            f"{model.upper()} | {title} | Init: {run_time:%m/%d %HZ} | F{fxx:03d}\n"
            f"Valid: {valid_cst:%a %m/%d %I:%M %p} CST ({valid_utc:%HZ})",
            fontsize=11, fontweight="bold",
        )

        out_path = os.path.join(OUT_DIR, f"{model}_{param}_{reg_name}_f{fxx:03d}.png")
        plt.savefig(out_path, bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)

for job in JOBS:
    for fxx in job["hours"]:
        try:
            H = Herbie(run_str, model=job["model"], product=job["product"], fxx=fxx)
            ds = H.xarray(job["search"])
            plot_all_regions(ds, job["model"], job["param"], fxx, job["title"], job["cmap"])
        except Exception as e:
            print(f"Skipped {job['model']} {job['param']} F{fxx:03d}: {e}")
