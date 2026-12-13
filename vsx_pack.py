"""Build a VSX submission pack for one star: light curve plot, zooms, numbers, finding chart.

usage: python vsx_pack.py TIC SECTOR T1 [T2 ...]   (times in BTJD)
writes inspect/vsx_TIC<n>/
"""
import sys, os, json
import numpy as np
import matplotlib.pyplot as plt
import lightkurve as lk

tic, sector = int(sys.argv[1]), int(sys.argv[2])
times = [float(x) for x in sys.argv[3:]]
out = f"inspect/vsx_TIC{tic}"
os.makedirs(out, exist_ok=True)
info = {"tic": tic, "sector": sector}

# star catalogue info
try:
    from astroquery.mast import Catalogs
    row = Catalogs.query_object(f"TIC {tic}", radius=0.0003, catalog="TIC")[0]
    for k in ["ra", "dec", "Tmag", "e_Tmag", "TWOMASS", "GAIA", "Vmag", "Teff", "rad", "Jmag", "Kmag", "UCAC", "contratio"]:
        try:
            v = row[k]
            info[k] = None if np.ma.is_masked(v) else (v.item() if hasattr(v, "item") else v)
        except Exception:
            pass
except Exception as e:
    info["tic_error"] = str(e)[:200]

lc = None
for attempt in range(4):
    try:
        lc = lk.search_lightcurve(f"TIC {tic}", sector=sector, author="SPOC", exptime=120).download(
            flux_column="pdcsap_flux", quality_bitmask="default")
        break
    except Exception as e:
        info["download_error"] = str(e)[:200]
lc = lc.remove_nans().normalize()
t, f = lc.time.value, lc.flux.value

# 30-minute bins for display
edges = np.arange(t.min(), t.max() + 0.0209, 0.0208333)
idx = np.digitize(t, edges)
bt = np.array([t[idx == i].mean() for i in np.unique(idx) if (idx == i).sum() >= 5])
bf = np.array([np.median(f[idx == i]) for i in np.unique(idx) if (idx == i).sum() >= 5])

events = []
for t0 in times:
    win = np.abs(t - t0) < 0.6
    oot = win & (np.abs(t - t0) > 0.12)
    base = np.median(f[oot])
    # find minimum on a 20-min running median
    m = np.abs(t - t0) < 0.15
    tt, ff = t[m], f[m] / base
    sm = np.array([np.median(ff[np.abs(tt - x) < 0.007]) for x in tt])
    tmin = tt[np.argmin(sm)]
    inn = np.abs(t - tmin) < 0.02
    depth = 1 - np.median(f[inn]) / base
    err = np.std(f[oot] / base) / np.sqrt(inn.sum())
    events.append({"t_btjd": round(float(tmin), 4), "t_bjd": round(float(tmin) + 2457000, 4),
                   "depth_frac": round(float(depth), 5), "depth_err": round(float(err), 5),
                   "depth_mag": round(float(-2.5 * np.log10(1 - depth)), 4)})
info["events"] = events
info["noise_ppm_2min"] = round(float(np.std(f) * 1e6))

T = info.get("Tmag") or 0
fig = plt.figure(figsize=(10, 7.5))
ax = fig.add_subplot(2, 1, 1)
ax.plot(t + 2457000 - 2460000, f, ".", ms=1, color="0.75", label="2-min PDCSAP")
ax.plot(bt + 2457000 - 2460000, bf, ".", ms=3, color="k", label="30-min median")
for e in events:
    ax.axvline(e["t_bjd"] - 2460000, color="tab:red", lw=0.8, ls="--")
ax.set_xlabel("BJD_TDB - 2460000")
ax.set_ylabel("Relative flux")
ax.set_title(f"TIC {tic}  TESS Sector {sector} (SPOC 2-min PDCSAP, TESS passband)")
ax.set_ylim(np.percentile(f, 0.3) - 0.01, np.percentile(f, 99.7) + 0.005)
ax.legend(loc="lower right", fontsize=8)
for i, e in enumerate(events):
    a = fig.add_subplot(2, len(events), len(events) + i + 1)
    m = np.abs(t - e["t_btjd"]) < 0.4
    a.plot((t[m] - e["t_btjd"]) * 24, f[m], ".", ms=2, color="0.6")
    mb = np.abs(bt - e["t_btjd"]) < 0.4
    a.plot((bt[mb] - e["t_btjd"]) * 24, bf[mb], "o", ms=3, color="k")
    a.set_xlabel(f"Hours from BJD {e['t_bjd']:.4f}")
    a.set_ylabel("Relative flux")
    a.set_title(f"Eclipse {i+1}: depth {e['depth_frac']*100:.2f}% ({e['depth_mag']:.3f} mag)")
fig.tight_layout()
fig.savefig(f"{out}/lightcurve.png", dpi=150)

# magnitude-scale version (VSX likes magnitudes)
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(bt + 2457000 - 2460000, T - 2.5 * np.log10(bf), ".", ms=3, color="k")
ax.invert_yaxis()
ax.set_xlabel("BJD_TDB - 2460000")
ax.set_ylabel("TESS magnitude (zero point = TIC Tmag)")
ax.set_title(f"TIC {tic}  Sector {sector}, 30-min bins")
fig.tight_layout()
fig.savefig(f"{out}/lightcurve_mag.png", dpi=150)

# finding chart
try:
    from astroquery.skyview import SkyView
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    c = SkyCoord(info["ra"], info["dec"], unit="deg")
    im = SkyView.get_images(position=c, survey=["DSS2 Red"], radius=5 * u.arcmin, pixels=500)[0][0].data
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(im, cmap="gray_r", origin="lower",
              vmin=np.percentile(im, 5), vmax=np.percentile(im, 99.5), extent=[2.5, -2.5, -2.5, 2.5])
    ax.plot(0, 0, marker="o", mfc="none", mec="r", ms=14)
    ax.set_xlabel("RA offset (arcmin, E left)")
    ax.set_ylabel("Dec offset (arcmin)")
    ax.set_title(f"TIC {tic}  DSS2 Red, 5' field, N up E left")
    fig.tight_layout()
    fig.savefig(f"{out}/finding_chart.png", dpi=150)
except Exception as e:
    info["chart_error"] = str(e)[:200]

json.dump(info, open(f"{out}/info.json", "w"), indent=1, default=str)
print(json.dumps(info, indent=1, default=str))
