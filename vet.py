"""
Step 5: vet the stars you marked "keep" in the triage gallery.

The most common false alarm is a dip that really happens on a NEIGHBOURING
star (TESS pixels are 21 arcsec wide, so several stars share them). Two checks:

  1. Difference image: average pixels during the dip minus pixels around it.
     If the dark spot sits on your target, good. If it sits off to one side,
     the dip is on a neighbour.
  2. Gaia neighbours: lists nearby stars bright enough to fake the dip.
     If a neighbour would need to dim by more than 100% to cause it, it can't
     be the culprit.

Usage:
    python vet.py results/s0060 verdicts.csv
"""
import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def difference_image(tpf, t0, dur_d):
    t = tpf.time.value
    flux = tpf.flux.value
    ok = (np.asarray(tpf.quality) == 0) & np.isfinite(flux).any(axis=(1, 2))
    inn = ok & (np.abs(t - t0) < dur_d / 2)
    out = ok & (np.abs(t - t0) > dur_d) & (np.abs(t - t0) < 3 * dur_d)
    if inn.sum() < 3 or out.sum() < 6:
        return None, None
    diff = np.nanmean(flux[out], 0) - np.nanmean(flux[inn], 0)   # bright = lost light
    ref = np.nanmean(flux[out], 0)
    return diff, ref


def difference_significance(tpf, t0, dur_d, diff):
    """How clearly the lost light stands out: peak of diff / its per-pixel noise.
    Below ~5, the location of the dip in the pixels is not trustworthy."""
    t = tpf.time.value
    flux = tpf.flux.value
    ok = (np.asarray(tpf.quality) == 0) & np.isfinite(flux).any(axis=(1, 2))
    inn = ok & (np.abs(t - t0) < dur_d / 2)
    out = ok & (np.abs(t - t0) > dur_d) & (np.abs(t - t0) < 3 * dur_d)
    sd = np.nanstd(flux[out], 0)
    err = sd * np.sqrt(1 / max(inn.sum(), 1) + 1 / max(out.sum(), 1))
    # total lost light in a 3x3 box around the brightest lost-light pixel, over its noise
    img = np.nan_to_num(diff)
    py, px = np.unravel_index(np.argmax(img), img.shape)
    sl = (slice(max(0, py - 1), py + 2), slice(max(0, px - 1), px + 2))
    noise = np.sqrt(np.nansum(err[sl] ** 2))
    return float(np.nansum(img[sl]) / noise) if noise > 0 else 0.0


def centroid(img):
    img = np.clip(np.nan_to_num(img), 0, None)
    y, x = np.indices(img.shape)
    s = img.sum()
    return (np.nan, np.nan) if s == 0 else ((x * img).sum() / s, (y * img).sum() / s)


def gaia_vizier(ra, dec, radius_arcsec):
    """Gaia DR3 from the VizieR mirrors (used when the ESA Gaia archive is down).
    Returns archive-style column names."""
    import numpy as np
    from astroquery.vizier import Vizier
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    c = SkyCoord(ra * u.deg, dec * u.deg)
    cols = ["Source", "RA_ICRS", "DE_ICRS", "Gmag", "RUWE", "epsi", "sepsi", "IPDfmp", "IPDgofha", "Dup"]
    last = None
    for server in ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu", "vizier.iucaa.in"]:
        try:
            v = Vizier(columns=cols, row_limit=500)
            v.VIZIER_SERVER = server
            res = v.query_region(c, radius=radius_arcsec * u.arcsec, catalog="I/355/gaiadr3")
            if not len(res):
                return None
            t = res[0].to_pandas()
            t = t.rename(columns={"Source": "source_id", "RA_ICRS": "ra", "DE_ICRS": "dec", "Gmag": "phot_g_mean_mag",
                                  "RUWE": "ruwe", "epsi": "astrometric_excess_noise",
                                  "sepsi": "astrometric_excess_noise_sig", "IPDfmp": "ipd_frac_multi_peak",
                                  "IPDgofha": "ipd_gof_harmonic_amplitude", "Dup": "duplicated_source"})
            t["dist_arcsec"] = np.hypot((t.ra - ra) * np.cos(np.radians(dec)), t.dec - dec) * 3600
            return t.sort_values("dist_arcsec").reset_index(drop=True)
        except Exception as e:
            last = e
    raise RuntimeError(f"VizieR Gaia mirrors failed: {last}")


def gaia_neighbours(ra, dec, radius_arcsec=126):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    try:
        from astroquery.gaia import Gaia
        Gaia.ROW_LIMIT = 200
        c = SkyCoord(ra * u.deg, dec * u.deg)
        job = Gaia.cone_search_async(c, radius=u.Quantity(radius_arcsec, u.arcsec))
        tab = job.get_results().to_pandas()
        tab.columns = [x.lower() for x in tab.columns]
        tab = tab.sort_values("dist")
        return tab[["source_id", "ra", "dec", "phot_g_mean_mag", "dist"]].assign(dist_arcsec=lambda d: d.dist * 3600)
    except Exception:
        # ESA archive down: fall back to the VizieR copy of Gaia DR3
        t = gaia_vizier(ra, dec, radius_arcsec)
        return t[["source_id", "ra", "dec", "phot_g_mean_mag", "dist_arcsec"]]


def get_pixels(lk, tic, sector):
    """Official pixel file if one exists, else a cutout from the full-frame images."""
    sr = lk.search_targetpixelfile(f"TIC {tic}", sector=sector)
    if len(sr):
        tpf = sr[0].download()
        if tpf is not None:
            return tpf, "pixel file"
    sr = lk.search_tesscut(f"TIC {tic}", sector=sector)
    if len(sr):
        tpf = sr[0].download(cutout_size=11)
        if tpf is not None:
            return tpf, "full-frame cutout"
    return None, None


def dip_location(diff):
    """Centroid of the lost light, measured in a 5x5 box around its brightest pixel."""
    img = np.nan_to_num(diff)
    py, px = np.unravel_index(np.argmax(img), img.shape)
    y0, x0 = max(0, py - 2), max(0, px - 2)
    box = np.clip(img[y0:py + 3, x0:px + 3], 0, None)
    y, x = np.indices(box.shape)
    s = box.sum()
    return (np.nan, np.nan) if s == 0 else (x0 + (x * box).sum() / s, y0 + (y * box).sum() / s)


def main():
    import lightkurve as lk
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("verdicts", help="CSV exported from triage.html")
    ap.add_argument("--include-maybe", action="store_true")
    a = ap.parse_args()

    res = Path(a.results)
    cand = pd.read_csv(res / "candidates.csv")
    v = pd.read_csv(a.verdicts)
    keep = {"keep", "maybe"} if a.include_maybe else {"keep"}
    tics = set(v[v.verdict.isin(keep)].tic)
    todo = cand[cand.tic.isin(tics)]
    outdir = res / "vetting"
    outdir.mkdir(exist_ok=True)
    report = []

    for _, r in todo.iterrows():
        tic, sec = int(r.tic), int(r.sector)
        t0, dur = r.top_t0, r.top_duration_h / 24
        row = dict(tic=tic, sector=sec, category=r.category, depth_ppt=r.top_depth * 1e3,
                   duration_h=r.top_duration_h, t0=t0)
        nb = None
        try:
            nb = gaia_neighbours(r.ra, r.dec)
            target = nb.iloc[0]
            others = nb.iloc[1:]
            # depth a neighbour would need: depth * (F_target + F_nb) / F_nb
            ratio = 10 ** (-0.4 * (others.phot_g_mean_mag - target.phot_g_mean_mag))
            needed = r.top_depth * (1 + ratio) / ratio
            culprits = others[needed < 1.0].assign(needed_dip=needed[needed < 1.0])
            row["possible_culprit_stars"] = len(culprits)
            row["nearest_culprit_arcsec"] = float(culprits.dist_arcsec.min()) if len(culprits) else None
            for _, cst in culprits.head(5).iterrows():
                print(f"  possible culprit: Gaia {int(cst.source_id)}  G={cst.phot_g_mean_mag:.2f} "
                      f"(target G={target.phot_g_mean_mag:.2f})  {cst.dist_arcsec:.1f} arcsec away, "
                      f"would need to dim by {cst.needed_dip*100:.1f}%")
        except Exception as e:
            row["gaia_error"] = str(e)[:120]
        try:
            from astropy.coordinates import SkyCoord
            import astropy.units as u
            tpf, kind = get_pixels(lk, tic, sec)
            if tpf is None:
                raise RuntimeError("no pixel data found for this sector")
            row["pixel_source"] = kind
            diff, ref = difference_image(tpf, t0, dur)
            if diff is None:
                raise RuntimeError("not enough frames in/around the dip")
            dx, dy = dip_location(diff)
            tx, ty = tpf.wcs.world_to_pixel(SkyCoord(r.ra * u.deg, r.dec * u.deg))
            row["dip_offset_from_target_px"] = float(np.hypot(dx - tx, dy - ty))
            fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
            ax[0].imshow(ref, origin="lower"); ax[0].set_title("normal image")
            ax[1].imshow(diff, origin="lower"); ax[1].set_title("where light was lost during the dip")
            for x in ax:
                x.plot(tx, ty, "r+", ms=16, mew=2, label="target")
            ax[1].plot(dx, dy, "wx", ms=12, mew=2, label="dip centre")
            if nb is not None and len(culprits):
                cx, cy = tpf.wcs.world_to_pixel(SkyCoord(culprits.ra.values * u.deg, culprits.dec.values * u.deg))
                cx, cy = np.atleast_1d(cx), np.atleast_1d(cy)
                for x in ax:
                    x.plot(cx, cy, "o", mfc="none", mec="orange", ms=14, mew=2, label="possible culprit")
                d_c = np.hypot(dx - cx, dy - cy)
                row["dip_offset_from_nearest_culprit_px"] = float(d_c.min())
            ax[1].legend(loc="upper right", fontsize=8)
            fig.suptitle(f"TIC {tic} sector {sec} ({kind})")
            fig.savefig(outdir / f"TIC{tic}_diffimage.png", dpi=110)
            plt.close(fig)
        except Exception as e:
            row["tpf_error"] = str(e)[:120]
        report.append(row)
        print(row)

    pd.DataFrame(report).to_csv(outdir / "vetting_report.csv", index=False)
    print(f"Report -> {outdir/'vetting_report.csv'}")
    print("Pictures -> " + str(outdir) + "/TIC*_diffimage.png")
    print("Good sign: dip_offset_from_target_px is small and clearly smaller than dip_offset_from_nearest_culprit_px.")


if __name__ == "__main__":
    main()
