"""
Deep look at one star: every TESS light curve of it, plotted sector by sector,
the candidate dip zoomed, and pixel images around the dip.

Usage: python inspect_star.py TIC_ID T0 [DURATION_H] [SECTOR]
Writes inspect/TIC<id>/...
"""
import sys
import warnings
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")
logging.getLogger("lightkurve").setLevel(logging.ERROR)


def main():
    import lightkurve as lk
    from dips import analyse
    tic = int(sys.argv[1]); t0 = float(sys.argv[2])
    dur_h = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
    sector = int(sys.argv[4]) if len(sys.argv) > 4 else None
    out = Path(f"inspect/TIC{tic}"); out.mkdir(parents=True, exist_ok=True)
    import time
    for attempt in range(5):
        try:
            sr = lk.search_lightcurve(f"TIC {tic}")
            break
        except Exception:
            if attempt == 4:
                raise
            time.sleep(90)
    lines = [f"TIC {tic}  candidate dip at {t0} ({dur_h} h)", "", str(sr), ""]
    seen = set()
    lcs = []
    for i in range(len(sr)):
        m = str(sr.table["mission"][i]); a = str(sr.table["author"][i])
        if (m, a) in seen:
            continue
        seen.add((m, a))
        try:
            lc = sr[i].download()
            if lc is None:
                continue
            lc = lc.remove_nans().normalize()
            lc = lc[np.isfinite(np.asarray(lc.flux.value, float))]
            lcs.append((m, a, lc))
        except Exception as e:
            lines.append(f"{m} {a}: download failed {e}")
    n = len(lcs)
    fig, axes = plt.subplots(max(n, 1), 1, figsize=(13, 2.4 * max(n, 1)), squeeze=False)
    for ax, (m, a, lc) in zip(axes[:, 0], lcs):
        try:
            s, x = analyse(lc)
        except Exception as e:
            lines.append(f"{m} {a}: analysis failed {e}")
            continue
        tb, fb = x["binned"]
        ax.plot(x["t"], x["flat"], ".", ms=0.6, color="0.7")
        ax.plot(tb, fb, ".", ms=2, color="k")
        for e in x["events"]:
            ax.axvline(e["t0"], color="C0" if e["near_edge"] else "C3", alpha=0.4, lw=2)
        if lc.time.value.min() - 1 < t0 < lc.time.value.max() + 1:
            ax.axvline(t0, color="C2", lw=1, ls="--")
        ax.set_title(f"{m}  {a}", fontsize=8, loc="left")
        ax.set_ylim(np.nanpercentile(fb, 0.2) - 0.01, np.nanpercentile(fb, 99.8) + 0.01)
        evs = [(round(e["t0"], 3), round(e["snr"], 1), round(e["depth"] * 1e3, 2), e["duration_h"], e["near_edge"]) for e in x["events"]]
        lines.append(f"{m} {a}: span {lc.time.value.min():.2f}-{lc.time.value.max():.2f}, "
                     f"noise {s.get('noise_ppm_30min', 0):.0f} ppm/30min, dips (t0, snr, ppt, h, near_edge): {evs}")
    fig.tight_layout(); fig.savefig(out / "all_sectors.png", dpi=80); plt.close(fig)

    # pixel view of the dip
    try:
        from vet import get_pixels, difference_image, dip_location, difference_significance
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        tpf, kind = get_pixels(lk, tic, sector)
        diff, ref = difference_image(tpf, t0, dur_h / 24)
        sig = difference_significance(tpf, t0, dur_h / 24, diff)
        dx, dy = dip_location(diff)
        tx, ty = tpf.wcs.world_to_pixel(SkyCoord(tpf.ra * u.deg, tpf.dec * u.deg))
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
        ax[0].imshow(ref, origin="lower"); ax[0].set_title("normal")
        ax[1].imshow(diff, origin="lower"); ax[1].set_title(f"light lost in dip ({sig:.1f} sigma)")
        for a_ in ax:
            a_.plot(tx, ty, "r+", ms=16, mew=2)
        ax[1].plot(dx, dy, "wx", ms=12, mew=2)
        fig.savefig(out / "pixels.png", dpi=90); plt.close(fig)
        lines.append(f"pixels ({kind}): lost-light signal {sig:.1f} sigma, offset from target {np.hypot(dx-tx, dy-ty):.2f} px")
        # per-aperture light curve around the dip, to see the dip in raw pixels
        lc_p = tpf.to_lightcurve(aperture_mask=tpf.pipeline_mask if kind == "pixel file" else "threshold").remove_nans().normalize()
        m_ = np.abs(lc_p.time.value - t0) < 1.0
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.plot(lc_p.time.value[m_], lc_p.flux.value[m_], ".", ms=2)
        ax.axvline(t0, color="C3", alpha=0.3, lw=6); ax.set_title("raw aperture flux around the dip")
        fig.savefig(out / "aperture_zoom.png", dpi=90); plt.close(fig)
    except Exception as e:
        lines.append(f"pixel step failed: {e}")
    (out / "report.txt").write_text("\n".join(lines))
    (out / "report.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        tic = sys.argv[1] if len(sys.argv) > 1 else "unknown"
        out = Path(f"inspect/TIC{tic}"); out.mkdir(parents=True, exist_ok=True)
        (out / "error.txt").write_text(traceback.format_exc())
        print(traceback.format_exc())
        sys.exit(1)
