"""
Deep vetting for one candidate: the checks a professional vetter runs before
taking a transit candidate seriously.

  1. Every predicted transit: is there data, and what depth was measured?
  2. Fold: one consistent shape? Odd vs even depth? Any dip at half-phase
     (secondary eclipse / half-period alias)? Any other dips at other phases?
  3. Shape: trapezoid fit -> U (planet-like) or V (grazing, binary-like).
  4. Star density: is the dip length physically sensible for this star and period?
  5. Pixels: for EVERY transit with pixel data, where did the light go?
  6. Gaia: neighbours bright enough to fake the dip, plus the target's own
     binary indicators (RUWE, non-single-star flag, variability class).
  7. Pulsation: periodogram of the raw light curve.

Usage: python deep_vet.py TIC T0 DURATION_H [PERIOD]
Writes inspect/deepvet_TIC<id>/report.txt and plots.
"""
import logging
import sys
import time
import traceback
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")
logging.getLogger("lightkurve").setLevel(logging.ERROR)

G = 6.674e-11
RSUN = 6.957e8
MSUN = 1.989e30
RJUP_PER_RSUN = 9.73


def retry(fn, tries=5, wait=60):
    for i in range(tries):
        try:
            return fn()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(wait)


def load_all(lk, tic):
    """One light curve per sector: SPOC 2-min first, then TESS-SPOC, then QLP."""
    sr = retry(lambda: lk.search_lightcurve(f"TIC {tic}"))
    tab = sr.table
    chosen = {}
    rank = {"SPOC": 0, "TESS-SPOC": 1, "QLP": 2}
    for i in range(len(sr)):
        a = str(tab["author"][i])
        if a not in rank:
            continue
        try:
            sec = int(str(tab["mission"][i]).split()[-1])
        except ValueError:
            continue
        if sec not in chosen or rank[a] < rank[chosen[sec][1]]:
            chosen[sec] = (i, a)
    out = []
    for sec, (i, a) in sorted(chosen.items()):
        try:
            lc = retry(lambda: sr[i].download(), tries=3, wait=30)
            if lc is None:
                continue
            lc = lc.remove_nans().normalize()
            t = np.asarray(lc.time.value, float)
            f = np.ma.filled(lc.flux.value, np.nan).astype(float)
            ok = np.isfinite(t) & np.isfinite(f)
            out.append(dict(sector=sec, author=a, t=t[ok], f=f[ok], meta=lc.meta))
        except Exception as e:
            print(f"sector {sec} {a}: {e}")
    return out


def detrend(t, f, mask=None, window=1.0):
    from wotan import flatten
    ff = f.copy()
    if mask is not None:
        ff[mask] = np.nan
    tr = flatten(t, ff, method="biweight", window_length=window, break_tolerance=0.5,
                 edge_cutoff=0, return_trend=True)[1]
    # fill trend through the masked points by interpolation
    good = np.isfinite(tr)
    if good.sum() > 10:
        tr = np.interp(t, t[good], tr[good])
    return f / tr


def box_depth(t, f, center, dur_d):
    inn = np.abs(t - center) < dur_d / 2 * 0.8
    oot = (np.abs(t - center) > dur_d * 0.75) & (np.abs(t - center) < dur_d * 3)
    if inn.sum() < 3 or oot.sum() < 10:
        return np.nan, np.nan, int(inn.sum())
    d = np.median(f[oot]) - np.mean(f[inn])
    err = np.std(f[oot]) / np.sqrt(inn.sum())
    return d, err, int(inn.sum())


def trapezoid(x, depth, t14, ratio):
    """x in hours from centre; ratio = flat-bottom / total duration."""
    t23 = t14 * ratio
    y = np.zeros_like(x)
    ax = np.abs(x)
    y[ax <= t23 / 2] = depth
    ramp = (ax > t23 / 2) & (ax < t14 / 2)
    if t14 > t23:
        y[ramp] = depth * (t14 / 2 - ax[ramp]) / ((t14 - t23) / 2)
    return 1 - y


def fit_shape(xh, f):
    from scipy.optimize import minimize
    def cost(p):
        d, t14, r = p
        if not (0 < d < 0.5 and 0.3 < t14 < 30 and 0 <= r <= 1):
            return 1e9
        return np.nansum((f - trapezoid(xh, d, t14, r)) ** 2)
    best = None
    for d0 in (0.001, 0.005, 0.02):
        for t0 in (2, 4, 8):
            for r0 in (0.1, 0.6):
                res = minimize(cost, [d0, t0, r0], method="Nelder-Mead",
                               options=dict(maxiter=4000, xatol=1e-6, fatol=1e-12))
                if best is None or res.fun < best.fun:
                    best = res
    return best.x


def gaia_checks(ra, dec, depth, lines):
    from astroquery.gaia import Gaia
    r = 126 / 3600
    q = f"""SELECT source_id, ra, dec, phot_g_mean_mag, ruwe, non_single_star, phot_variable_flag,
            astrometric_excess_noise, astrometric_excess_noise_sig, ipd_frac_multi_peak,
            ipd_gof_harmonic_amplitude, ipd_frac_odd_win, duplicated_source,
            DISTANCE(POINT(ra, dec), POINT({ra}, {dec})) * 3600 AS sep
            FROM gaiadr3.gaia_source
            WHERE 1 = CONTAINS(POINT(ra, dec), CIRCLE({ra}, {dec}, {r}))
            ORDER BY phot_g_mean_mag"""
    tab = retry(lambda: Gaia.launch_job(q).get_results().to_pandas(), tries=3, wait=30)
    tab.columns = [c.lower() for c in tab.columns]
    tgt = tab.sort_values("sep").iloc[0]
    lines.append(f"Target Gaia DR3 {int(tgt.source_id)}: G={tgt.phot_g_mean_mag:.2f}, RUWE={tgt.ruwe:.2f} "
                 f"(above 1.4 hints at an unseen companion), non_single_star={tgt.non_single_star}, "
                 f"variable_flag={tgt.phot_variable_flag}")
    lines.append(f"  close-companion signs: astrometric_excess_noise={tgt.astrometric_excess_noise:.3f} mas "
                 f"(sig {tgt.astrometric_excess_noise_sig:.1f}; above 2 is significant), "
                 f"ipd_frac_multi_peak={tgt.ipd_frac_multi_peak}% (above ~2% = Gaia often saw two peaks), "
                 f"ipd_gof_harmonic_amplitude={tgt.ipd_gof_harmonic_amplitude:.3f} (above ~0.1 = elongated image), "
                 f"duplicated_source={tgt.duplicated_source}")
    flags = []
    if not np.isfinite(tgt.ruwe):
        flags.append("no RUWE (Gaia could not fit a single-star solution)")
    elif tgt.ruwe > 1.4:
        flags.append("RUWE above 1.4")
    if tgt.astrometric_excess_noise_sig > 2:
        flags.append("significant astrometric excess noise")
    if tgt.ipd_frac_multi_peak > 2:
        flags.append("double image in Gaia scans")
    if tgt.ipd_gof_harmonic_amplitude > 0.1:
        flags.append("elongated Gaia image")
    if tgt.duplicated_source:
        flags.append("duplicated source")
    lines.append("  VERDICT: " + ("CLOSE COMPANION LIKELY: " + "; ".join(flags) if flags
                                  else "no sign of a close companion in Gaia"))
    for table in ("gaiadr3.vari_classifier_result", "gaiadr3.vari_eclipsing_binary"):
        try:
            res = Gaia.launch_job(f"SELECT * FROM {table} WHERE source_id = {int(tgt.source_id)}").get_results()
            lines.append(f"  {table}: {'NOT LISTED' if len(res) == 0 else dict(zip(res.colnames, list(res[0])))}")
        except Exception as e:
            lines.append(f"  {table}: query failed {e}")
    others = tab[tab.source_id != tgt.source_id].copy()
    ratio = 10 ** (-0.4 * (others.phot_g_mean_mag - tgt.phot_g_mean_mag))
    others["needed_eclipse_pct"] = depth * (1 + ratio) / ratio * 100
    cul = others[others.needed_eclipse_pct < 100].sort_values("sep")
    lines.append(f"Neighbours within 126\" (6 TESS pixels): {len(others)}; bright enough to fake the dip: {len(cul)}")
    for _, c in cul.head(12).iterrows():
        lines.append(f"  Gaia {int(c.source_id)}  G={c.phot_g_mean_mag:.2f}  {c.sep:5.1f}\" away "
                     f"({c.sep / 21:.2f} px)  would need a {c.needed_eclipse_pct:.1f}% eclipse")
    return tgt, cul


def main():
    import lightkurve as lk
    from scipy.signal import lombscargle
    tic = int(sys.argv[1]); t0 = float(sys.argv[2]); dur_h = float(sys.argv[3])
    P = float(sys.argv[4]) if len(sys.argv) > 4 and float(sys.argv[4]) > 0 else None
    dur_d = dur_h / 24
    out = Path(f"inspect/deepvet_TIC{tic}"); out.mkdir(parents=True, exist_ok=True)
    L = [f"DEEP VET  TIC {tic}  T0={t0}  duration={dur_h} h  period={P}", ""]

    lcs = load_all(lk, tic)
    L.append(f"Light curves: " + ", ".join(f"s{x['sector']} {x['author']}" for x in lcs))
    meta = next((x["meta"] for x in lcs if x["author"] == "SPOC"), lcs[0]["meta"] if lcs else {})
    R = meta.get("RADIUS"); logg = meta.get("LOGG"); teff = meta.get("TEFF")
    ra, dec = meta.get("RA_OBJ"), meta.get("DEC_OBJ")
    L.append(f"Star: Teff={teff} K, R={R} Rsun, logg={logg}, RA={ra}, Dec={dec}")

    # predicted transit times inside the data
    def preds(t):
        if P is None:
            return [t0] if t.min() - 1 < t0 < t.max() + 1 else []
        n0 = int(np.floor((t.min() - t0) / P)) - 1
        n1 = int(np.ceil((t.max() - t0) / P)) + 1
        return [t0 + n * P for n in range(n0, n1 + 1) if t.min() - dur_d < t0 + n * P < t.max() + dur_d]

    # 1. per-transit table + detrend with transits masked
    T_all, F_all, S_all = [], [], []
    L += ["", "1. EVERY PREDICTED TRANSIT", "   sector author   time        in-pts  depth(ppm)  +/-   sigma"]
    for x in lcs:
        t, f = x["t"], x["f"]
        mask = np.zeros(len(t), bool)
        if P is not None:
            ph = ((t - t0) / P + 0.5) % 1 - 0.5
            mask = np.abs(ph * P) < dur_d
        else:
            mask = np.abs(t - t0) < dur_d
        try:
            fl = detrend(t, f, mask)
        except Exception as e:
            L.append(f"   s{x['sector']} detrend failed {e}"); continue
        x["fl"] = fl
        T_all.append(t); F_all.append(fl); S_all.append(np.full(len(t), x["sector"]))
        for tc in preds(t):
            d, e, n = box_depth(t, fl, tc, dur_d)
            tag = "NO DATA (gap)" if n < 3 else f"{d*1e6:8.0f}  {e*1e6:6.0f}  {d/e:5.1f}"
            L.append(f"   s{x['sector']:<4} {x['author']:<9} {tc:10.3f}  {n:5d}   {tag}")
    if not T_all:
        raise RuntimeError("no usable light curves")
    t = np.concatenate(T_all); f = np.concatenate(F_all); s = np.concatenate(S_all)

    # 2. fold
    if P is not None:
        ph = ((t - t0) / P + 0.25) % 1 - 0.25           # transit at 0, half-phase at 0.5
        xh = ph * P * 24
        win = np.abs(xh) < 3 * dur_h
        d_prim, e_prim, _ = box_depth(xh / 24, f, 0, dur_d)
        d_sec, e_sec, _ = box_depth(((t - t0) / P % 1 - 0.5) * P, f, 0, dur_d)
        cyc = np.round((t - t0) / P).astype(int)
        d_odd, e_odd, _ = box_depth(np.where(cyc % 2 == 1, xh / 24, 99), f, 0, dur_d)
        d_even, e_even, _ = box_depth(np.where(cyc % 2 == 0, xh / 24, 99), f, 0, dur_d)
        L += ["", "2. FOLDED ON THE PERIOD",
              f"   primary depth {d_prim*1e6:.0f} +/- {e_prim*1e6:.0f} ppm ({d_prim/e_prim:.1f} sigma)",
              f"   dip at half-phase (secondary eclipse, or real period = P/2): {d_sec*1e6:.0f} +/- {e_sec*1e6:.0f} ppm ({d_sec/e_sec:.1f} sigma)",
              f"   odd transits {d_odd*1e6:.0f} +/- {e_odd*1e6:.0f}, even {d_even*1e6:.0f} +/- {e_even*1e6:.0f} ppm "
              f"(difference {abs(d_odd-d_even)/np.hypot(e_odd,e_even):.1f} sigma)"]
        # scan all phases for other dips
        grid = np.arange(0.02, 0.98, 0.005)
        ph1 = (t - t0) / P % 1
        scan = []
        edge = 2.5 * dur_d / P                       # skip the transit itself and its wings
        for g in grid:
            if g < edge or g > 1 - edge:
                continue
            dd, ee, n = box_depth((ph1 - g) * P, f, 0, dur_d)
            if n >= 3 and ee > 0:
                scan.append((g, dd / ee))
        scan = np.array(scan)
        if len(scan):
            k = np.argmax(scan[:, 1])
            L.append(f"   strongest dip elsewhere in the orbit: phase {scan[k,0]:.3f} at {scan[k,1]:.1f} sigma")
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        for sec in np.unique(s):
            m = win & (s == sec)
            ax[0].plot(xh[m], f[m], ".", ms=1.5, alpha=0.5, label=f"s{sec}")
        b = np.linspace(-3 * dur_h, 3 * dur_h, 61)
        idx = np.digitize(xh[win], b)
        bm = [np.nanmean(f[win][idx == i]) if np.sum(idx == i) > 3 else np.nan for i in range(1, len(b))]
        ax[0].plot((b[1:] + b[:-1]) / 2, bm, "k-", lw=2)
        ax[0].set_title("all transits folded"); ax[0].set_xlabel("hours from mid-transit"); ax[0].legend(fontsize=6)
        xs = ((t - t0) / P % 1 - 0.5) * P * 24
        ws = np.abs(xs) < 3 * dur_h
        idx = np.digitize(xs[ws], b)
        bs = [np.nanmean(f[ws][idx == i]) if np.sum(idx == i) > 3 else np.nan for i in range(1, len(b))]
        ax[1].plot(xs[ws], f[ws], ".", ms=1, color="0.7"); ax[1].plot((b[1:] + b[:-1]) / 2, bs, "k-", lw=2)
        ax[1].set_ylim(ax[0].get_ylim()); ax[1].set_title("half an orbit later (secondary?)")
        if len(scan):
            ax[2].plot(scan[:, 0], scan[:, 1]); ax[2].axhline(3, ls="--", color="r")
            ax[2].set_title("dip significance at every phase"); ax[2].set_xlabel("phase")
        fig.tight_layout(); fig.savefig(out / "fold.png", dpi=90); plt.close(fig)
        fx, ff_ = xh[win], f[win]
    else:
        fx = (t - t0) * 24; m = np.abs(fx) < 3 * dur_h; fx, ff_ = fx[m], f[m]

    # 3. shape
    try:
        depth, t14, ratio = fit_shape(fx, ff_)
        L += ["", "3. SHAPE (trapezoid fit)",
              f"   depth {depth*1e6:.0f} ppm, total duration {t14:.2f} h, flat-bottom fraction {ratio:.2f} "
              f"({'V-shaped: grazing, common for eclipsing binaries' if ratio < 0.2 else 'U-shaped: planet-like'})"]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(fx, ff_, ".", ms=1.5, color="0.6")
        xx = np.linspace(fx.min(), fx.max(), 500); ax.plot(xx, trapezoid(xx, depth, t14, ratio), "r-")
        ax.set_title("shape fit"); fig.savefig(out / "shape.png", dpi=90); plt.close(fig)
    except Exception as e:
        depth, t14, ratio = np.nan, dur_h, np.nan
        L.append(f"3. shape fit failed {e}")

    # 4. density
    L += ["", "4. STAR DENSITY vs DIP LENGTH"]
    try:
        R_ = float(R); g = 10 ** float(logg) / 100 if logg else None
        if g:
            M = g * (R_ * RSUN) ** 2 / G / MSUN
            L.append(f"   star mass from logg and radius: {M:.2f} Msun")
        else:
            M = R_ ** 1.25 if R_ < 3 else None          # rough main-sequence guess
            L.append(f"   no logg in the file; rough main-sequence mass guess {M:.2f} Msun" if M else "   mass unknown")
        k = np.sqrt(max(depth, 1e-6))
        L.append(f"   radius ratio ~{k:.3f} -> object ~{k * R_ * RJUP_PER_RSUN:.2f} Jupiter widths (more if grazing)")
        if M:
            if P is not None:
                a = (G * M * MSUN * (P * 86400) ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
                tmax = P * 24 / np.pi * np.arcsin(min(1, (R_ * RSUN) * (1 + k) / a))
                L.append(f"   longest possible dip for this orbit (dead-centre crossing): {tmax:.1f} h; observed {t14:.1f} h")
                bb = np.sqrt(max(0, (1 + k) ** 2 - (t14 / tmax) ** 2 * (1 + k) ** 2))
                L.append(f"   implied impact parameter b ~ {bb:.2f} (above ~0.9 = grazing; grazing transits are V-shaped "
                         f"and the true object can be larger than it looks)")
            else:
                for Pt in (10, 20, 50, 100, 300):
                    a = (G * M * MSUN * (Pt * 86400) ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
                    tmax = Pt * 24 / np.pi * np.arcsin(min(1, (R_ * RSUN) * (1 + k) / a))
                    L.append(f"   if the orbit were {Pt:3d} days, a central dip would last {tmax:.1f} h")
                L.append(f"   observed {t14:.1f} h -> the orbit is at least the period whose central duration matches")
    except Exception as e:
        L.append(f"   failed: {e}")

    # 5. pixels at every transit
    L += ["", "5. PIXELS AT EVERY TRANSIT (where did the light go?)"]
    try:
        from vet import get_pixels, difference_image, dip_location, difference_significance
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        for x in lcs:
            pts = [tc for tc in preds(x["t"]) if box_depth(x["t"], x["fl"], tc, dur_d)[2] >= 3]
            if not pts:
                continue
            try:
                tpf, kind = retry(lambda: get_pixels(lk, tic, x["sector"]), tries=2, wait=30)
            except Exception as e:
                L.append(f"   s{x['sector']}: pixels unavailable ({e})"); continue
            if tpf is None:
                L.append(f"   s{x['sector']}: no pixel data"); continue
            tx, ty = tpf.wcs.world_to_pixel(SkyCoord(float(ra) * u.deg, float(dec) * u.deg))
            for tc in pts:
                diff, ref = difference_image(tpf, tc, dur_d)
                if diff is None:
                    L.append(f"   s{x['sector']} {tc:.3f}: not enough frames"); continue
                sig = difference_significance(tpf, tc, dur_d, diff)
                dx, dy = dip_location(diff)
                L.append(f"   s{x['sector']} {tc:.3f} ({kind}): lost light {sig:.1f} sigma, "
                         f"{np.hypot(dx - tx, dy - ty):.2f} px from target"
                         + ("" if sig >= 5 else "  (too faint to locate)"))
                fig, ax = plt.subplots(1, 2, figsize=(9, 4))
                ax[0].imshow(ref, origin="lower"); ax[1].imshow(diff, origin="lower")
                for a_ in ax:
                    a_.plot(tx, ty, "r+", ms=14, mew=2)
                ax[1].plot(dx, dy, "wx", ms=10, mew=2)
                ax[1].set_title(f"s{x['sector']} {tc:.2f}: {sig:.1f} sigma")
                fig.savefig(out / f"pixels_s{x['sector']}_{tc:.2f}.png", dpi=80); plt.close(fig)
    except Exception as e:
        L.append(f"   failed: {e}")

    # 6. Gaia
    L += ["", "6. GAIA: NEIGHBOURS AND THE TARGET'S OWN BINARY FLAGS"]
    try:
        gaia_checks(float(ra), float(dec), max(depth, 1e-5) if np.isfinite(depth) else 0.002, L)
    except Exception as e:
        L.append(f"   failed: {e}")

    # 7. pulsation
    L += ["", "7. PULSATION / ROTATION (periodogram of the raw light curve)"]
    try:
        x = next((x for x in lcs if x["author"] == "SPOC"), lcs[0])
        tt, yy = x["t"], x["f"] - np.nanmean(x["f"])
        if len(tt) > 6000:                              # thin out to keep memory small
            step = int(np.ceil(len(tt) / 6000))
            tt, yy = tt[::step], yy[::step]
        freqs = np.linspace(0.05, 60, 6000)           # cycles per day
        pw = lombscargle(tt, yy, 2 * np.pi * freqs, normalize=False)
        amp = np.sqrt(4 * pw / len(tt))
        top = np.argsort(amp)[::-1]
        picked = []
        for i in top:
            if all(abs(freqs[i] - freqs[j]) > 0.05 for j in picked):
                picked.append(i)
            if len(picked) == 5:
                break
        for i in picked:
            L.append(f"   {freqs[i]:7.3f} cycles/day  (period {24/freqs[i]:6.2f} h)  amplitude {amp[i]*1e6:7.0f} ppm")
        L.append("   (delta Scuti pulsation shows as peaks above ~5 cycles/day; compare amplitudes with the dip depth)")
        fig, ax = plt.subplots(figsize=(9, 3)); ax.plot(freqs, amp * 1e6, lw=0.6)
        ax.set_xlabel("cycles per day"); ax.set_ylabel("amplitude (ppm)")
        fig.savefig(out / "periodogram.png", dpi=90); plt.close(fig)
    except Exception as e:
        L.append(f"   failed: {e}")

    (out / "report.txt").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tic = sys.argv[1] if len(sys.argv) > 1 else "x"
        o = Path(f"inspect/deepvet_TIC{tic}"); o.mkdir(parents=True, exist_ok=True)
        (o / "error.txt").write_text(traceback.format_exc())
        print(traceback.format_exc())
        sys.exit(1)
