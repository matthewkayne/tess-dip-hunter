"""
Autopilot vetting: checks every new candidate with no manual sorting.

For each candidate that is not already known (TOI, CTOI, Variable Star Index):
  1. Basic sanity: strong enough, not at a data gap, not a spacecraft glitch that
     hit many stars at once, same depth in raw and processed brightness.
  2. Other sectors: downloads every other TESS observation of the star and looks
     for the same dip again. Repeats give a period; then checks for a second,
     smaller eclipse halfway round (sign of two stars) and for alternating depths.
  3. Neighbour check: where the light was lost (pixel images) and whether a
     nearby star is bright enough to fake it (Gaia).
  4. Verdict: STRONG / POSSIBLE / REJECTED, with reasons.

Writes results/<sector>/autovet/summary.csv, a plot per star, and status.txt.

Usage:  python autovet.py results/s0109 [--max 60]
"""
import argparse
import json
import signal
import logging
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.getLogger("lightkurve").setLevel(logging.ERROR)

R_SUN_IN_RJUP = 9.73


# ------------------------------------------------------------------ helpers
def glitch_times(all_stars):
    """Times when unrelated stars 'dipped' together far more often than chance
    allows: spacecraft events or scattered light, not the sky. Only stars bright
    enough to trust are counted, so faint-star noise doesn't flag everything."""
    st = all_stars.dropna(subset=["top_t0"])
    if "tmag" in st:
        st = st[st.tmag.isna() | (st.tmag <= 15)]
    t = np.sort(st["top_t0"].to_numpy())
    if len(t) < 10:
        return []
    span = max(t[-1] - t[0], 1.0)
    bad = []
    for width in (0.1, 0.5):
        mu = len(t) * width / span                    # dips expected by chance in one window
        need = max(4, mu + 5 * np.sqrt(mu))
        for x in t:
            if np.sum(np.abs(t - x) < width / 2) >= need and not any(abs(x - b) < width / 2 for b, _ in bad):
                bad.append((float(x), width))
    return sorted(bad)


def near_glitch(t0, bad):
    return any(abs(t0 - b) < w / 2 + 0.05 for b, w in bad)


def known_variable(ra, dec):
    """Name of a known variable star at this position (AAVSO Variable Star Index,
    via VizieR, trying two mirrors), or None. Raises if neither mirror answers."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from astroquery.vizier import Vizier
    last = None
    for server in ("vizier.cds.unistra.fr", "vizier.cfa.harvard.edu"):
        try:
            v = Vizier(columns=["Name", "Type"], row_limit=3)
            v.VIZIER_SERVER = server
            res = v.query_region(SkyCoord(ra * u.deg, dec * u.deg), radius=30 * u.arcsec,
                                 catalog="B/vsx/vsx")
            if len(res) and len(res[0]):
                return f"{res[0][0]['Name']} ({res[0][0]['Type']})"
            return None
        except Exception as e:
            last = e
    raise RuntimeError(f"Variable Star Index unreachable: {last}")


def retry(fn, tries=3, wait=20):
    """NASA's archive times out now and then: try again before giving up."""
    for i in range(tries):
        try:
            return fn()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(wait)


def raw_vs_processed(path, t0, dur_d):
    """Dip depth in processed (PDCSAP) and raw (SAP) light, plus the crowding factor.
    NASA's processing removes light from neighbours (CROWDSAP = share of light in the
    aperture that is the target's), which deepens dips in crowded fields; that is
    expected and not a disagreement. Also returns the distance to the nearest data gap."""
    from astropy.io import fits
    with fits.open(path) as h:
        d = h[1].data
        crowd = h[1].header.get("CROWDSAP") or 1.0
        t = d["TIME"]
        out = {}
        for col in ("PDCSAP_FLUX", "SAP_FLUX"):
            f = d[col]
            oot = (np.abs(t - t0) > 1.5 * dur_d) & (np.abs(t - t0) < 1.0)
            inn = np.abs(t - t0) < dur_d / 4
            base = np.nanmedian(f[oot])
            out[col] = (1 - np.nanmedian(f[inn]) / base) if base else np.nan
        good = t[np.isfinite(d["PDCSAP_FLUX"])]
        br = np.where(np.diff(good) > 0.25)[0]
        edges = np.r_[good[0], good[br], good[br + 1], good[-1]]
        gap_dist = float(np.min(np.abs(edges - t0)))
        # small holes (over ~45 min) also produce one-point fake dips at their edges
        sb = np.where(np.diff(good) > 0.03)[0]
        small = np.r_[good[sb], good[sb + 1]] if len(sb) else np.array([np.inf])
        small_dist = float(np.min(np.abs(small - t0)))
    return out["PDCSAP_FLUX"], out["SAP_FLUX"], float(crowd), gap_dist, small_dist


def other_sectors(lk, tic, this_sector):
    """Download all other light curves of the star (2-min first, then FFI products)."""
    sr = lk.search_lightcurve(f"TIC {tic}")
    if len(sr) == 0:
        return []
    tab = sr.table
    picked, have = [], set()
    for pref in ("SPOC", "TESS-SPOC", "QLP"):
        for i in range(len(sr)):
            m = str(tab["mission"][i])
            try:
                sec = int(m.split()[-1])
            except ValueError:
                continue
            if sec == this_sector or sec in have or str(tab["author"][i]) != pref:
                continue
            picked.append(i)
            have.add(sec)
    lcs = []
    for i in picked:
        try:
            lc = sr[i].download()
            if lc is not None:
                lcs.append(lc)
        except Exception:
            pass
    return lcs


def find_period(times, min_p=0.3):
    """Best period that lines up all dip times; returns (P, rms_minutes) or (None, None)."""
    t = np.sort(np.asarray(times))
    if len(t) < 2:
        return None, None
    best = (None, np.inf)
    span = t[-1] - t[0]
    cands = set()
    for i in range(len(t)):
        for j in range(i + 1, min(len(t), i + 4)):
            for k in range(1, 6):
                p = (t[j] - t[i]) / k
                if p >= min_p:
                    cands.add(round(p, 5))
    for p0 in cands:
        for p in p0 + np.linspace(-0.002, 0.002, 41) * max(1, p0 / 3):
            n = np.round((t - t[0]) / p)
            if len(set(n)) < len(t):
                continue
            c = np.polyfit(n, t, 1)
            rms = np.std(t - np.polyval(c, n))
            if rms < best[1]:
                best = (c[0], rms)
    if best[0] is None or best[1] * 1440 > 30 or best[0] > span + 1:
        return None, None
    return best[0], best[1] * 1440


def fold_checks(lcs, P, T0, dur_d):
    """Secondary eclipse depth (and its error) at phase 0.5, plus odd/even primary depths."""
    t = np.concatenate([np.ma.filled(np.asarray(lc.time.value, float), np.nan) for lc in lcs])
    f = np.concatenate([np.ma.filled(lc.flux.value, np.nan).astype(float) for lc in lcs])
    ok = np.isfinite(f)
    t, f = t[ok], f[ok]
    ph = ((t - T0) / P + 0.25) % 1 - 0.25
    cyc = np.round((t - T0) / P).astype(int)
    w = 0.5 * dur_d / P

    def depth(center, sel=None):
        m = np.abs(ph - center) < w
        o = (np.abs(ph - center) > 2 * w) & (np.abs(ph - center) < 6 * w)
        if sel is not None:
            m &= sel
            o &= sel
        if m.sum() < 5 or o.sum() < 10:
            return np.nan, np.nan
        return np.median(f[o]) - np.mean(f[m]), np.std(f[o]) / np.sqrt(m.sum())

    sec, sec_err = depth(0.5)
    odd, odd_e = depth(0.0, cyc % 2 == 1)
    even, even_e = depth(0.0, cyc % 2 == 0)
    rel = abs(odd - even) / max((odd + even) / 2, 1e-9)
    return dict(secondary_ppm=sec * 1e6, odd_even_rel=rel, secondary_sigma=sec / sec_err if sec_err else np.nan,
                odd_even_sigma=abs(odd - even) / np.hypot(odd_e, even_e) if odd_e and even_e else np.nan,
                t=t, f=f, ph=ph)


class TookTooLong(Exception):
    pass


def _alarm(signum, frame):
    raise TookTooLong("check took too long (archive not responding)")


# ------------------------------------------------------------------ main
def main():
    import lightkurve as lk
    from dips import analyse
    from vet import gaia_neighbours, get_pixels, difference_image, dip_location, difference_significance

    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--resume", default=None,
                    help="summary.csv from an earlier, cut-off run: those stars are kept, not redone")
    ap.add_argument("--fresh", action="store_true", help="recheck every candidate even when resuming")
    a = ap.parse_args()

    res = Path(a.results)
    out = res / "autovet"
    out.mkdir(exist_ok=True)
    status = out / "status.txt"
    src = res / "new_candidates.csv"
    cand = pd.read_csv(src if src.exists() else res / "candidates.csv")
    allst = pd.read_csv(res / "all_stars.csv")
    bad_t = glitch_times(allst)
    print(f"Spacecraft glitch times (many stars dipping at once): {[round(b, 2) for b, _ in bad_t]}")

    # cheap filters first so the slow checks are spent on plausible stars
    n0 = len(cand)
    cand = cand[(cand.top_depth > 0) & (cand.top_depth < 0.05) & (cand.top_snr >= 8)]
    cand = cand[cand.tmag.isna() | (cand.tmag <= 15)]          # fainter: too noisy to trust
    cand = cand[~cand.top_t0.apply(lambda x: near_glitch(x, bad_t))]
    print(f"{len(cand)} of {n0} candidates pass the quick filters "
          f"(depth under 5%, signal strong, star brighter than mag 15, not at a glitch time)")

    rows = []
    if a.resume and Path(a.resume).exists() and not a.fresh:
        prev = pd.read_csv(a.resume)
        prev = prev[~prev.verdict.isin(["INCOMPLETE"])]      # failed checks get another go
        rows = prev.to_dict("records")
        cand = cand[~cand.tic.isin(set(prev.tic))]
        print(f"Resuming: {len(prev)} stars already checked, {len(cand)} left")
    todo = cand.head(max(0, a.max - len(rows)))
    for k, (_, r) in enumerate(todo.iterrows(), 1):
        status.write_text(f"running {k}/{len(todo)}  {time.strftime('%H:%M')}\n")
        tic, sec = int(r.tic), int(r.sector)
        t0, dur_h, depth = float(r.top_t0), float(r.top_duration_h), float(r.top_depth)
        dur_d = dur_h / 24
        row = dict(tic=tic, sector=sec, category=r.category, snr=round(r.top_snr, 1),
                   depth_ppt=round(depth * 1e3, 2), duration_h=dur_h, t0=round(t0, 4),
                   tmag=r.get("tmag"), teff=r.get("teff"), star_radius=r.get("radius"))
        reasons, good, caution = [], [], []
        print(f"[{k}/{len(todo)}] TIC {tic}", flush=True)

        # 1. sanity
        if r.top_snr < 8:
            reasons.append("weak signal")
        if near_glitch(t0, bad_t):
            reasons.append("same moment as a spacecraft glitch")
        try:
            pdc, sap, crowd, gap_d, small_d = raw_vs_processed(r.file, t0, dur_d)
            row["raw_depth_ppt"], row["processed_depth_ppt"] = round(sap * 1e3, 2), round(pdc * 1e3, 2)
            row["crowding"], row["hours_from_data_gap"] = round(crowd, 3), round(gap_d * 24, 1)
            if not (pdc > 0 and 0.6 < (sap / crowd) / pdc < 1.6):
                reasons.append("raw and processed brightness disagree")
            if gap_d < 0.5:
                reasons.append("dip is within 12 hours of a gap in the data (where glitches live)")
            elif small_d < 0.04:          # dip centre within an hour of a hole
                reasons.append("dip sits right next to a short hole in the data")
        except Exception as e:
            row["raw_check_error"] = str(e)[:80]
        if pd.notna(r.get("radius")) and depth > 0:
            rp = np.sqrt(depth) * float(r.radius) * R_SUN_IN_RJUP
            row["object_size_rjup"] = round(rp, 2)
            if rp > 2.2:
                reasons.append(f"object ~{rp:.1f} Jupiter widths: too big for a planet (likely a star)")
            elif rp < 2.0:
                good.append(f"object ~{rp:.2f} Jupiter widths: planet-sized")
        if depth > 0.05:
            reasons.append("deeper than 5%: usually two stars eclipsing")
        if reasons and ("weak signal" in reasons or "same moment as a spacecraft glitch" in reasons):
            row.update(verdict="REJECTED", reasons="; ".join(reasons))
            print(f"   -> REJECTED  {row['reasons']}", flush=True)
            rows.append(row)
            continue

        # did a nearby star dip at the very same moment? (light shared between them)
        same = allst[(allst.tic != tic) & ((allst.top_t0 - t0).abs() < 0.05)].dropna(subset=["ra", "dec"])
        if len(same):
            sep = np.hypot((same.ra - r.ra) * np.cos(np.radians(r.dec)), same.dec - r.dec) * 3600
            close = same[sep < 180]
            if len(close):
                row["same_moment_neighbours"] = ",".join(str(int(x)) for x in close.tic)
                caution.append("a star next to it dipped at the same moment")

        # known variable star?
        try:
            kv = known_variable(r.ra, r.dec)
            if kv:
                reasons.append(f"already a known variable star: {kv}")
                row.update(verdict="REJECTED", reasons="; ".join(reasons))
                print(f"   -> REJECTED  known variable {kv}", flush=True)
                rows.append(row)
                continue
            good.append("not in the Variable Star Index")
        except Exception as e:
            row["vsx_check_error"] = str(e)[:100]
            caution.append("needs a manual Variable Star Index check")

        # 2. other sectors
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(420)
        try:
            this = lk.read(r.file, quality_bitmask="hard")
            others = retry(lambda: other_sectors(lk, tic, sec))
            row["other_sectors"] = len(others)
            times = [t0]
            lcs = [this.remove_nans().normalize().flatten(window_length=721)]
            for lc in others:
                lc = lc.remove_nans().normalize()
                s, x = analyse(lc)
                for e in x["events"]:
                    if (not e["near_edge"] and 0.5 < e["depth"] / depth < 2.0
                            and 0.4 < e["duration_h"] / max(dur_h, 1) < 2.5):
                        times.append(e["t0"])
                win = int(0.75 / np.nanmedian(np.diff(lc.time.value))) | 1
                lcs.append(lc.flatten(window_length=win))
            row["matching_dips"] = len(times)
            if len(times) == 1:
                if others:
                    good.append(f"no repeat in {len(others)} other sector(s): long period or one-off")
                else:
                    good.append("star never observed in another sector")
            else:
                P, rms = find_period(times)
                if P:
                    row["period_d"], row["period_fit_rms_min"] = round(P, 5), round(rms, 1)
                    fc = fold_checks(lcs, P, min(times), dur_d)
                    row["secondary_ppm"] = round(fc["secondary_ppm"])
                    row["secondary_sigma"] = round(fc["secondary_sigma"], 1)
                    row["odd_even_sigma"] = round(fc["odd_even_sigma"], 1)
                    if fc["secondary_sigma"] > 5 and fc["secondary_ppm"] > 150:
                        reasons.append(f"second eclipse at half-orbit ({fc['secondary_ppm']:.0f} ppm): two stars")
                    if fc["odd_even_sigma"] > 4 and fc["odd_even_rel"] > 0.1:
                        reasons.append("alternating dip depths: two stars at twice the period")
                    good.append(f"repeats every {P:.4f} days ({len(times)} dips)")
                    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
                    for c, axx in ((0.0, ax[0]), (0.5, ax[1])):
                        m = np.abs(fc["ph"] - c) < 4 * dur_d / P
                        axx.plot((fc["ph"][m] - c) * P * 24, fc["f"][m], ".", ms=1, color="0.5")
                        axx.set_xlabel("hours from centre")
                    ax[0].set_title("main dip, all sectors folded")
                    ax[1].set_title("half an orbit later (second eclipse?)")
                    fig.suptitle(f"TIC {tic}  P = {P:.5f} d")
                    fig.tight_layout()
                    fig.savefig(out / f"TIC{tic}_fold.png", dpi=90)
                    plt.close(fig)
                else:
                    reasons.append("other similar dips found but they don't line up on one period")
        except Exception as e:
            row["sector_check_error"] = str(e)[:100]

        # 3. neighbours
        signal.alarm(300)
        try:
            try:
                from astroquery.gaia import Gaia
                try:
                    cc = Gaia.launch_job(
                        "SELECT TOP 1 ruwe, astrometric_excess_noise_sig, ipd_frac_multi_peak, "
                        "ipd_gof_harmonic_amplitude, duplicated_source FROM gaiadr3.gaia_source "
                        f"WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE({r.ra},{r.dec},{3/3600})) "
                        "ORDER BY phot_g_mean_mag").get_results()
                except Exception:
                    # ESA Gaia archive down: use the VizieR copy of Gaia DR3
                    from vet import gaia_vizier
                    vt = gaia_vizier(r.ra, r.dec, 3)
                    cc = [] if vt is None or not len(vt) else [vt.sort_values("phot_g_mean_mag").iloc[0]]
                    row["gaia_source"] = "vizier"
                if len(cc):
                    g = cc[0]
                    bad = []
                    if not np.isfinite(float(g["ruwe"])) or float(g["ruwe"]) > 1.4:
                        bad.append("RUWE")
                    if float(g["astrometric_excess_noise_sig"]) > 2:
                        bad.append("excess noise")
                    if float(g["ipd_frac_multi_peak"]) > 2:
                        bad.append("double image")
                    if float(g["ipd_gof_harmonic_amplitude"]) > 0.1:
                        bad.append("elongated image")
                    if bool(g["duplicated_source"]):
                        bad.append("duplicated")
                    row["gaia_companion_flags"] = ",".join(bad)
                    if bad:
                        caution.append("Gaia shows signs of a close companion star (" + ", ".join(bad) + ")")
            except Exception as e:
                row["gaia_companion_error"] = str(e)[:80]
            nb = retry(lambda: gaia_neighbours(r.ra, r.dec))
            tg = nb.iloc[0].phot_g_mean_mag
            oth = nb.iloc[1:]
            ratio = 10 ** (-0.4 * (oth.phot_g_mean_mag - tg))
            culprits = oth[(depth * (1 + ratio) / ratio) < 1.0]
            row["possible_culprit_stars"] = len(culprits)
            from astropy.coordinates import SkyCoord
            import astropy.units as u
            tpf, kind = retry(lambda: get_pixels(lk, tic, sec))
            if tpf is not None:
                diff, _ = difference_image(tpf, t0, dur_d)
                if diff is not None:
                    sig = difference_significance(tpf, t0, dur_d, diff)
                    row["pixel_signal_sigma"] = round(sig, 1)
                    dx, dy = dip_location(diff)
                    tx, ty = tpf.wcs.world_to_pixel(SkyCoord(r.ra * u.deg, r.dec * u.deg))
                    off_t = float(np.hypot(dx - tx, dy - ty))
                    row["dip_offset_from_target_px"] = round(off_t, 2)
                    if sig < 5:
                        # dip too faint in the pixels to say where it comes from
                        caution.append("dip too faint in the pixel images to locate; needs a closer look")
                    else:
                        if len(culprits):
                            cx, cy = tpf.wcs.world_to_pixel(SkyCoord(culprits.ra.values * u.deg,
                                                                     culprits.dec.values * u.deg))
                            off_c = float(np.min(np.hypot(dx - np.atleast_1d(cx), dy - np.atleast_1d(cy))))
                            row["dip_offset_from_culprit_px"] = round(off_c, 2)
                            if off_c < off_t:
                                reasons.append("dip sits on a neighbouring star")
                        if off_t > 1.0:
                            reasons.append("dip is off-centre from the target")
                        elif off_t < 0.5 and not any("neighbour" in x for x in reasons):
                            good.append("dip is on the target star")
        except Exception as e:
            row["neighbour_check_error"] = str(e)[:100]

        signal.alarm(0)
        checks_failed = [k for k in ("sector_check_error", "neighbour_check_error") if k in row]
        if reasons:
            verdict = "REJECTED"
        elif checks_failed:
            verdict = "INCOMPLETE"
        elif ("dip is on the target star" in good and any("planet-sized" in g for g in good)
              and not caution):
            verdict = "STRONG"
        else:
            verdict = "POSSIBLE"
        row.update(verdict=verdict, reasons="; ".join(reasons), good_signs="; ".join(good),
                   cautions="; ".join(caution))
        print(f"   -> {verdict}  {row['reasons'] or row['good_signs']}", flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    counts = df["verdict"].value_counts().to_dict() if len(df) else {}
    status.write_text(f"done {time.strftime('%H:%M')} {json.dumps(counts)}\n")
    print(f"\nDone: {counts}\nSummary -> {out/'summary.csv'}")


if __name__ == "__main__":
    main()
