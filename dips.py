"""
Core detector: finds lone, odd or irregular dips in one light curve.

The standard TESS pipelines fold light curves on a period and need 2+ transits.
This does the opposite: it looks for individual dimming events at several
timescales (1 to 16 hours), with no assumption of periodicity, then describes
the shape of each one so the weird ones float to the top.
"""
import numpy as np
from wotan import flatten as wotan_flatten

BIN_DAYS = 0.5 / 24               # work on 30-minute bins (handles 2-min and FFI data alike)
SCALES_H = [1, 2, 4, 8, 16]       # dip durations searched, in hours
SNR_THRESHOLD = 6.0
GAP_DAYS = 0.5                    # a hole longer than this counts as a data gap


# ---------------------------------------------------------------- helpers
def _grid_bin(t, f, binsize=BIN_DAYS):
    """Bin onto a regular grid; empty bins become NaN so gaps are preserved."""
    edges = np.arange(t.min(), t.max() + binsize, binsize)
    idx = np.digitize(t, edges) - 1
    n = len(edges) - 1
    s = np.bincount(idx, weights=f, minlength=n)[:n]
    c = np.bincount(idx, minlength=n)[:n]
    fb = np.full(n, np.nan)
    ok = c > 0
    fb[ok] = s[ok] / c[ok]
    tb = edges[:-1] + binsize / 2
    return tb, fb


def _running_mean(x, k):
    """NaN-aware box smoothing; needs 70% of the window filled."""
    if k <= 1:
        return x.copy()
    v = np.where(np.isnan(x), 0.0, x)
    c = (~np.isnan(x)).astype(float)
    ker = np.ones(k)
    sv = np.convolve(v, ker, mode="same")
    sc = np.convolve(c, ker, mode="same")
    out = np.full_like(x, np.nan)
    good = sc >= 0.7 * k
    out[good] = sv[good] / sc[good]
    return out


def _robust_sigma(x):
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return np.nan
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def _segments(t, gap=GAP_DAYS):
    """Start/end times of continuous stretches of data."""
    br = np.where(np.diff(t) > gap)[0]
    starts = np.r_[t[0], t[br + 1]]
    ends = np.r_[t[br], t[-1]]
    return list(zip(starts, ends))


def _group(mask, max_hole=2):
    """Group True runs in a boolean array, merging runs split by tiny holes."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    groups, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] <= max_hole + 1:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    return groups


# ---------------------------------------------------------------- detection
def snr_maps(tb, fb):
    """Dip and bump significance at every bin, for every timescale."""
    dip, bump, depth = [], [], []
    for h in SCALES_H:
        k = max(1, int(round(h / 24 / BIN_DAYS)))
        s = _running_mean(fb, k)
        med = np.nanmedian(s)
        sig = _robust_sigma(s)        # measured at this scale, so red noise is handled
        dip.append((med - s) / sig)
        bump.append((s - med) / sig)
        depth.append(med - s)
    return np.array(dip), np.array(bump), np.array(depth)


def find_events(t, f, threshold=SNR_THRESHOLD):
    tb, fb = _grid_bin(t, f)
    dip, bump, depth = snr_maps(tb, fb)
    best = np.nanargmax(np.where(np.isfinite(dip), dip, -np.inf), axis=0)
    dmax = np.nanmax(np.where(np.isfinite(dip), dip, -np.inf), axis=0)
    bmax = np.nanmax(np.where(np.isfinite(bump), bump, -np.inf), axis=0)

    segs = _segments(t)
    events = []
    for g in _group(dmax > threshold):
        g = np.array(g)
        p = g[np.argmax(dmax[g])]
        sc = best[p]
        t0 = tb[p]
        # distance to the nearest edge of continuous data (scattered light and
        # momentum dumps make fake dips there)
        edge = min(abs(t0 - x) for seg in segs for x in seg)
        dur_h, asym, tmin = _shape(tb, fb, p, depth[sc, p], SCALES_H[sc])
        events.append(dict(
            t0=float(tmin),
            snr=float(dmax[p]),
            depth=float(depth[sc, p]),
            duration_h=float(dur_h),
            near_edge=bool(edge < max(0.3, 1.5 * dur_h / 24)),
            asymmetry=float(asym),
            scale=int(sc),
            depths_all=[float(depth[i, p]) for i in range(len(SCALES_H))],
        ))
    n_bumps = len(_group(bmax > threshold))
    return events, n_bumps, (tb, fb)


def _shape(tb, fb, p, depth, scale_h):
    """Measure duration (width at half depth) and asymmetry on 1-hour smoothing.
    Asymmetry = (egress - ingress) / total: comets drop fast and recover slowly -> positive."""
    s = _running_mean(fb, 2)
    half = int(3 * scale_h / 24 / BIN_DAYS) + 4
    lo, hi = max(0, p - half), min(len(s), p + half + 1)
    w = s[lo:hi]
    if np.all(np.isnan(w)) or depth <= 0:
        return scale_h, 0.0, tb[p]
    m = int(np.nanargmin(w))
    base = np.nanmedian(s)

    def walk(level, step):
        i, above = m, 0
        while 0 <= i + step < len(w):
            v = w[i + step]
            above = above + 1 if (np.isfinite(v) and v > level) else 0
            if above >= 2:
                break
            i += step
        return abs(i - m)

    width = walk(base - depth / 2, -1) + walk(base - depth / 2, 1) + 1
    # ingress = time to go from 25% to 75% of full depth on the way in; egress the reverse
    ing = walk(base - 0.25 * depth, -1) - walk(base - 0.75 * depth, -1)
    egr = walk(base - 0.25 * depth, 1) - walk(base - 0.75 * depth, 1)
    asym = (egr - ing) / (egr + ing + 2)
    dur = np.clip(width * BIN_DAYS * 24, 1.0, 2.5 * scale_h)
    return dur, asym, tb[lo + m]


def _periodic(times, depths, ref_depth, tol=0.08):
    """True if 3+ events of similar depth to the strongest line up on one period.
    Extra events off the period (stellar wiggles) are allowed."""
    n = len(times)
    similar = np.abs(np.log(np.clip(depths, 1e-9, None) / ref_depth)) < np.log(1.6)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(1, 5):
                P = (times[j] - times[i]) / k
                if P < 0.3:
                    continue
                ph = (times - times[i]) / P
                on = (np.abs(ph - np.round(ph)) * P < tol) & similar
                if on.sum() >= 3:
                    return True
    return False


# ---------------------------------------------------------------- classification
def classify(events, n_bumps):
    good = [e for e in events if not e["near_edge"]]
    out = dict(n_events=len(good), n_edge_events=len(events) - len(good),
               n_bumps=n_bumps, category="none", score=0.0)
    if not good:
        return out
    top = max(good, key=lambda e: e["snr"])
    out.update({f"top_{k}": v for k, v in top.items() if k not in ("depths_all", "scale")})
    peers = [e for e in good if e["snr"] >= 0.4 * top["snr"]]
    times = np.array([e["t0"] for e in peers])
    depths = np.array([e["depths_all"][top["scale"]] for e in peers])   # same yardstick for all

    if len(peers) == 1:
        cat = "single_comet_like" if top["asymmetry"] > 0.4 else "single_transit_like"
    elif _periodic(times, depths, depths[peers.index(top)]):
        cat = "periodic"
    elif len(peers) == 2 and depths.max() / max(depths.min(), 1e-9) < 1.5:
        cat = "double_dip"          # two similar dips: a long-period planet seen twice, or an EB
    else:
        cat = "irregular_dipper"
    out["category"] = cat

    # rank: unusual and clean beats strong and ordinary
    weight = {"single_transit_like": 1.5, "single_comet_like": 2.0,
              "irregular_dipper": 2.0, "double_dip": 1.2, "periodic": 0.5}[cat]
    s = np.log1p(top["snr"]) * weight
    if top["depth"] > 0.05:            # >5% deep: usually an eclipsing binary
        s *= 0.4
    if n_bumps >= 3:                   # flaring or very noisy star
        s *= 0.5
    out["score"] = float(s)
    return out


def _detrend_and_find(t, f, window_days):
    # Biweight detrending (Hippke et al. 2019, the "wotan" package) is robust:
    # it ignores dips shorter than about a third of the window, so they survive
    # without any masking tricks.
    trend = wotan_flatten(t, f, method="biweight", window_length=window_days,
                          break_tolerance=GAP_DAYS, edge_cutoff=0, return_trend=True)[1]
    ok = np.isfinite(trend)
    t, f, trend = t[ok], f[ok], trend[ok]
    flat = f / trend
    events, n_bumps, binned = find_events(t, flat)
    for e in events:
        e["window_d"] = window_days
    return events, n_bumps, dict(t=t, flat=flat, trend=trend, binned=binned)


def analyse(lc, windows=(0.5, 1.0, 2.0)):
    """Full analysis of one lightkurve LightCurve. Returns (summary, extras).

    Runs the search with short, medium and long detrending windows. Short
    windows cope with fast-spinning, spotty stars; long windows keep long dips
    intact on quiet stars. Detections are merged."""
    lc = lc.remove_nans().normalize()
    t = np.asarray(lc.time.value, float)
    f = np.asarray(lc.flux.value, float)
    runs = {wd: _detrend_and_find(t, f, wd) for wd in windows}
    merged = []
    for wd, (events, _, _) in runs.items():
        for e in events:
            clash = [m for m in merged if abs(m["t0"] - e["t0"]) < 0.3]
            if not clash:
                merged.append(e)
            elif e["snr"] > clash[0]["snr"]:
                merged[merged.index(clash[0])] = e
    n_bumps = runs[windows[len(windows) // 2]][1]
    summary = classify(merged, n_bumps)
    # keep the view from the window that found the strongest dip, for plotting
    wd = summary.get("top_window_d", windows[-1])
    view = runs[wd][2]
    summary["noise_ppm_30min"] = float(_robust_sigma(view["binned"][1]) * 1e6)
    return summary, dict(lc=lc, events=merged, **view)
