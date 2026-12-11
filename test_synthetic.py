"""
Self-test: build fake TESS stars with known signals and check the detector
finds the interesting ones and ignores the boring ones and the glitches.

Usage:  python test_synthetic.py
"""
import warnings
from collections import Counter

import lightkurve as lk
import numpy as np

from dips import analyse

warnings.filterwarnings("ignore")
rng = np.random.default_rng(1)


def base_star():
    t = np.arange(0, 27.4, 2 / 60 / 24) + 2000          # one sector of 2-min data
    t = t[~((t > 2013.2) & (t < 2014.4))]                 # mid-sector downlink gap
    sig = rng.uniform(2e-4, 1.5e-3)
    f = 1 + rng.normal(0, sig, len(t))
    f += 10 ** rng.uniform(-4, -2) * np.sin(2 * np.pi * t / 10 ** rng.uniform(-0.3, 1.3) + rng.uniform(0, 6))  # starspots
    red = np.convolve(rng.normal(0, sig * 0.3, len(t)), np.ones(60) / 60, "same")
    return t, f + red, sig


def box(t, t0, dur, depth, ing=0.15):
    x = np.abs(t - t0) / (dur / 2)
    return depth * np.clip((1 - x) / ing, 0, 1)


def comet(t, t0, depth, tau):
    d = np.where(t >= t0, depth * np.exp(-(t - t0) / tau), 0.0)
    return d * np.clip((t - t0 + 0.02) / 0.02, 0, 1)


def safe_time(t):
    while True:
        x = rng.uniform(2001.0, 2026.5)
        if not (2012.5 < x < 2015.1):
            return x


def make(kind):
    t, f, sig = base_star()
    snr_target = rng.uniform(8, 40)
    if kind == "single":
        dur = rng.uniform(3, 12) / 24
        depth = snr_target * sig / np.sqrt(dur / (2 / 60 / 24))
        f -= box(t, safe_time(t), dur, depth)
    elif kind == "comet":
        tau = rng.uniform(4, 10) / 24
        depth = snr_target * sig / np.sqrt(tau / (2 / 60 / 24)) * 1.3
        f -= comet(t, safe_time(t), depth, tau)
    elif kind == "eb":
        P, t0, depth = rng.uniform(1.5, 5), 2000 + rng.uniform(0, 1.5), rng.uniform(0.05, 0.25)
        for k in range(30):
            f -= box(t, t0 + k * P, 0.12, depth)
    elif kind == "planet":
        P, t0 = rng.uniform(2, 6), 2000 + rng.uniform(0, 2)
        depth = rng.uniform(15, 40) * sig / np.sqrt(0.12 / (2 / 60 / 24))
        for k in range(15):
            f -= box(t, t0 + k * P, 0.12, depth)
    elif kind == "dipper":
        for _ in range(rng.integers(4, 7)):
            f -= box(t, safe_time(t), rng.uniform(3, 20) / 24, rng.uniform(0.005, 0.05), ing=0.5)
    elif kind == "edge_glitch":
        for s in (2000.0, 2014.4):                         # scattered-light ramp at orbit start
            f -= 0.004 * np.exp(-(t - s) / 0.15) * (t >= s)
    elif kind == "flarer":
        for _ in range(8):
            t0 = rng.uniform(2000, 2027)
            f += rng.uniform(0.01, 0.05) * np.exp(-(t - t0) / 0.01) * (t >= t0)
    return lk.LightCurve(time=t, flux=f, flux_err=np.full(len(t), sig)), snr_target


plan = {"quiet": 250, "single": 25, "comet": 15, "dipper": 10,
        "planet": 15, "eb": 15, "edge_glitch": 20, "flarer": 15}
results = []
for kind, n in plan.items():
    for _ in range(n):
        lc, snr = make(kind)
        s, _ = analyse(lc)
        results.append((kind, s["category"], s["score"], snr, s.get("top_snr", 0), s.get("top_asymmetry", 0)))

print(f"{'injected':<12} -> detector categories")
for kind in plan:
    c = Counter(cat for k, cat, *_ in results if k == kind)
    print(f"{kind:<12} {dict(c)}")

interesting = {"single", "comet", "dipper"}
flag = {"single_transit_like", "single_comet_like", "irregular_dipper"}
ranked = sorted(results, key=lambda r: -r[2])
found = sum(1 for k, c, *_ in results if k in interesting and c in flag)
fp = sum(1 for k, c, *_ in results if k not in interesting and c in flag)
print(f"\nInteresting stars recovered: {found}/{sum(plan[k] for k in interesting)}")
print(f"Boring stars wrongly flagged: {fp}/{sum(n for k, n in plan.items() if k not in interesting)}")
print(f"Share of flagged stars that are genuinely interesting: {found/(found+fp):.0%}")
print("\nLone dips (single + comet) recovered, by signal strength:")
for lo, hi in [(8, 15), (15, 25), (25, 40)]:
    sel = [c in flag for k, c, _, snr, *_ in results if k in ("single", "comet") and lo <= snr < hi]
    print(f"  SNR {lo}-{hi}: {sum(sel)}/{len(sel)}")

print("\nFalse alarms (kind, category, detected SNR):",
      sorted([(k, c, round(d, 1)) for k, c, _, _, d, _ in results if k not in interesting and c in flag], key=lambda x: x[2]))
print("Single transits labelled comet (SNR, asym):",
      [(round(d, 1), round(a, 2)) for k, c, _, _, d, a in results if k == "single" and c == "single_comet_like"])
print("Comets labelled transit (SNR, asym):",
      [(round(d, 1), round(a, 2)) for k, c, _, _, d, a in results if k == "comet" and c == "single_transit_like"])
