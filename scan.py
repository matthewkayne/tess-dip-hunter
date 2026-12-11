"""
Step 2: scan every downloaded light curve and rank the odd ones.

Usage:
    python scan.py data/s0060 --out results/s0060
Writes results/s0060/all_stars.csv and candidates.csv (ranked).
"""
import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import logging
logging.getLogger("lightkurve").setLevel(logging.ERROR)


def scan_one(path):
    import logging
    import lightkurve as lk
    from dips import analyse
    logging.getLogger("lightkurve").setLevel(logging.ERROR)   # hide quality-mask notices
    try:
        lc = lk.read(path, quality_bitmask="hard")   # drop flagged cadences
        meta = lc.meta
        row = dict(file=str(path), tic=meta.get("TICID") or meta.get("OBJECT"),
                   sector=meta.get("SECTOR"), tmag=meta.get("TESSMAG"),
                   teff=meta.get("TEFF"), radius=meta.get("RADIUS"),
                   ra=meta.get("RA_OBJ"), dec=meta.get("DEC_OBJ"))
        summary, _ = analyse(lc)
        row.update(summary)
        return row
    except Exception as e:
        return dict(file=str(path), error=str(e)[:200])


def add_outlier_score(df):
    """Isolation forest over the shape features: catches things no rule anticipated."""
    try:
        from sklearn.ensemble import IsolationForest
    except ImportError:
        return df
    cols = ["top_snr", "top_depth", "top_duration_h", "top_asymmetry",
            "n_events", "n_bumps", "noise_ppm_30min"]
    for c in cols:
        if c not in df:
            df[c] = np.nan
    sub = df[df["noise_ppm_30min"].notna()].copy()
    sub[cols] = sub[cols].fillna(0)          # stars with no dips get zeros
    if len(sub) < 50:
        return df
    X = sub[cols].to_numpy(float)
    X = (X - np.median(X, 0)) / (np.std(X, 0) + 1e-12)
    iso = IsolationForest(n_estimators=300, random_state=0).fit(X)
    df.loc[sub.index, "outlier"] = -iso.score_samples(X)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()

    files = sorted(Path(a.folder).rglob("*.fits"))
    print(f"Scanning {len(files)} light curves ...")
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(scan_one, files, chunksize=8), 1):
            rows.append(r)
            if i % 100 == 0 or i == len(files):
                print(f"  scanned {i}/{len(files)}", flush=True)

    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = add_outlier_score(df)
    df.to_csv(out / "all_stars.csv", index=False)

    errors = df["error"].notna().sum() if "error" in df else 0
    cand = df[df.get("category", pd.Series(dtype=str)).isin(
        ["single_transit_like", "single_comet_like", "irregular_dipper", "double_dip"])]
    cand = cand.sort_values("score", ascending=False)
    cand.to_csv(out / "candidates.csv", index=False)
    print(f"Done. {len(cand)} candidates, {errors} unreadable files -> {out}")
    print(cand.groupby("category").size().to_string() if len(cand) else "")


if __name__ == "__main__":
    main()
