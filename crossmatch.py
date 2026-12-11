"""
Step 3: remove stars that are already known, so you only chase new things.

Checks NASA's TOI and community CTOI lists, plus the AAVSO Variable Star Index
(known eclipsing binaries and other variable stars).

Downloads the current TESS Objects of Interest (TOI) list from ExoFOP and marks
any candidate star already on it. You can add any other catalogue (eclipsing
binaries, known variables, Planet Hunters TESS CTOIs) as a CSV with a TIC
column via --exclude.

Usage:
    python crossmatch.py results/s0060
    python crossmatch.py results/s0060 --exclude tess_ebs.csv ctois.csv
"""
import argparse
import io
import urllib.request
from pathlib import Path

import pandas as pd

TOI_URL = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
CTOI_URL = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"


def tic_column(df):
    for c in df.columns:
        if c.strip().lower() in ("tic id", "tic", "tic_id", "ticid"):
            return c
    raise ValueError(f"No TIC column in {list(df.columns)[:10]}")


def load_ids(src):
    if src.startswith("http"):
        with urllib.request.urlopen(src, timeout=120) as r:
            df = pd.read_csv(io.BytesIO(r.read()), comment="#", low_memory=False)
    else:
        df = pd.read_csv(src, comment="#", low_memory=False)
    col = tic_column(df)
    return set(pd.to_numeric(df[col], errors="coerce").dropna().astype(int))


def vsx_names(cand):
    """Look each candidate up in the AAVSO Variable Star Index (via VizieR).
    Returns {tic: 'VSX:<name> (<type>)'} for stars already known to vary."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from astroquery.vizier import Vizier
    viz = Vizier(columns=["Name", "Type", "Period"], row_limit=3)
    # the main VizieR server sometimes fails; use the Harvard mirror if it does
    try:
        viz.query_region(SkyCoord(0 * u.deg, 0 * u.deg), radius=1 * u.arcsec, catalog="B/vsx/vsx")
    except Exception:
        viz.VIZIER_SERVER = "vizier.cfa.harvard.edu"
        print("  (using the Harvard VizieR mirror)")
    found = {}
    rows = cand.dropna(subset=["ra", "dec"])
    for i, (_, r) in enumerate(rows.iterrows(), 1):
        res = viz.query_region(SkyCoord(r.ra * u.deg, r.dec * u.deg), radius=30 * u.arcsec,
                               catalog="B/vsx/vsx")
        if len(res) and len(res[0]):
            v = res[0][0]
            found[int(r.tic)] = f"VSX:{str(v['Name']).replace(' ', '_')}({v['Type']})"
        if i % 25 == 0 or i == len(rows):
            print(f"  variable-star index: checked {i}/{len(rows)}", flush=True)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args()

    p = Path(a.results) / "candidates.csv"
    cand = pd.read_csv(p)
    cand["tic"] = pd.to_numeric(cand["tic"], errors="coerce")
    cand["known_as"] = ""

    failed = []
    sources = {"TOI": TOI_URL, "CTOI": CTOI_URL, **{Path(x).stem: x for x in a.exclude}}
    for name, src in sources.items():
        try:
            ids = load_ids(src)
        except Exception as e:
            print(f"  could not load {name}: {e}")
            failed.append(name)
            continue
        hit = cand["tic"].isin(ids)
        cand.loc[hit, "known_as"] += name + " "
        print(f"  {name}: {len(ids)} stars, {hit.sum()} of your candidates already known")

    try:
        known_var = vsx_names(cand)
        hit = cand["tic"].isin(known_var.keys())
        cand.loc[hit, "known_as"] += cand.loc[hit, "tic"].map(lambda x: known_var[int(x)] + " ")
        print(f"  Variable Star Index: {hit.sum()} of your candidates are already known variables")
    except Exception as e:
        print(f"  could not check the Variable Star Index: {e}")
        failed.append("VSX")

    if not any(cand["known_as"].ne("").tolist()) and len(cand) and failed:
        print("WARNING: NASA's known-object lists could not be downloaded, so nothing was "
              "removed. Check your internet connection and run this step again.")
    cand["known_as"] = cand["known_as"].str.strip()
    new = cand[cand["known_as"] == ""]
    cand.to_csv(p, index=False)
    new.to_csv(Path(a.results) / "new_candidates.csv", index=False)
    print(f"{len(new)} candidates not in any catalogue -> new_candidates.csv")


if __name__ == "__main__":
    main()
