"""
Did NASA's pipeline (SPOC) ever detect a signal on these stars?

SPOC publishes a "TCE" table per sector and per multi-sector search: every
periodic signal it found, including ones that were never promoted to a TOI.
This downloads those tables from MAST and reports any rows for the given TICs.

Usage: python tce_check.py TIC [TIC ...]
"""
import csv
import io
import re
import sys
import urllib.request
from pathlib import Path

BASE = "https://archive.stsci.edu/missions/tess/catalogs/tce/"


def get(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def main():
    tics = {int(x) for x in sys.argv[1:]}
    out = Path("inspect/tce"); out.mkdir(parents=True, exist_ok=True)
    lines = [f"Searching SPOC TCE tables for {sorted(tics)}", ""]
    listing = get(BASE)
    files = sorted(set(re.findall(r'href="([^"]+\.csv)"', listing)))
    lines.append(f"{len(files)} TCE tables found at {BASE}")
    hits = []
    for f in files:
        try:
            text = get(BASE + f)
        except Exception as e:
            lines.append(f"  could not read {f}: {e}")
            continue
        rows = [r for r in text.splitlines() if not r.startswith("#")]
        if not rows:
            continue
        reader = csv.DictReader(io.StringIO("\n".join(rows)))
        ticcol = next((c for c in (reader.fieldnames or []) if c.lower() in ("ticid", "tic_id", "tic")), None)
        if not ticcol:
            continue
        for r in reader:
            try:
                if int(float(r[ticcol])) in tics:
                    hits.append((f, r))
            except (ValueError, TypeError):
                pass
    lines.append("")
    if not hits:
        lines.append("NO TCE ROWS for these stars in any table: SPOC never flagged a periodic signal on them.")
    for f, r in hits:
        keep = {k: v for k, v in r.items() if v not in ("", None) and any(
            s in k.lower() for s in ("tic", "planet", "period", "epoch", "depth", "duration", "mes", "snr",
                                     "radius", "secondary", "oddeven", "centroid", "ghost", "flag", "num"))}
        lines.append(f"{f}:")
        lines.append("   " + "; ".join(f"{k}={v}" for k, v in keep.items()))
    (out / "report.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
