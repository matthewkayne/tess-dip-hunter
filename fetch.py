"""
Step 1: download TESS light curves for one sector.

MAST publishes a "bulk download" shell script per sector that lists one curl
command per star. We read that list, take a random sample (or all of it) and
download the FITS files in parallel. Files already on disk are skipped, so you
can stop and restart at any time.

Usage:
    python fetch.py --n 2000                    # newest sector NASA has released
    python fetch.py --n 2000 --first-look all   # newest sector, only stars TESS has
                                                # never watched at 2-minute cadence before
    python fetch.py --sector 60 --n 2000        # a specific sector
    python fetch.py --sector 60 --all           # whole sector (~20k stars, ~40 GB)
"""
import argparse
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SCRIPT_DIR = "https://archive.stsci.edu/missions/tess/download_scripts/sector/"
BULK_URL = SCRIPT_DIR + "tesscurl_sector_{s}_lc.sh"
TIC_RE = re.compile(r"-s\d{4}-(\d{16})-")
CURL_RE = re.compile(r"-o\s+(\S+).*?(https?://\S+)")


def parse_bulk_script(text):
    """Return a list of (filename, url) pairs from a tesscurl_*.sh script."""
    out = []
    for line in text.splitlines():
        if not line.startswith("curl"):
            continue
        m = CURL_RE.search(line)
        if m:
            out.append((m.group(1), m.group(2)))
    return out


def tic_of(filename):
    m = TIC_RE.search(filename)
    return int(m.group(1)) if m else None


LIST_CACHE = Path("data/lists")


def fetch_list(sector, cache=True):
    """Star list for a sector. Finished sectors are kept on disk so each is downloaded once."""
    p = LIST_CACHE / f"sector_{sector}.sh"
    if cache and p.exists():
        return parse_bulk_script(p.read_text())
    with urllib.request.urlopen(BULK_URL.format(s=sector), timeout=120) as r:
        text = r.read().decode()
    if cache:
        LIST_CACHE.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return parse_bulk_script(text)


def sector_exists(sector):
    req = urllib.request.Request(BULK_URL.format(s=sector), method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status == 200
    except Exception:
        return False


def latest_sector():
    """Newest sector with released light curves. Reads MAST's folder listing,
    and falls back to probing sector numbers if the listing can't be read."""
    try:
        with urllib.request.urlopen(SCRIPT_DIR, timeout=60) as r:
            nums = [int(x) for x in re.findall(r"tesscurl_sector_(\d+)_lc\.sh", r.read().decode())]
        # 4-digit numbers (e.g. 1751) are short special campaigns, not full survey sectors
        nums = [n for n in nums if n < 1000]
        if nums:
            return max(nums)
    except Exception:
        pass
    s = 1
    while sector_exists(s * 2):            # grow fast, then binary search the edge
        s *= 2
    lo, hi = s, s * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if sector_exists(mid) else (lo, mid)
    # a missing sector can sit inside the range, so step forward past small holes
    n, misses = lo, 0
    while misses < 3:
        n += 1
        if sector_exists(n):
            lo, misses = n, 0
        else:
            misses += 1
    return lo


def seen_before(sector, lookback):
    """TIC IDs of stars TESS already observed at 2-min cadence in earlier sectors."""
    seen = set()
    start = 1 if lookback <= 0 else max(1, sector - lookback)
    for s in range(start, sector):
        try:
            seen |= {tic_of(name) for name, _ in fetch_list(s)}
            if s % 10 == 0 or s == sector - 1:
                print(f"  checked up to sector {s}: {len(seen)} stars already watched", flush=True)
        except Exception as e:
            print(f"  sector {s}: skipped ({e})")
    seen.discard(None)
    return seen


def download(url, dest, timeout=120):
    if dest.exists() and dest.stat().st_size > 0:
        return "skip"
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 16):
            f.write(chunk)
    tmp.rename(dest)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sector", type=int, default=None,
                    help="sector number; leave out to use the newest one released")
    ap.add_argument("--first-look", default=None, metavar="K|all",
                    help="skip stars TESS watched at 2-minute cadence in the K sectors before "
                         "this one, or in every earlier sector with 'all'")
    ap.add_argument("--n", type=int, default=2000, help="random sample size")
    ap.add_argument("--all", action="store_true", help="download every star in the sector")
    ap.add_argument("--only", default=None,
                    help="CSV with a 'file' column: download just those files (used when resuming)")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    if a.sector is None:
        print("Finding the newest released sector ...")
        a.sector = latest_sector()
    out = Path(a.out) / f"s{a.sector:04d}"
    out.mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "latest_sector.txt").write_text(str(a.sector))

    print(f"Fetching file list for sector {a.sector} ...")
    files = fetch_list(a.sector, cache=False)
    if not files:
        sys.exit("No files found. Check the sector number.")
    print(f"{len(files)} stars in sector {a.sector}")

    if a.only:
        import csv
        wanted = {Path(r["file"]).name for r in csv.DictReader(open(a.only))}
        files = [(n, u) for n, u in files if n in wanted]
        print(f"Resume mode: downloading only the {len(files)} candidate files")
        a.first_look, a.all = None, True

    if a.first_look:
        k = 0 if str(a.first_look).lower() == "all" else int(a.first_look)
        label = "any earlier sector (first time: downloads every sector's star list, a few hundred MB)" \
            if k == 0 else f"the previous {k} sectors"
        print(f"Removing stars already watched in {label} ...")
        seen = seen_before(a.sector, k)
        files = [(n, u) for n, u in files if tic_of(n) not in seen]
        print(f"{len(files)} stars are new to TESS 2-minute data in sector {a.sector}")

    if not a.all and a.n < len(files):
        random.Random(a.seed).shuffle(files)
        files = files[: a.n]

    done = failed = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(download, url, out / name): name for name, url in files}
        for fut in as_completed(futs):
            try:
                fut.result()
                done += 1
            except Exception as e:  # keep going, report at the end
                failed += 1
                print(f"  failed {futs[fut]}: {e}")
            if (done + failed) % 50 == 0 or done + failed == len(files):
                print(f"  downloaded {done + failed}/{len(files)}", flush=True)
    print(f"Done: {done} downloaded or already present, {failed} failed -> {out}")


if __name__ == "__main__":
    main()
