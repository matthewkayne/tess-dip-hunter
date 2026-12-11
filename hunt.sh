#!/usr/bin/env bash
# One command for the whole hunt.
#   ./hunt.sh          set up, download the newest sector, scan, open the gallery
#   ./hunt.sh 5000     same, with 5,000 stars instead of 2,000
#   ./hunt.sh vet      after sorting the gallery: check the stars you kept
# (run with "bash hunt.sh" if the file isn't marked runnable)
set -e
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
START=$SECONDS
cd "$(dirname "$0")"

# Mac: stop the laptop going to sleep while this runs (keep the lid open)
if [ "$(uname)" = "Darwin" ] && [ -z "$HUNT_AWAKE" ] && command -v caffeinate >/dev/null; then
  export HUNT_AWAKE=1
  exec caffeinate -i bash "$0" "$@"
fi

# find a Python that is 3.10 or newer
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "You need Python 3.10 or newer."
  echo "Mac: download the installer from https://www.python.org/downloads/macos/"
  echo "     (or run: brew install python), then run this again."
  exit 1
fi

if [ ! -d venv ]; then
  echo "== First run: setting up Python with $PY (one-off, a few minutes)"
  "$PY" -m venv venv
  ./venv/bin/pip install --upgrade pip
  ./venv/bin/pip install -r requirements.txt
fi
source venv/bin/activate

open_file() { open "$1" 2>/dev/null || xdg-open "$1" 2>/dev/null || echo "Open this in your browser: $PWD/$1"; }

if [ "$1" = "vet" ]; then
  [ -f data/latest_sector.txt ] || { echo "Run ./hunt.sh first."; exit 1; }
  S=$(printf %04d "$(cat data/latest_sector.txt)")
  V=verdicts.csv
  [ -f "$V" ] || V=$(ls -t ~/Downloads/verdicts*.csv 2>/dev/null | head -1)
  [ -n "$V" ] && [ -f "$V" ] || { echo "Can't find verdicts.csv. Click Export in the gallery first."; exit 1; }
  echo "== Checking your keepers from $V"
  python vet.py "results/s$S" "$V"
  echo
  echo "Done. Send Claude this file: $PWD/results/s$S/vetting/vetting_report.csv"
  exit 0
fi

N=${1:-2000}
echo "== Downloading $N stars from the newest sector (only stars TESS has never watched closely)"
python fetch.py --n "$N" --first-look all
S=$(printf %04d "$(cat data/latest_sector.txt)")

echo "== Scanning for dips"
python scan.py "data/s$S" --out "results/s$S"
echo "== Removing stars already known to NASA"
python crossmatch.py "results/s$S"
echo "== Making plots"
python plots.py "results/s$S" --top 300

echo
echo "Done in $(( (SECONDS - START) / 60 )) minutes. The gallery is opening now. Press K keep, J junk, M maybe,"
echo "then click 'Export verdicts CSV', then run:  ./hunt.sh vet"
open_file "results/s$S/triage.html"
