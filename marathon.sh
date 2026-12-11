#!/usr/bin/env bash
# Marathon: hunts sector after sector on its own, newest first.
# For each sector: every star TESS has never watched closely -> scan ->
# remove known objects -> full automatic checks. Raw data for stars with
# nothing interesting is deleted afterwards to save disk space.
#   bash marathon.sh            # newest 6 sectors
#   bash marathon.sh 10         # newest 10 sectors
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
if [ "$(uname)" = "Darwin" ] && [ -z "$HUNT_AWAKE" ] && command -v caffeinate >/dev/null; then
  export HUNT_AWAKE=1; exec caffeinate -i bash "$0" "$@"
fi
source venv/bin/activate
HOW_MANY=${1:-6}
mkdir -p results
LOG=results/marathon_log.txt

LATEST=$(python -c "import fetch; print(fetch.latest_sector())")
echo "$(date '+%H:%M') marathon start: newest sector $LATEST, doing $HOW_MANY sectors" | tee -a "$LOG"

for ((i=0; i<HOW_MANY; i++)); do
  SEC=$((LATEST - i))
  S=$(printf %04d $SEC)
  if [ -f "results/s$S/autovet/status.txt" ] && grep -q "^done" "results/s$S/autovet/status.txt" \
     && [ -f "results/s$S/.marathon_done" ]; then
    echo "$(date '+%H:%M') sector $SEC already done, skipping" | tee -a "$LOG"; continue
  fi
  echo "$(date '+%H:%M') == sector $SEC: downloading stars new to TESS" | tee -a "$LOG"
  python fetch.py --sector "$SEC" --all --first-look all || { echo "sector $SEC download failed" | tee -a "$LOG"; continue; }
  echo "$(date '+%H:%M') == sector $SEC: scanning" | tee -a "$LOG"
  python scan.py "data/s$S" --out "results/s$S" || continue
  python crossmatch.py "results/s$S"
  echo "$(date '+%H:%M') == sector $SEC: automatic checks" | tee -a "$LOG"
  python autovet.py "results/s$S" --max 150
  echo "$(date '+%H:%M') sector $SEC finished: $(cat results/s$S/autovet/status.txt)" | tee -a "$LOG"
  # keep raw files only for stars that reached the checks
  python - "$S" <<'PY'
import sys, pandas as pd, pathlib
S = sys.argv[1]
keep = set()
p = pathlib.Path(f"results/s{S}/autovet/summary.csv")
if p.exists():
    keep = set(pd.read_csv(p).tic.astype(int))
n = 0
for f in pathlib.Path(f"data/s{S}").glob("*.fits"):
    try:
        tic = int(f.name.split("-")[2])
    except Exception:
        continue
    if tic not in keep:
        f.unlink(); n += 1
print(f"  freed space: removed {n} raw files with nothing worth keeping")
PY
  touch "results/s$S/.marathon_done"
done
echo "$(date '+%H:%M') marathon finished" | tee -a "$LOG"
