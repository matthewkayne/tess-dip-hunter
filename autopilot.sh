#!/usr/bin/env bash
# Autopilot: waits for hunt.sh to finish scanning, then checks every new
# candidate automatically (other sectors, binaries, neighbours). No sorting needed.
#   bash autopilot.sh
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
if [ "$(uname)" = "Darwin" ] && [ -z "$HUNT_AWAKE" ] && command -v caffeinate >/dev/null; then
  export HUNT_AWAKE=1; exec caffeinate -i bash "$0" "$@"
fi
source venv/bin/activate
START=$(date +%s)
echo "== Autopilot: waiting for the scan to finish (checks every minute) ..."
while true; do
  if [ -f data/latest_sector.txt ]; then
    S=$(printf %04d "$(cat data/latest_sector.txt)")
    F="results/s$S/new_candidates.csv"
    if [ -f "$F" ] && [ "$(stat -f %m "$F" 2>/dev/null || stat -c %Y "$F")" -ge "$START" ]; then break; fi
  fi
  sleep 60
done
sleep 5
echo "== Scan finished for sector $S. Checking candidates ..."
python autovet.py "results/s$S" --max 60
echo "== Autopilot finished. Results: results/s$S/autovet/summary.csv"
