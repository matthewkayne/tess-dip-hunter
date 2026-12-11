# TESS Dip Hunter

Searching NASA TESS data for **lone, odd and irregular dimming events** that the
official pipelines skip. These are the signals that get attention when real:

| What | Why it matters | What it looks like |
|---|---|---|
| Single transit | A long-period, possibly temperate giant planet that crossed its star only once in the sector. Pipelines need 2+ transits so they miss these. | One clean, symmetric, flat-bottomed dip |
| Exocomet | Only a handful known (Beta Pictoris and a few others). | Sharp drop, slow tail-like recovery (positive asymmetry) |
| Irregular dipper | Tabby's Star-type objects. Very rare, very newsworthy. | Several dips of different depths and shapes, no period |

## The plan

| Phase | What you do | Time |
|---|---|---|
| 1. Setup | `pip install -r requirements.txt`, then `python test_synthetic.py` to confirm everything works | 30 min |
| 2. Pilot | Download 2,000 stars from one sector, scan, look at the results, get a feel for what junk looks like | 1 evening |
| 3. Full sector | Download and scan a whole sector (~20k stars, ~40 GB). Leave it running overnight | 1 night |
| 4. Remove known | Drop anything already on NASA's TOI and community CTOI lists | 5 min |
| 5. Triage | Go through the top ~300 in the gallery. Expect 90%+ junk. Keep the clean ones | 1 to 2 evenings |
| 6. Vet | Run the neighbour-star checks on your keepers. Check other sectors of the same star for repeats | 1 evening |
| 7. Report | Submit survivors to ExoFOP as CTOIs, post to Planet Hunters TESS, or write a Research Note of the AAS | see below |
| 8. Scale | Repeat for more sectors. Each sector is new sky, and later sectors revisit old stars | ongoing |

**Which sector first?** The newest one, picked automatically. Volunteers have
already looked through older sectors by eye, so new data is the best chance of
finding something nobody has seen. `--first-look all` goes further and keeps
only stars TESS has not watched closely in the previous 20 sectors, so nobody
has had a chance to study their light curves.

## Quick start on a Mac (one command)

1. Download `tess-dip-hunter.zip`. Safari unzips it into a `tess-dip-hunter`
   folder in Downloads. Delete any older copies first.
2. Open Terminal and run:

```bash
cd ~/Downloads/tess-dip-hunter && bash hunt.sh
```
That sets up Python, downloads the newest sector, scans it, removes known
objects and opens the gallery in your browser. Keep the lid open and the
charger in. Sort the stars (K keep, J junk, M maybe), click Export, then run
`bash hunt.sh vet`. Next month, just run `bash hunt.sh` again.

## Commands (step by step, if you want to run parts by hand)

```bash
pip install -r requirements.txt
python test_synthetic.py                       # self-test on 365 simulated stars (about 1 min)

python fetch.py --n 2000 --first-look all       # newest sector, stars new to TESS (~4 GB)
# it prints the sector number it picked, e.g. 97; use it below
python scan.py data/s0097 --out results/s0097  # find and rank dips
python crossmatch.py results/s0097             # remove stars NASA already knows about
python plots.py results/s0097 --top 300        # plots + results/s0097/triage.html
# open triage.html, press K / J / M on each star, click Export -> verdicts.csv
python vet.py results/s0097 verdicts.csv       # neighbour-star checks on your keepers
```

## How the detector works

1. **Detrend** each light curve with a robust biweight filter at three window
   lengths (0.5, 1 and 2 days). Short windows handle spotty, fast-spinning
   stars. Long windows keep long dips intact on quiet stars.
2. **Search** at five timescales (1 to 16 hours) with no assumption of a
   period. Noise is measured separately at each timescale so slow wobbles
   don't create fake signals.
3. **Reject** dips near the edges of data gaps (scattered light and spacecraft
   thruster firings live there).
4. **Describe** each dip: depth, duration, asymmetry, how many other dips there
   are, whether they repeat on a period.
5. **Classify and rank**: single transit-like, single comet-like, irregular
   dipper, double dip, periodic. Periodic ones are downweighted (they're what
   NASA's pipeline already finds), very deep ones are downweighted (usually
   eclipsing binaries), flaring stars are penalised.
6. **Outlier score**: an isolation forest across all stars flags anything
   statistically strange, as a second opinion that doesn't depend on my rules.

**Self-test results** (365 simulated stars, 50 with interesting signals planted):
0 false alarms among 315 boring, flaring, glitchy or periodic stars, and 17 of
22 strong lone dips recovered. Faint dips near the noise floor are mostly missed,
which is the right trade for a first pass. Real data will have more junk than
the simulation, which is what triage is for.

## Triage: what junk looks like

Mark as **junk** if the dip:
- sits right next to a gap or the start or end of the data
- appears at the same time in lots of different stars (spacecraft glitch: sort
  candidates.csv by `top_t0` and look for pile-ups)
- is a single cadence spike rather than a shape
- is on a star that wobbles so much the dip could be a wobble

Mark as **keep** if it is a clear shape well above the noise, on a calm stretch
of data, and looks like one of the three targets above.

**Using Claude for triage:** drop batches of 10 to 20 plots into a chat with:
> These are TESS light curves flagged as possible single transits, exocomets or
> irregular dippers. For each, give a verdict (keep / junk / unsure) and one
> line of reasoning. Junk signs: dips at data gap edges, single-point spikes,
> dips no bigger than the star's normal wobble. Keep signs: clean coherent shape
> well above noise, flat bottom (planet) or sharp drop with slow recovery (comet).

## Vetting (before you tell anyone)

1. **Neighbour check** (`vet.py`): difference image centroid offset under about
   0.5 pixel and no Gaia neighbour bright enough to fake the dip.
2. **Other sectors**: search the same TIC in other sectors
   (`lightkurve.search_lightcurve("TIC 123")`). A second transit gives you a
   period; a matching second comet dip is a big deal.
3. **Star type**: check the star on SIMBAD. Young stars and those with dusty
   discs dim for other reasons (still interesting, but different).
4. **Same time, other stars**: make sure nothing else on the same camera dipped at
   the same moment.

## Getting credit

- **ExoFOP CTOI**: register at exofop.ipac.caltech.edu and submit Community
  TESS Objects of Interest. This is NASA's official channel; observers worldwide
  see your submission and may follow it up.
- **Planet Hunters TESS** (Zooniverse): their science team runs single-transit
  and odd-dip searches and credits volunteers as co-authors.
- **Research Notes of the AAS**: short (1,000 word) peer-reviewed notes. A clean
  exocomet or dipper discovery fits this exactly.
- **Exocomets and dippers specifically**: email the authors of recent exocomet
  papers (search NASA ADS for "TESS exocomet") with your plots. Researchers
  respond to well-vetted candidates.

## Files

| File | Does |
|---|---|
| `fetch.py` | Finds the newest sector, removes stars already watched, downloads light curves from NASA's MAST archive |
| `dips.py` | The detector (detrending, dip search, shape, classification) |
| `scan.py` | Runs the detector over a folder, ranks results |
| `crossmatch.py` | Removes already-known objects (TOI, CTOI, your own lists) |
| `plots.py` | Triage plots and the keyboard-driven gallery |
| `vet.py` | Difference images and Gaia neighbour checks |
| `test_synthetic.py` | Self-test on simulated stars |

## Running in the cloud (GitHub Actions)

From the GitHub app or website: **Actions -> Hunt -> Run workflow**. Leave the
boxes blank to hunt the newest 4 full sectors (one machine each, in parallel),
or type sector numbers such as `105,106`. Results appear under each run as
downloadable `results-sNNN` files.
