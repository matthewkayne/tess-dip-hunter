"""
Step 4: make a triage plot per candidate and a clickable gallery.

Usage:
    python plots.py results/s0060 --top 300
Open results/s0060/triage.html, press K (keep), J (junk) or M (maybe) on each
star, then "Export" to save your verdicts as a CSV.
"""
import argparse
import html
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import logging
logging.getLogger("lightkurve").setLevel(logging.ERROR)


def plot_candidate(summary, extras, title, path):
    lc, t, flat, trend = extras["lc"], extras["t"], extras["flat"], extras["trend"]
    tb, fb = extras["binned"]
    t0 = summary.get("top_t0")
    dur = summary.get("top_duration_h", 4) / 24

    fig, ax = plt.subplots(3, 1, figsize=(11, 8.5))
    ax[0].plot(lc.time.value, lc.flux.value, ".", ms=1, color="0.6")
    ax[0].plot(t, trend, "-", lw=1, color="C1")
    ax[0].set_title(title, fontsize=9, loc="left")
    ax[0].set_ylabel("raw (normalised)")

    ax[1].plot(t, flat, ".", ms=1, color="0.75")
    ax[1].plot(tb, fb, ".", ms=3, color="k")
    for e in extras["events"]:
        ax[1].axvline(e["t0"], color="C0" if e["near_edge"] else "C3", alpha=0.4, lw=3)
    ax[1].set_ylabel("detrended, 30-min bins")

    if t0 is not None and np.isfinite(t0):
        w = max(1.0, 6 * dur)
        m = np.abs(t - t0) < w
        mb = np.abs(tb - t0) < w
        ax[2].plot(t[m], flat[m], ".", ms=2, color="0.7")
        ax[2].plot(tb[mb], fb[mb], "o-", ms=3, color="k", lw=0.8)
        ax[2].axvspan(t0 - dur / 2, t0 + dur / 2, color="C3", alpha=0.1)
    ax[2].set_ylabel("zoom on strongest dip")
    ax[2].set_xlabel("time (BTJD days)")
    for a in ax:
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


GALLERY = """<!doctype html><html><head><meta charset="utf-8"><title>Dip triage</title>
<style>body{font:14px system-ui;margin:16px;background:#fafafa}
.c{background:#fff;border:2px solid #ddd;border-radius:8px;margin:0 0 16px;padding:8px;max-width:1000px}
.c.keep{border-color:#2a9d3a}.c.junk{border-color:#c33;opacity:.45}.c.maybe{border-color:#d9a400}
.c.cur{box-shadow:0 0 0 3px #4a7bd8}img{width:100%}button{margin-right:6px}
#bar{position:sticky;top:0;background:#fafafa;padding:8px 0;z-index:2}</style></head><body>
<div id="bar"><b>Keys:</b> K keep, J junk, M maybe, arrows move &nbsp;
<button onclick="exp()">Export verdicts CSV</button> <span id="n"></span></div>
<div id="g"></div><script>
const D=__DATA__;let v={};try{v=JSON.parse(localStorage.getItem('v')||'{}')}catch(e){}
let i=0;const g=document.getElementById('g');
D.forEach((d,k)=>{const e=document.createElement('div');e.className='c';e.id='c'+k;
e.innerHTML=`<div><b>#${k+1} TIC ${d.tic}</b> &middot; ${d.info}</div><img loading=lazy src="${d.img}">
<div><button onclick="s(${k},'keep')">Keep</button><button onclick="s(${k},'maybe')">Maybe</button><button onclick="s(${k},'junk')">Junk</button></div>`;
g.appendChild(e)});
function paint(){D.forEach((d,k)=>{const e=document.getElementById('c'+k);e.className='c '+(v[d.tic]||'')+(k==i?' cur':'')});
document.getElementById('n').textContent=Object.keys(v).length+'/'+D.length+' reviewed'}
function s(k,x){v[D[k].tic]=x;try{localStorage.setItem('v',JSON.stringify(v))}catch(e){}i=Math.min(k+1,D.length-1);paint();
document.getElementById('c'+i).scrollIntoView({block:'start'})}
document.onkeydown=e=>{const m={k:'keep',j:'junk',m:'maybe'}[e.key.toLowerCase()];
if(m)s(i,m);else if(e.key=='ArrowDown'){i=Math.min(i+1,D.length-1);paint();document.getElementById('c'+i).scrollIntoView()}
else if(e.key=='ArrowUp'){i=Math.max(i-1,0);paint();document.getElementById('c'+i).scrollIntoView()}};
function exp(){const r=['tic,verdict',...Object.entries(v).map(x=>x.join(','))].join('\\n');
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([r]));a.download='verdicts.csv';a.click()}
paint();</script></body></html>"""


def write_gallery(items, path):
    Path(path).write_text(GALLERY.replace("__DATA__", json.dumps(items)))


def describe(r):
    return html.escape(
        f"{r['category']} | score {r['score']:.2f} | SNR {r['top_snr']:.1f} | "
        f"depth {r['top_depth']*1000:.2f} ppt | ~{r['top_duration_h']:.0f} h | "
        f"asym {r['top_asymmetry']:+.2f} | t0 {r['top_t0']:.3f} | Tmag {r.get('tmag', '')}")


def main():
    import lightkurve as lk
    from dips import analyse
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--top", type=int, default=300)
    a = ap.parse_args()

    res = Path(a.results)
    src = res / "new_candidates.csv"
    if not src.exists():
        src = res / "candidates.csv"
    df = pd.read_csv(src).head(a.top)
    (res / "plots").mkdir(exist_ok=True)
    items = []
    for i, (_, r) in enumerate(df.iterrows(), 1):
        if i % 25 == 0 or i == len(df):
            print(f"  plot {i}/{len(df)}", flush=True)
        try:
            lc = lk.read(r["file"], quality_bitmask="hard")
            summary, extras = analyse(lc)
            img = f"plots/TIC{int(r['tic'])}_s{int(r['sector'])}.png"
            plot_candidate(summary, extras, f"TIC {int(r['tic'])}  sector {int(r['sector'])}  "
                           + describe(r), res / img)
            items.append(dict(tic=int(r["tic"]), img=img, info=describe(r)))
        except Exception as e:
            print(f"  skipped {r['file']}: {e}")
    write_gallery(items, res / "triage.html")
    print(f"{len(items)} plots -> {res/'triage.html'}")


if __name__ == "__main__":
    main()
