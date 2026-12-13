"""Every VizieR table and SIMBAD entry within a radius of a position."""
import sys, os
from astroquery.vizier import Vizier
from astroquery.simbad import Simbad
import astropy.units as u
from astropy.coordinates import SkyCoord
ra, dec, rad = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
c = SkyCoord(ra, dec, unit="deg")
os.makedirs("inspect/catcheck", exist_ok=True)
out = open("inspect/catcheck/report.txt", "w")
def p(*a):
    print(*a); print(*a, file=out)
v = Vizier(columns=["*", "_r"], row_limit=20)
res = v.query_region(c, radius=rad * u.arcsec)
p(f"VizieR tables with a source within {rad} arcsec: {len(res)}")
for name in res.keys():
    t = res[name]
    try:
        desc = t.meta.get("description", "")
    except Exception:
        desc = ""
    p(f"\n== {name}  ({len(t)} rows)  {desc}")
    cols = [x for x in t.colnames][:14]
    p(t[cols][:3])
try:
    s = Simbad.query_region(c, radius=rad * u.arcsec)
    p("\nSIMBAD:", s)
except Exception as e:
    p("SIMBAD error", e)
