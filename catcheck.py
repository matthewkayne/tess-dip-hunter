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

# Gaia DR4 variability tables (released 2 Dec 2026)
try:
    from astroquery.gaia import Gaia
    tabs = [t.name for t in Gaia.load_tables(only_names=True)]
    dr4 = sorted(t for t in tabs if t.startswith("gaiadr4."))
    p("\nGaia DR4 tables available:", len(dr4))
    p([t for t in dr4 if "vari" in t or "nss" in t])
    j = Gaia.launch_job(
        "SELECT TOP 5 source_id, ra, dec, phot_g_mean_mag, ruwe, phot_variable_flag, non_single_star "
        f"FROM gaiadr4.gaia_source WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE({ra},{dec},{rad/3600}))").get_results()
    p("\nGaia DR4 sources within radius:\n", j)
    for sid in j["source_id"]:
        for t in [x for x in dr4 if x.startswith("gaiadr4.vari") or x.startswith("gaiadr4.nss")]:
            try:
                r = Gaia.launch_job(f"SELECT * FROM {t} WHERE source_id={int(sid)}").get_results()
                p(f"  {t} source {sid}: {len(r)} rows")
                if len(r):
                    p(r)
            except Exception as e:
                p(f"  {t}: error {str(e)[:100]}")
except Exception as e:
    p("Gaia DR4 check error:", str(e)[:300])
out.close()
