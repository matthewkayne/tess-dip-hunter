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
res = None
for server in ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu", "vizier.iucaa.in"]:
    try:
        v.VIZIER_SERVER = server
        res = v.query_region(c, radius=rad * u.arcsec)
        p(f"all-catalogue search via {server}")
        break
    except Exception as e:
        p(f"all-catalogue search failed on {server}: {str(e)[:120]}")
named = {"VSX": "B/vsx/vsx", "ATLAS variables": "J/AJ/156/241", "ASAS-SN variables": "II/366",
         "ZTF periodic variables": "J/ApJS/249/18", "Gaia DR3 vari classifier": "I/358/vclassre",
         "Gaia DR3 eclipsing binaries": "I/358/veb", "TESS EB catalogue": "J/ApJS/258/16",
         "CRTS variables": "J/ApJS/213/9", "WISE variables": "J/ApJS/256/40", "SIMBAD-like GCVS": "B/gcvs"}
ctrl = SkyCoord("03 08 10.13 +40 57 20.3", unit=(u.hourangle, u.deg))
for server in ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu"]:
    try:
        v.VIZIER_SERVER = server
        rc = v.query_region(ctrl, radius=10 * u.arcsec, catalog="B/vsx/vsx")
        p(f"CONTROL (Algol in VSX via {server}): {sum(len(t) for t in rc)} matches (should be 1 or more)")
        break
    except Exception as e:
        p(f"control on {server}: error {str(e)[:80]}")
p("\nNamed variable-star catalogues:")
for label, cat in named.items():
    for server in ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu"]:
        try:
            v.VIZIER_SERVER = server
            r = v.query_region(c, radius=rad * u.arcsec, catalog=cat)
            p(f"  {label} ({cat}): {sum(len(t) for t in r)} matches")
            for t in r:
                p(t[:3])
            break
        except Exception as e:
            p(f"  {label} ({cat}) on {server}: error {str(e)[:80]}")
if res is None:
    res = {}
p(f"VizieR tables with a source within {rad} arcsec: {len(res)}")
for name in (res.keys() if hasattr(res, "keys") else []):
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
        "SELECT TOP 5 * "
        f"FROM gaiadr4.gaia_source WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE({ra},{dec},{rad/3600}))").get_results()
    p("\nGaia DR4 sources within radius:", len(j))
    for col in ["source_id", "phot_g_mean_mag", "ruwe", "phot_variable_flag", "non_single_star", "has_epoch_photometry"]:
        if col in j.colnames:
            p("   ", col, list(j[col]))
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
