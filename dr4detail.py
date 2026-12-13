import os
from astroquery.gaia import Gaia
sid = 4879180296770956416
os.makedirs("inspect/catcheck", exist_ok=True)
out = open("inspect/catcheck/dr4detail.txt", "w")
def p(*a):
    print(*a); print(*a, file=out)
for t in ["vari_classifier_result", "vari_rotation_modulation", "vari_unsupervised", "vari_summary"]:
    for attempt in range(3):
        try:
            r = Gaia.launch_job_async(f"SELECT * FROM gaiadr4.{t} WHERE source_id={sid}").get_results()
            p(f"\n== gaiadr4.{t}: {len(r)} rows")
            for row in r:
                for c in r.colnames:
                    v = row[c]
                    s = str(v)
                    if s not in ("--", "nan", "") and len(s) < 200:
                        p(f"  {c} = {s}")
            break
        except Exception as e:
            p(f"{t} attempt {attempt}: {str(e)[:150]}")
try:
    r = Gaia.launch_job_async(f"SELECT designation, source_id, phot_variable_flag, phot_g_mean_mag FROM gaiadr4.gaia_source WHERE source_id={sid}").get_results()
    p("\n", r)
except Exception as e:
    p("designation error", str(e)[:150])
out.close()
