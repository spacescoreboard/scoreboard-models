"""Weather Scoreboard future radar job.

Four times a day (see .github/workflows/futureradar.yml) this script:
  1. downloads NOAA's HRRR model (3 km, public domain), its newest 48-hour run (00, 06, 12 or 18 UTC), every hour:
     simulated radar (composite reflectivity, dBZ) and what kind of precipitation reaches the ground (rain, snow,
     sleet, freezing rain);
  2. puts each hour on the same high-detail grid as the HRRR snow and rain tiles (the lower 48 on a 0.03° grid,
     rows evenly spaced in Web Mercator), as one number per spot: the precipitation type and how strong the radar
     return is;
  3. saves, in out/fr/:
       hires.json                the grid, the hours and the run;
       hires/hrrr-fr-X-Y.bin     256 × 256 tiles, every hour, for zoomed-in maps;
       hrrr-fr.bin               the whole country at a fifth of the detail (about 10 miles), for zoomed-out maps;
       fr.zip                    all of the above in one file, which the website collects;
  4. leaves everything in out/fr/, which the workflow publishes to this repository's fr-data branch. The website
     collects fr.zip from there every 10 minutes, so nothing is sent to the site and no key is needed.

Each value (one byte): 0 = nothing; otherwise type × 50 + level, where type is 0 rain, 1 snow, 2 sleet,
3 freezing rain, 4 not reaching the ground (radar returns aloft), and level 1 to 50 is the radar return:
5 dBZ + (level − 1) × 1.5. Where the HRRR calls more than one type, the order is freezing rain, sleet, snow, rain.
Uses the helpers in models.py.
"""
import datetime as dt, gzip, io, json, math, os, sys, time, traceback, zipfile
import numpy as np
import models as M   # shared helpers: get, log, grib_proj, sampler, hires_axes, HI

log = M.log
FOUT = os.path.join(M.OUT, "fr"); os.makedirs(os.path.join(FOUT, "hires"), exist_ok=True)
HOURS = list(range(0, 49))
COARSE = 5   # the zoomed-out grid: 5 × 5 detailed cells per cell

def runs():
    """The newest 48-hour HRRR runs (00, 06, 12, 18 UTC), allowing about 2 hours for one to be published."""
    now = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=2)
    c = now.replace(minute=0, second=0, microsecond=0, hour=now.hour // 6 * 6)
    return [c - dt.timedelta(hours=6 * i) for i in range(3)]

def encode(refc, rain, snow, sleet, frz):
    """dBZ and the four yes/no type fields (blended between grid points, so 0 to 1) as one byte per spot."""
    lvl = np.clip(np.round((np.nan_to_num(refc, nan=-99) - 5) / 1.5) + 1, 0, 50).astype("int16")
    typ = np.full(lvl.shape, 4, dtype="int16")
    typ[rain >= 0.5] = 0; typ[snow >= 0.5] = 1; typ[sleet >= 0.5] = 2; typ[frz >= 0.5] = 3   # later wins: freezing rain first
    out = np.where(lvl >= 1, typ * 50 + lvl, 0).astype("u1")
    return out

def main():
    lats, lons = M.hires_axes(); R, K, T = len(lats), len(lons), M.HI["tile"]
    tlon, tlat = np.meshgrid(lons, lats)
    data = np.zeros((len(HOURS), R, K), dtype="u1"); used = None
    for cyc in runs():
        ymd, hh = cyc.strftime("%Y%m%d"), cyc.strftime("%H"); smp = None; held = None
        try:
            log(f"HRRR {ymd} {hh}Z: downloading 49 hours")
            for n, fh in enumerate(HOURS):
                url = ("https://nomads.ncep.noaa.gov/cgi-bin/filter_hrrr_2d.pl?dir=%2Fhrrr." + ymd + "%2Fconus"
                       f"&file=hrrr.t{hh}z.wrfsfcf{fh:02d}.grib2&var_REFC=on&var_CRAIN=on&var_CSNOW=on&var_CICEP=on&var_CFRZR=on"
                       "&lev_entire_atmosphere=on&lev_surface=on")
                blob = M.get(url, ok404=True)
                if not blob: raise RuntimeError(f"f{fh:02d} not available")
                la, lo, proj, msgs = M.grib_proj(blob); time.sleep(1)   # NOMADS asks for gentle use
                if smp is None: smp = M.sampler(dict(lat=la, lon=lo, proj=proj), tlat, tlon)
                f = {m["name"]: m["values"] for m in msgs}
                # names as pygrib gives them: refc, crain, csnow, cicep, cfrzr
                if "refc" not in f: raise RuntimeError(f"f{fh:02d}: no reflectivity")
                refc = smp(f["refc"])
                if "crain" not in f and "csnow" not in f:
                    # The hour-0 file has radar but no precipitation types: it borrows hour 1's (just below).
                    held = refc; continue
                types = [smp(f[k]) if k in f else np.zeros_like(refc) for k in ("crain", "csnow", "cicep", "cfrzr")]
                data[n] = encode(refc, *types)
                if held is not None: data[n - 1] = encode(held, *types); held = None
            used = cyc; break
        except Exception as e:
            log(f"HRRR {hh}Z: {type(e).__name__}: {str(e)[:200]}")
    if used is None:
        log("No HRRR run could be read."); sys.exit(1)
    # Detailed tiles, every hour in each file.
    files = []
    for ty in range(0, R, T):
        for tx in range(0, K, T):
            name = f"hrrr-fr-{tx // T}-{ty // T}.bin"
            open(os.path.join(FOUT, "hires", name), "wb").write(gzip.compress(np.ascontiguousarray(data[:, ty:ty + T, tx:tx + T]).tobytes(), 6))
            files.append("hires/" + name)
    # The whole country, coarser: in each 5 × 5 block, the strongest return (and its type).
    Rc, Kc = R // COARSE, K // COARSE
    blk = data[:, :Rc * COARSE, :Kc * COARSE].reshape(len(HOURS), Rc, COARSE, Kc, COARSE).transpose(0, 1, 3, 2, 4).reshape(len(HOURS), Rc, Kc, COARSE * COARSE)
    lvl = np.where(blk > 0, (blk.astype("int16") - 1) % 50 + 1, 0)
    coarse = np.take_along_axis(blk, lvl.argmax(axis=3)[..., None], axis=3)[..., 0]
    open(os.path.join(FOUT, "hrrr-fr.bin"), "wb").write(gzip.compress(np.ascontiguousarray(coarse).tobytes(), 6)); files.append("hrrr-fr.bin")
    my = lambda la: math.log(math.tan(math.pi / 4 + math.radians(la) / 2))
    y0, y1 = my(M.HI["n"]), my(M.HI["s"])
    s_c = math.degrees(2 * math.atan(math.exp(y0 + (Rc * COARSE) / R * (y1 - y0))) - math.pi / 2)   # bottom edge of the coarse grid
    e_c = M.HI["w"] + Kc * COARSE * (M.HI["e"] - M.HI["w"]) / K
    stamp = used.strftime("%Y%m%d%H")
    info = dict(M.HI, rows=R, stamp=stamp, steps=HOURS, sources=["hrrr"], runs={"hrrr": used.isoformat()}, made=dt.datetime.now(dt.timezone.utc).isoformat(),
                vars={"fr": {"type": "u8", "offset": 0}}, coarse=dict(w=M.HI["w"], e=e_c, s=s_c, n=M.HI["n"], rows=Rc, cols=Kc),
                encoding="0 = nothing; else type*50 + level; type 0 rain, 1 snow, 2 sleet, 3 freezing rain, 4 aloft; dBZ = 5 + (level-1)*1.5")
    json.dump(info, open(os.path.join(FOUT, "hires.json"), "w"))
    with zipfile.ZipFile(os.path.join(FOUT, "fr.zip"), "w", zipfile.ZIP_STORED) as z:   # the tiles are gzipped already
        z.write(os.path.join(FOUT, "hires.json"), "hires.json")
        for f in files: z.write(os.path.join(FOUT, f), f)
    json.dump({"stamp": stamp, "made": info["made"], "run": used.isoformat(), "size": os.path.getsize(os.path.join(FOUT, "fr.zip"))}, open(os.path.join(FOUT, "latest.json"), "w"))
    log(f"future radar: {stamp}, {len(files)} files, fr.zip {os.path.getsize(os.path.join(FOUT, 'fr.zip')) // 1024} KB")

if __name__ == "__main__":
    main()
