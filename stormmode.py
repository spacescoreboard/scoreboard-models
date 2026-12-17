"""Weather Scoreboard storm mode: fresher NWS and HRRR forecasts while a storm is coming.

The Forecast models job runs twice a day. The NWS forecast grids change through the day and the HRRR runs every hour,
and they're the best guide to timing for a storm a day or two away, so while there's a storm card (cards.py) this job
runs every 3 hours (see .github/workflows/stormmode.yml) and:
  1. downloads the NWS forecast grids and the newest HRRR run (the same readers as models.py), lined up with the clock
     of the latest Forecast models run, so they sit on the map beside the American, European and Canadian;
  2. sends their map grids to the website (/wp-json/wis/v1/models/refresh), which swaps them in for the NWS and HRRR
     and keeps everything else from that run, together with each city's gusts and freezing rain from the fresh NWS and
     HRRR, and for the cities on the storm cards, when the snow or rain starts, is heaviest and ends, from the HRRR's
     hour-by-hour forecast (the newest 48-hour run, every hour, just the storm areas);
  3. republishes GitHub Pages: the high-detail (2-mile) NWS and HRRR tiles made new, and the latest run's delivery
     folder copied over unchanged, with the refreshed grids beside it (refresh/) for the site to collect itself when
     GitHub can't reach it.

It never sends city forecasts, so the Model Scoreboard keeps grading each model run as it was made.

It does nothing when there's no storm card, or when the Forecast models job ran less than 100 minutes ago. Run it by
hand from the Actions tab with "force" to refresh even with no storm.
"""
import datetime as dt, hashlib, json, os, shutil, sys, time, traceback
import requests
import models as M

log = M.log
FORCE = os.environ.get("STORM_FORCE", "false").lower() == "true"
FRESH = 100 * 60   # a models run this recent: nothing to refresh

def repo_parts():
    repo = os.environ.get("GITHUB_REPOSITORY", "spacescoreboard/scoreboard-models")
    return repo.split("/")[0], repo.split("/")[1]

def folder():
    key = os.environ.get("WIS_MODELS_KEY", "")
    return "d-" + hashlib.sha256(("wis-delivery:" + key).encode()).hexdigest()[:24] if key else "delivery"

def pages_base():
    owner, name = repo_parts()
    return f"https://{owner.lower()}.github.io/{name}/"

def storm_cards():
    """Storm cards whose storm isn't over (not test cards), from the ensemble job's ens-data branch: the cards."""
    owner, name = repo_parts()
    blob = M.get(f"https://raw.githubusercontent.com/{owner}/{name}/ens-data/cards/cards.json?t={int(time.time())}", tries=2, timeout=30, ok404=True)
    if not blob: return []
    now = dt.datetime.now(dt.timezone.utc)
    out = []
    for c in json.loads(blob).get("cards", []):
        try:
            if not c.get("test") and dt.datetime.fromisoformat(c["window"][1]) > now: out.append(c)
        except Exception:
            pass
    return out

def main():
    cards = storm_cards()
    log("storm cards:", ", ".join(c["featured"]["name"] for c in cards) or "none", "(forced)" if FORCE else "")
    if not cards and not FORCE:
        log("No storm coming: nothing to do."); return
    base = pages_base() + folder() + "/"
    listed = json.loads(M.get(base + "latest.json?t=" + str(int(time.time())), tries=3, timeout=60) or b"null")
    if not listed or not listed.get("stamp"):
        log("No Forecast models run on GitHub Pages to refresh."); sys.exit(1)
    made = dt.datetime.fromisoformat(listed["made"])
    age = (dt.datetime.now(dt.timezone.utc) - made).total_seconds()
    if age < FRESH and not FORCE:
        log(f"The Forecast models run is {age / 60:.0f} minutes old: nothing to refresh."); return
    stamp = listed["stamp"]
    start = dt.datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
    M.ALIGN_START = start
    log(f"refreshing the NWS and HRRR on the {stamp} run ({age / 3600:.1f} hours old)")

    fresh = {}
    for key, fn in (("nws", M.nws), ("hrrr", M.hrrr)):
        if not M.budget(10): break
        try:
            t0 = time.time(); fresh[key] = fn(start); log(f"{key}: ok in {time.time() - t0:.0f}s, run {fresh[key]['run']:%Y-%m-%d %H:%MZ}")
        except Exception as e:
            log(f"{key}: skipped this time: {type(e).__name__}: {str(e)[:200]}")
    M.DEADLINE = None
    if not fresh:
        log("Neither the NWS nor the HRRR could be downloaded."); sys.exit(1)

    grids = {}
    for key, md in fresh.items():
        grids.update(M.export_grids(md, key))
    runs = {k: md["run"].isoformat() for k, md in fresh.items()}
    note = {"made": dt.datetime.now(dt.timezone.utc).isoformat(), "stamp": stamp, "runs": runs, "grids": sorted(grids)}

    # Wind gusts and freezing rain from the fresh NWS and HRRR, and hour-by-hour timing (the HRRR, every hour) for the
    # cities on the storm cards.
    extras = {"made": note["made"], "runs": runs, "wind_ice": {}, "timing": {}}
    try:
        pts = {k: M.city_series(md) for k, md in fresh.items()}
        extras["wind_ice"] = M.wind_ice(pts, {k: start for k in fresh}, dt.datetime.now(dt.timezone.utc))
    except Exception:
        log("wind and ice failed:", traceback.format_exc()[-300:])
    try:
        places, kind = [], {}
        for c in cards:
            for r in c.get("cities", []):
                if r.get("tier") != "Unlikely" and r["k"] not in kind: places.append(r); kind[r["k"]] = c["var"]
        hours, hrun = M.hrrr_hourly(places)
        for k, ser in hours.items():
            t = M.hourly_timing(ser, kind[k])
            if t: t["var"] = kind[k]; t["run"] = hrun.isoformat(); extras["timing"][k] = t
        log(f"hourly timing: {len(extras['timing'])} of {len(places)} cities")
    except Exception:
        log("hourly timing failed:", traceback.format_exc()[-300:])
    note["extras"] = extras

    # 1. Straight to the site.
    url, skey = os.environ.get("SITE_URL", "").rstrip("/"), os.environ.get("WIS_MODELS_KEY", "")
    sent = False
    if url and skey and M.site_ok():
        try:
            files = {n.replace(".", "_"): (n, open(p, "rb"), "application/octet-stream") for n, p in grids.items()}
            r = requests.post(url + "/wp-json/wis/v1/models/refresh", headers={**M.UA, "X-WIS-Key": skey},
                              data={"meta": json.dumps(note)}, files=files, timeout=(15, 180))
            log("sent to the site:", r.status_code, r.text[:300]); sent = r.status_code == 200
        except Exception as e:
            log("sending to the site failed:", type(e).__name__)

    # 2. GitHub Pages: the latest run's delivery copied over unchanged, the refresh beside it, new high-detail tiles.
    pages = os.path.join(M.OUT, "pages"); shutil.rmtree(pages, ignore_errors=True)
    d = os.path.join(pages, folder()); os.makedirs(os.path.join(d, "refresh"), exist_ok=True)
    names = ["latest.json", "meta.json", "points.json.gz"] + list(listed.get("grids", [])) + list(listed.get("files", []))
    for n in names:
        blob = M.get(base + n, tries=3, timeout=180)
        if blob is None:
            log(f"couldn't copy {n} from GitHub Pages: not republishing (the site still got the refresh directly)" if sent else f"couldn't copy {n}: not republishing")
            shutil.rmtree(pages, ignore_errors=True); return
        open(os.path.join(d, n), "wb").write(blob)
    for n, p in grids.items(): shutil.copy(p, os.path.join(d, "refresh", n))
    json.dump(note, open(os.path.join(d, "refresh", "refresh.json"), "w"))
    try:
        M.export_hires(fresh, stamp)
    except Exception:
        log("high-detail tiles failed:", traceback.format_exc()[-400:])
    open(os.path.join(pages, "index.html"), "w").write("<!doctype html><title>Weather Scoreboard model data</title><p>Map data for <a href=\"https://www.weatherscoreboard.com/models/\">WeatherScoreboard.com/models</a>.</p>"
        "<p>These files are published for WeatherScoreboard.com and aren't offered for reuse. Images © Weather Scoreboard. Underlying data: NOAA (public domain); "
        "ECMWF IFS forecast data © ECMWF, CC BY 4.0; contains information licenced under the Data Server End-use Licence of Environment and Climate Change Canada.</p>")
    log(f"GitHub Pages ready: {len(names)} files carried over, {len(grids)} refreshed grids, new high-detail tiles")

if __name__ == "__main__":
    main()
