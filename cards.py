"""Weather Scoreboard storm cards.

Run at the end of the Ensembles job (ensembles.py calls make()). When a storm is coming, this makes a "storm card" for
the area it hits most: a map of the chance of the storm's amount (3 inches of snow, 2 inches of rain, ...), a label for
each city with its chance, likely amount and hours, a featured city, three short panels and what each model says.

Where the numbers come from:
  chances and amounts   the two ensembles just downloaded (European ENS and American GEFS), their totals over the next
                        3 days from their run;
  timing and the models the latest Forecast models run (American, European, Canadian, NWS, HRRR), read from the copy
                        that job publishes on GitHub Pages.

Each card is drawn in three sizes: feed (1080 x 1350, Instagram and Facebook), story (1080 x 1920, Stories, Reels,
Shorts) and wide (1200 x 630, the picture shown when a link is shared). The files and cards.json go to out/ens/cards/,
published with the ensemble odds on the ens-data branch; the website collects them, and a card goes on the site only
after it's approved there.

At most three cards a run: up to two snow areas at least 800 km apart, and one heavy-rain area.
"""
import datetime as dt, gzip, hashlib, json, math, os, re, traceback
from zoneinfo import ZoneInfo
import numpy as np
import requests
import models as M

log = M.log
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(M.OUT, "ens", "cards")
GEO = os.environ.get("CARD_GEO", os.path.join(M.OUT, "geo"))
TEST = os.environ.get("CARD_TEST", "") == "1"   # draws "MOCKUP" on the card (sample data)
FORCE = os.environ.get("CARD_FORCE", "") == "true"   # with no real storm, a test card from real data (never shown on the site); real storms still get normal cards
WINDOW = 72                                     # hours after the ensembles' run
INK, SLATE, WATER, LAND, PAPER, GOLD = "#14233A", "#4A5A70", "#CFE0EE", "#EEF2F6", "#F7F9FB", "#F2B134"
TEAM = {"gfs": ("American", "#D55E00"), "ecmwf": ("European", "#0072B2"), "gem": ("Canadian", "#009E73"),
        "nws": ("NWS", "#CC79A7"), "hrrr": ("HRRR", "#5B6B80")}
TIERS = [(75, "Best shot", "#C2378F"), (45, "Good shot", "#6A51A3"), (20, "Some chance", "#2171B5"), (0, "Unlikely", "#5B6B80")]
LEV = [10, 30, 50, 70, 90, 101]
SNOW_COL = ["#C6DBEF", "#6BAED6", "#2171B5", "#6A51A3", "#C2378F"]
RAIN_COL = ["#ADDDA3", "#41AB5D", "#1D91C0", "#253494", "#B0358B"]

ZONES = {"America/New_York": "CT DE FL GA MA MD ME NC NH NJ NY OH PA RI SC VA VT WV DC MI",
         "America/Indiana/Indianapolis": "IN", "America/Kentucky/Louisville": "KY",
         "America/Chicago": "AL AR IA IL KS LA MN MO MS ND NE OK SD TN TX WI",
         "America/Denver": "CO MT NM UT WY ID", "America/Phoenix": "AZ",
         "America/Los_Angeles": "CA NV OR WA"}
STATE_TZ = {s: z for z, ss in ZONES.items() for s in ss.split()}
TZ_ABBR = {"America/New_York": "ET", "America/Indiana/Indianapolis": "ET", "America/Kentucky/Louisville": "ET",
           "America/Chicago": "CT", "America/Denver": "MT", "America/Phoenix": "MT", "America/Los_Angeles": "PT"}

# ---------------------------------------------------------------- inputs
def load_points():
    """The latest Forecast models run's city forecasts, from its GitHub Pages delivery (or CARD_POINTS, a local file)."""
    p = os.environ.get("CARD_POINTS")
    if p: blob = open(p, "rb").read()
    else:
        key = os.environ.get("WIS_MODELS_KEY", ""); repo = os.environ.get("GITHUB_REPOSITORY", "")
        if not key or "/" not in repo: log("cards: no WIS_MODELS_KEY or repository; can't find the models run"); return None
        folder = "d-" + hashlib.sha256(("wis-delivery:" + key).encode()).hexdigest()[:24]
        url = f"https://{repo.split('/')[0].lower()}.github.io/{repo.split('/')[1]}/{folder}/points.json.gz"
        blob = M.get(url, tries=3, timeout=120)
        if not blob: log("cards: the models run's city forecasts aren't on GitHub Pages"); return None
    if blob[:2] == b"\x1f\x8b": blob = gzip.decompress(blob)
    pj = json.loads(blob)
    pj["runs"] = {k: dt.datetime.fromisoformat(v) for k, v in pj.get("runs", {}).items()}
    return pj

def geo_file(name, url):
    os.makedirs(GEO, exist_ok=True); p = os.path.join(GEO, name)
    if not os.path.exists(p):
        blob = M.get(url, tries=3, timeout=180)
        if not blob: return None
        open(p, "wb").write(blob)
    return p

def topo_lines(path, obj):
    """Arcs of a TopoJSON object (us-atlas) as lon/lat arrays: every border once."""
    t = json.load(open(path)); sc, tl = t["transform"]["scale"], t["transform"]["translate"]; arcs = []
    for arc in t["arcs"]:
        x = y = 0; pts = []
        for dx, dy in arc: x += dx; y += dy; pts.append((x * sc[0] + tl[0], y * sc[1] + tl[1]))
        arcs.append(np.array(pts))
    used = set()
    def walk(g):
        if isinstance(g, list):
            for v in g: walk(v)
        elif isinstance(g, int): used.add(g if g >= 0 else ~g)
    for g in t["objects"][obj]["geometries"]: walk(g.get("arcs", []))
    return [arcs[i] for i in sorted(used)]

def ne_polys(path, keep=lambda p: True):
    out = []
    for f in json.load(open(path))["features"]:
        if not keep(f["properties"]): continue
        g = f["geometry"]; parts = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for part in parts: out.append(np.array(part[0]))
    return out

GEOCACHE = {}
def geography():
    if GEOCACHE: return GEOCACHE
    ne = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
    us = "https://cdn.jsdelivr.net/npm/us-atlas@3/"
    land = geo_file("ne_10m_land.geojson", ne + "ne_10m_land.geojson")
    lakes = geo_file("ne_10m_lakes.geojson", ne + "ne_10m_lakes.geojson")
    states = geo_file("states-10m.json", us + "states-10m.json")
    counties = geo_file("counties-10m.json", us + "counties-10m.json")
    GEOCACHE["land"] = ne_polys(land) if land else []
    GEOCACHE["lakes"] = ne_polys(lakes, lambda p: (p.get("scalerank") or 9) <= 4) if lakes else []
    GEOCACHE["states"] = topo_lines(states, "states") if states else []
    GEOCACHE["counties"] = topo_lines(counties, "counties") if counties else []
    return GEOCACHE

# ---------------------------------------------------------------- numbers
def members_at(got, var, la, lo):
    """Every ensemble run's total at a city over the next WINDOW hours (both ensembles pooled)."""
    out = []
    for e in got.values():
        if not M.in_grid(e, la, lo): continue
        i, j = M.nearest(e, la, lo); out.extend(float(x) for x in e[var][WINDOW][:, i, j])
    return np.array(out)

def chance_of(mem, thr):
    return float((mem >= thr).mean() * 100) if len(mem) else 0.0

def tier_of(c):
    for lo, name, col in TIERS:
        if c >= lo: return name, col

def amount_range(mem, var):
    if not len(mem): return None, None, "no data"
    lo, hi = np.percentile(mem, 25), np.percentile(mem, 75)
    if var == "snow":
        lo, hi = int(math.floor(lo + 0.3)), int(math.ceil(hi - 0.3))
        if hi < 1: return lo, hi, "Under 1 in"
        if hi == 1 and lo == 0: return lo, hi, "Up to 1 in"
        if hi <= lo: return lo, hi, f"About {hi} in"
        return lo, hi, f"{lo}–{hi} in"
    lo, hi = math.floor(lo * 2 + 0.3) / 2, math.ceil(hi * 2 - 0.3) / 2
    f = lambda v: f"{v:g}".replace(".5", "½") if v != 0.5 else "½"
    if hi < 0.5: return lo, hi, "Under ½ in"
    if hi <= lo: return lo, hi, f"About {f(hi)} in"
    return lo, hi, f"{f(lo)}–{f(hi)} in"

def model_track(points, model, ck, idx, start):
    """A model's running total (idx 1 rain, 2 snow) at a city, on a 3-hourly clock from `start` to start+WINDOW (absolute
    times), relative to `start`. None where the model has no forecast."""
    rows = points["cities"].get(model, {}).get(ck); run = points["runs"].get(model)
    if not rows or run is None: return None
    hrs = np.array([run.timestamp() / 3600 + s for s in points["steps"]], dtype=float)
    vals = np.array([np.nan if r[idx] is None else r[idx] for r in rows], dtype=float)
    ok = ~np.isnan(vals)
    if ok.sum() < 3: return None
    hrs, vals = hrs[ok], vals[ok]
    t = start.timestamp() / 3600 + np.arange(0, WINDOW + 1, 3)
    out = np.interp(t, hrs, vals, left=np.nan, right=np.nan)
    if np.isnan(out[0]): out = out - np.nanmin(out) if np.isfinite(np.nanmin(out)) else out
    else: out = out - out[0]
    return out

def timing(points, ck, var, start):
    """When it falls at a city: (start, end, heaviest start, heaviest end) as datetimes, from the models' average."""
    idx = 2 if var == "snow" else 1
    tr = [model_track(points, m, ck, idx, start) for m in ("gfs", "ecmwf", "gem", "nws", "hrrr")]
    tr = [t for t in tr if t is not None]
    if not tr: return None
    inc = np.nanmean(np.stack([np.diff(t) for t in tr]), axis=0); inc = np.nan_to_num(inc)
    step = 0.15 if var == "snow" else 0.04
    wet = np.where(inc >= step)[0]
    if not len(wet): return None
    peak = int(np.argmax(np.convolve(inc, [1, 1], "valid"))) if len(inc) > 1 else 0
    wet = set(int(w) for w in wet)
    lo = hi = min(wet, key=lambda w: abs(w - peak))   # the block of 3-hour periods around the peak (gaps up to 3 hours)
    while lo - 1 in wet or lo - 2 in wet: lo = lo - 1 if lo - 1 in wet else lo - 2
    while hi + 1 in wet or hi + 2 in wet: hi = hi + 1 if hi + 1 in wet else hi + 2
    T = lambda k: start + dt.timedelta(hours=3 * k)
    return T(lo), T(hi + 1), T(peak), T(peak + 2)

def model_totals(points, ck, var, start, t0, t1):
    idx = 2 if var == "snow" else 1; out = {}
    for m in ("gfs", "ecmwf", "gem", "nws", "hrrr"):
        tr = model_track(points, m, ck, idx, start)
        if tr is None: continue
        a, b = int((t0 - start).total_seconds() // 10800), int(math.ceil((t1 - start).total_seconds() / 10800))
        a, b = max(0, a), min(len(tr) - 1, b)
        if np.isnan(tr[a]) or np.isnan(tr[b]): continue
        out[m] = max(0.0, float(tr[b] - tr[a]))
    return out

# ---------------------------------------------------------------- words
def hr(t):
    h = t.hour; return f"{(h % 12) or 12} {'AM' if h < 12 else 'PM'}"
def span(a, b, day=True, sep=" – "):
    """'Mon 1 PM – 7 PM', or 'Mon 1 PM – Tue 7 AM' across midnight (after 5 AM: overnight to early morning is one night)."""
    d = a.strftime("%a ") if day else ""
    if b.date() != a.date() and (b.hour >= 5 or b - a >= dt.timedelta(hours=20)) and not (b.hour == 0 and b.minute == 0):
        return f"{a.strftime('%a')} {hr(a)}{sep}{b.strftime('%a')} {hr(b)}"
    return f"{d}{hr(a)}{sep}{hr(b)}"
def part_of_day(t):
    h = t.hour
    return "morning" if 5 <= h < 12 else "afternoon" if 12 <= h < 17 else "evening" if 17 <= h < 21 else "night"
def when_phrase(a, b):
    pa = part_of_day(a); day = a.strftime("%A")
    if pa == "night" and a.hour < 5: day = (a - dt.timedelta(days=1)).strftime("%A")
    if b.date() != a.date() and b.hour >= 5 and pa != "night": return f"{day} {pa} into {b.strftime('%A')}"
    if b.date() != a.date() and b.hour >= 5: return f"{day} night into {b.strftime('%A')}"
    return f"{day} {pa}"
def thr_text(var, thr):
    if var == "snow": return f"{thr:g} inch{'es' if thr != 1 else ''}"
    return f"{thr:g} inch{'es' if thr != 1 else ''} of rain"

def headline(var, thr, city, hi, key, lat=40):
    h = int(hashlib.md5(key.encode()).hexdigest(), 16)
    if var == "snow":
        if thr >= 6 or (hi or 0) >= 8: opts = [f"Heavy snow aims at {city}", f"{city} in line for a big snow"]
        elif thr <= 1 and lat < 37: opts = [f"Rare snow chance for {city}", f"Snow could reach {city}"]
        elif thr <= 1: opts = [f"Some snow for {city}", f"{city} gets a little snow"]
        else: opts = [f"{city}'s turn for snow", f"Snow on the way for {city}"]
    else:
        opts = [f"Soaking rain aims at {city}", f"Heavy rain on the way for {city}"]
    return opts[h % len(opts)]

def panels(var, thr, feat, labeled, tz):
    a, b, pa, pb = feat["t"]
    top = sorted([c for c in labeled if c["hi"] is not None], key=lambda c: -(c["lo"] + c["hi"]))[:2]
    most = f"Most from {top[0]['name']}\nto {top[1]['name']}" if len(top) == 2 else f"Most in {feat['name']}"
    p1 = ("HOW MUCH", "#2171B5" if var == "snow" else "#1D91C0", feat["range"].replace(" in", " inches").replace("About", "About"), most)
    p2 = ("WHEN", "#6A51A3" if var == "snow" else "#253494", span(a, b, sep="–"), f"Heaviest {hr(pa)} – {hr(pb)}")
    rush = None
    for t in (a + dt.timedelta(hours=h) for h in range(0, int((b - a).total_seconds() // 3600) + 1)):
        if t.weekday() < 5 and (6 <= t.hour < 9 or 16 <= t.hour < 18): rush = t; break
    if var == "snow":
        if rush: big = f"Slow {rush.strftime('%a')} {'AM' if rush.hour < 12 else 'PM'} drive"; small = "Snowy roads during\nthe commute"
        elif part_of_day(pa) in ("night", "evening"): big = "Snowy roads tonight" if (pa - feat["now"]).total_seconds() < 18 * 3600 else f"Snowy {pa.strftime('%a')} night roads"; small = "Plows catch up\nafter it ends"
        else: big = f"Snowy {pa.strftime('%a')} roads"; small = "Allow extra time\non the roads"
        p3 = ("TRAVEL", "#C2378F", big, small)
    else:
        p3 = ("FLOODING", "#B0358B", "Watch low spots", "Never drive through\nflooded roads")
    return [p1, p2, p3]

# ---------------------------------------------------------------- drawing
FONTS_OK = False
def fonts():
    global FONTS_OK
    from matplotlib import font_manager as fm
    if not FONTS_OK:
        for f in ("AtkinsonHyperlegible-Regular.ttf", "AtkinsonHyperlegible-Bold.ttf", "BricolageGrotesque-ExtraBold.ttf"):
            p = os.path.join(HERE, "fonts", f)
            if os.path.exists(p): fm.fontManager.addfont(p)
        FONTS_OK = True
    return "Atkinson Hyperlegible", "Bricolage Grotesque"

def fit(t, maxw_px, minsize=10):
    """Shrink a text until it's no wider than maxw_px."""
    r = t.figure.canvas.get_renderer()
    while t.get_window_extent(r).width > maxw_px and t.get_fontsize() > minsize: t.set_fontsize(t.get_fontsize() - 1)
    return t.get_fontsize()

def draw_map(fig, rect_px, W, H, card, field, LO, LA, tr, half_w, labels=True, callout=True, big=1.0):
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Polygon as MPoly, FancyBboxPatch, Rectangle
    BODY, HEAD = fonts(); g = geography()
    x, y, w, h = rect_px
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H]); ax.set_axis_off()
    cx, cy = tr.transform(card["center"][1], card["center"][0]); half_h = half_w * h / w
    X0, X1, Y0, Y1 = cx - half_w, cx + half_w, cy - half_h, cy + half_h
    ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1)
    def inview(r, pad=200): x_, y_ = tr.transform(r[:, 0], r[:, 1]); return (x_.max() > X0 - pad and x_.min() < X1 + pad and y_.max() > Y0 - pad and y_.min() < Y1 + pad), x_, y_
    ax.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, color=WATER, zorder=0))
    for r in g["land"]:
        ok, x_, y_ = inview(r)
        if ok: ax.add_patch(MPoly(np.column_stack([x_, y_]), closed=True, facecolor=LAND, edgecolor="none", zorder=1))
    col = SNOW_COL if card["var"] == "snow" else RAIN_COL
    GX, GY = tr.transform(LO, LA)
    ax.contourf(GX, GY, np.ma.masked_less(field, 10), levels=LEV, cmap=ListedColormap(col), norm=BoundaryNorm(LEV, 5), alpha=0.88, zorder=2)
    for r in g["counties"]:
        ok, x_, y_ = inview(r, 50)
        if ok: ax.plot(x_, y_, color="white", lw=0.6, alpha=0.6, zorder=3)
    for r in g["lakes"]:
        ok, x_, y_ = inview(r)
        if ok: ax.add_patch(MPoly(np.column_stack([x_, y_]), closed=True, facecolor=WATER, edgecolor="#9DB3C7", lw=0.6, zorder=4))
    for r in g["states"]:
        ok, x_, y_ = inview(r, 50)
        if ok: ax.plot(x_, y_, color="#5B6B80", lw=1.3, zorder=5)
    ax.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fill=False, ec="#D3DEE9", lw=1, zorder=20))
    rend = fig.canvas.get_renderer()
    taken = []   # boxes (display pixels) already used: the callout, dots, labels
    def overlaps(bb):
        return any(not (bb.x1 < t.x0 or bb.x0 > t.x1 or bb.y1 < t.y0 or bb.y0 > t.y1) for t in taken)
    axbb = ax.get_window_extent(rend)
    feat = card["featured"]
    fx, fy = tr.transform(feat["lon"], feat["lat"])
    # The featured city's box: the corner with the fewest cities and least storm in it.
    if callout:
        from matplotlib.transforms import Bbox
        bw, bh = min(0.56, 560 * big / w), min(0.30, 205 * big / h)
        xs_, ys_ = {"l": 0.03, "c": 0.5 - bw / 2, "r": 0.97 - bw}, {"b": 0.035, "m": 0.5 - bh / 2, "t": 0.965 - bh}
        corners = {v + h_: (xs_[h_], ys_[v]) for v in "btm" for h_ in "lcr" if (v, h_) != ("m", "c")}
        def cost(k):
            ox, oy = corners[k]; a0, a1 = X0 + ox * (X1 - X0), X0 + (ox + bw) * (X1 - X0); b0, b1 = Y0 + oy * (Y1 - Y0), Y0 + (oy + bh) * (Y1 - Y0)
            m = (GX >= a0) & (GX <= a1) & (GY >= b0) & (GY <= b1); s = float(np.nan_to_num(field[m]).mean()) if m.any() else 0
            n = 0
            for c in card["cities"]:   # a city in the storm under the box costs much more than one it misses
                x_, y_ = tr.transform(c["lon"], c["lat"])
                if a0 - 25 <= x_ <= a1 + 25 and b0 - 25 <= y_ <= b1 + 25: n += 300 if c["tier"] != "Unlikely" else 40
                elif a0 - 90 <= x_ <= a1 + 90 and b0 - 90 <= y_ <= b1 + 90: n += 40 if c["tier"] != "Unlikely" else 5
            inside = a0 - 30 <= fx <= a1 + 30 and b0 - 30 <= fy <= b1 + 30
            return s + n + (5000 if inside else 0) + {"b": 0, "t": 5, "m": 12}[k[0]] + (0 if k[1] != "c" else 3)
        k = min(corners, key=cost); ox, oy = corners[k]
        ax.add_patch(FancyBboxPatch((ox, oy), bw, bh, transform=ax.transAxes, boxstyle="round,pad=0,rounding_size=0.015", fc=INK, ec=GOLD, lw=3, zorder=30))
        tx = ox + 0.025 * 1000 / w
        t1 = ax.text(tx, oy + bh * 0.70, f"{feat['name'].upper()}: {feat['tier'].upper()}", transform=ax.transAxes, fontfamily=HEAD, fontweight="heavy", fontsize=25 * big, color=GOLD, zorder=31, va="center")
        fit(t1, bw * w - 40)
        ax.text(tx, oy + bh * 0.42, f"{feat['range']}  ·  {feat['chance']:.0f}% chance of {card['thr']:g}\"+", transform=ax.transAxes, fontfamily=BODY, fontweight="bold", fontsize=19 * big, color="white", zorder=31, va="center")
        ax.text(tx, oy + bh * 0.17, f"Heaviest {hr(feat['t'][2])} – {hr(feat['t'][3])}", transform=ax.transAxes, fontfamily=BODY, fontsize=17 * big, color="#C9D6E3", zorder=31, va="center")
        cb = Bbox.from_extents(axbb.x0 + ox * axbb.width - 8, axbb.y0 + oy * axbb.height - 8, axbb.x0 + (ox + bw) * axbb.width + 8, axbb.y0 + (oy + bh) * axbb.height + 8)
        taken.append(cb)
        # line from the box to the city
        fxa, fya = ax.transAxes.inverted().transform(ax.transData.transform((fx, fy)))
        ex = min(max(fxa, ox + 0.04), ox + bw - 0.04); ey = oy + bh if fya > oy + bh else oy if fya < oy else oy + bh / 2
        if oy <= fya <= oy + bh: ex = ox + bw if fxa > ox + bw else ox
        ax.annotate("", xy=(fx, fy), xytext=(ex, ey), textcoords="axes fraction", zorder=8, arrowprops=dict(arrowstyle="-", color=GOLD, lw=2.5, shrinkB=13))
    ax.plot(fx, fy, "o", ms=24, mfc="none", mec=GOLD, mew=3.5, zorder=9)
    ax.plot(fx, fy, "o", ms=8, color="white", mec=INK, mew=2.2, zorder=9)
    from matplotlib.transforms import Bbox
    p = ax.transData.transform((fx, fy)); taken.append(Bbox.from_extents(p[0] - 16, p[1] - 16, p[0] + 16, p[1] + 16))
    for c in card["cities"]:
        if c["k"] == feat["k"] or not c.get("show"): continue
        p = ax.transData.transform(tr.transform(c["lon"], c["lat"])); taken.append(Bbox.from_extents(p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7))
    halo = [pe.withStroke(linewidth=4, foreground="white")]
    placed = []
    if labels:
        offs = [(0, 46), (0, -58), (100, 22), (-100, 22), (95, -40), (-95, -40), (70, 62), (-70, 62), (0, 90), (0, -95)]
        for c in card["cities"]:
            if c["k"] == feat["k"] or not c.get("show"): continue
            xy = tr.transform(c["lon"], c["lat"]); p = ax.transData.transform(xy)
            if not (axbb.x0 + 14 < p[0] < axbb.x1 - 14 and axbb.y0 + 14 < p[1] < axbb.y1 - 14): continue   # off this size's map
            kw = dict(xy=xy, textcoords="offset points", ha="center", va="center", zorder=25, annotation_clip=False)
            ok = False
            for o in offs:
                o = (o[0] * big, o[1] * big)
                arts = [ax.annotate(c["name"].upper(), xytext=(o[0], o[1] + 27 * big), fontfamily=HEAD, fontweight="heavy", fontsize=20 * big, color=INK, path_effects=halo, **kw),
                        ax.annotate(c["tier"].upper(), xytext=o, fontfamily=HEAD, fontweight="heavy", fontsize=16.5 * big, color="white",
                                    bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.45", fc=c["color"], ec="white", lw=1.5), **kw)]
                if c["tier"] != "Unlikely" and c.get("t"):
                    arts.append(ax.annotate(f"{c['range']} · {hr(c['t'][0])}–{hr(c['t'][1])}", xytext=(o[0], o[1] - 26 * big), fontfamily=BODY, fontweight="bold", fontsize=15 * big, color=INK, path_effects=halo, **kw))
                bb = Bbox.union([a.get_window_extent(rend) for a in arts]).padded(9 * big)   # the badge box isn't measurable before drawing
                inside = bb.x0 > axbb.x0 + 6 and bb.x1 < axbb.x1 - 6 and bb.y0 > axbb.y0 + 6 and bb.y1 < axbb.y1 - 6
                if inside and not overlaps(bb): taken.append(bb); ok = True; placed.append(c["k"]); break
                for a in arts: a.remove()
            if not ok:   # no room: just the dot
                pass
        for c in card["cities"]:
            if c["k"] != feat["k"] and c.get("show"):
                x_, y_ = tr.transform(c["lon"], c["lat"]); ax.plot(x_, y_, "o", ms=8, color="white", mec=INK, mew=2.2, zorder=24)
    return ax, placed

def draw_card(card, size, path, field, LO, LA):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from pyproj import Transformer
    BODY, HEAD = fonts()
    W, H = {"feed": (1080, 1350), "story": (1080, 1920), "wide": (1200, 630)}[size]
    lat0, lon0 = card["center"]
    tr = Transformer.from_crs("EPSG:4326", f"+proj=lcc +lat_1={lat0-3} +lat_2={lat0+3} +lat_0={lat0} +lon_0={lon0} +units=km", always_xy=True)
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=PAPER)
    px = lambda x, y, w, h: fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    col = SNOW_COL if card["var"] == "snow" else RAIN_COL
    geom = {}
    def header(y0, hgt, hsize, pad=0):
        a = px(0, y0, W, hgt); a.set_axis_off(); a.set_xlim(0, W); a.set_ylim(hgt, 0)
        a.add_patch(Rectangle((0, 0), W, hgt, color=INK))
        a.text(48, pad + 42, card["kicker"], fontfamily=BODY, fontweight="bold", fontsize=19, color="#9ECAE1", va="center")
        a.text(W - 48, pad + 42, "WEATHER SCOREBOARD", fontfamily=HEAD, fontweight="heavy", fontsize=19, color="white", ha="right", va="center")
        hh = hgt - pad; t = a.text(48, pad + hh * 0.56, card["headline"], fontfamily=HEAD, fontweight="heavy", fontsize=hsize, color="white", va="baseline")
        hs = fit(t, W - 96, 30)
        s = a.text(48, pad + hh * 0.83, card["sub"], fontfamily=BODY, fontsize=25, color="#C9D6E3", va="baseline")
        ss = fit(s, W - 96, 16)
        geom.update(band=[0, y0, W, y0 + hgt], head=[48, y0 + pad + round(hh * 0.56), round(hs * 100 / 72)], sub=[48, y0 + pad + round(hh * 0.83), round(ss * 100 / 72)], top=y0 + pad + 75)
    def legend(y0):
        a = px(48, y0, W - 96, 56); a.set_axis_off(); a.set_xlim(0, 1); a.set_ylim(0, 1)
        a.text(0, 0.62, f"CHANCE OF {card['thr']:g}\"+", fontfamily=HEAD, fontweight="heavy", fontsize=19, color=INK, va="center")
        for i, c in enumerate(col):
            a.add_patch(Rectangle((0.25 + i * 0.15, 0.48), 0.146, 0.42, color=c))
            a.text(0.25 + i * 0.15, 0.12, f"{LEV[i]}%", fontfamily=BODY, fontsize=16, color=SLATE, va="center")
    def panel_row(y0, hgt):
        n = len(card["panels"]); gap = 14; pw = (W - 64 - gap * (n - 1)) / n
        for i, (kick, c, big, small) in enumerate(card["panels"]):
            a = px(32 + i * (pw + gap), y0, pw, hgt); a.set_axis_off(); a.set_xlim(0, pw); a.set_ylim(hgt, 0)
            a.add_patch(Rectangle((0, 0), pw, hgt, color="white")); a.add_patch(Rectangle((0, 0), pw, 44, color=c)); a.add_patch(Rectangle((0, 0), 6, hgt, color=c))
            a.text(22, 23, kick, fontfamily=HEAD, fontweight="heavy", fontsize=19, color="white", va="center")
            fit(a.text(22, 86, big, fontfamily=HEAD, fontweight="heavy", fontsize=29, color=INK, va="center"), pw - 36, 16)
            a.text(22, 125, small, fontfamily=BODY, fontsize=17, color=SLATE, va="top", linespacing=1.25)
    def model_row(y0, hgt, w0=32, wid=None):
        wid = wid or W - 64
        a = px(w0, y0, wid, hgt); a.set_axis_off(); a.set_xlim(0, wid); a.set_ylim(hgt, 0)
        a.add_patch(Rectangle((0, 0), wid, hgt, color=INK))
        a.text(24, hgt * 0.30, f"WHAT EACH MODEL SAYS FOR {card['featured']['name'].upper()}", fontfamily=HEAD, fontweight="heavy", fontsize=17, color="#9ECAE1", va="center")
        ms = card["models"][:4]; step = (wid - 30) / max(1, len(ms))
        for i, m in enumerate(ms):
            xx = 30 + i * step; name, c = TEAM[m["m"]]
            a.plot(xx, hgt * 0.70, "o", ms=14, color=c)
            t = a.text(xx + 18, hgt * 0.70, name, fontfamily=BODY, fontsize=18, color="#C9D6E3", va="center")
            r = fig.canvas.get_renderer(); tw = t.get_window_extent(r).width
            a.text(xx + 18 + tw + 9, hgt * 0.70, m["txt"], fontfamily=BODY, fontweight="bold", fontsize=19, color="white", va="center")
    def footer(y):
        mark = "MOCKUP: sample data, not a forecast" if TEST else "TEST CARD: not shown on the site" if card.get("test") else ""
        fig.text(32 / W, 1 - y / H, mark or card["credit"], fontfamily=BODY, fontweight="bold", fontsize=15 if mark else 14, color="#B0358B" if mark else SLATE, va="center")
        fig.text(1 - 32 / W, 1 - y / H, "WeatherScoreboard.com", fontfamily=HEAD, fontweight="heavy", fontsize=18, color=INK, ha="right", va="center")
    if size in ("feed", "story"):
        pad = 0 if size == "feed" else 140          # Stories and Reels cover the top and bottom of the picture
        hdr = 270 + pad
        header(0, hdr, 60, pad)
        tail = 452 if size == "feed" else 452 + 170
        map_h = H - hdr - tail
        draw_map(fig, (0, hdr, W, map_h), W, H, card, field, LO, LA, tr, 330)
        y = hdr + map_h + 12
        legend(y); y += 76
        panel_row(y, 196); y += 210
        model_row(y, 105); y += 105
        footer(y + 32)
    else:
        mapw = 620
        draw_map(fig, (0, 0, mapw, H), W, H, card, field, LO, LA, tr, 300, labels=True, callout=False, big=0.85)
        a = px(mapw, 0, W - mapw, H); a.set_axis_off(); a.set_xlim(0, W - mapw); a.set_ylim(H, 0)
        a.add_patch(Rectangle((0, 0), W - mapw, H, color=INK))
        a.text(36, 50, card["kicker"], fontfamily=BODY, fontweight="bold", fontsize=15, color="#9ECAE1", va="center")
        t = a.text(36, 140, card["headline"], fontfamily=HEAD, fontweight="heavy", fontsize=40, color="white", va="baseline", wrap=False)
        hs = fit(t, W - mapw - 72, 22)
        f = card["featured"]
        ss = fit(a.text(36, 200, card["sub"].split(",")[0], fontfamily=BODY, fontsize=19, color="#C9D6E3", va="baseline"), W - mapw - 72, 13)
        a.text(36, 275, f"{f['name'].upper()}: {f['tier'].upper()}", fontfamily=HEAD, fontweight="heavy", fontsize=26, color=GOLD, va="baseline")
        a.text(36, 320, f"{f['range']}  ·  {f['chance']:.0f}% chance of {card['thr']:g}\"+", fontfamily=BODY, fontweight="bold", fontsize=20, color="white", va="baseline")
        a.text(36, 358, f"{span(f['t'][0], f['t'][1])}, heaviest {hr(f['t'][2])} – {hr(f['t'][3])}", fontfamily=BODY, fontsize=17, color="#C9D6E3", va="baseline")
        a.plot([36, W - mapw - 36], [400, 400], color="#33445B", lw=1)
        a.text(36, 440, "WHAT EACH MODEL SAYS", fontfamily=HEAD, fontweight="heavy", fontsize=15, color="#9ECAE1", va="baseline")
        for i, m in enumerate(card["models"][:4]):
            xx, yy = 36 + (i % 2) * 270, 485 + (i // 2) * 42; name, c = TEAM[m["m"]]
            a.plot(xx + 7, yy - 7, "o", ms=12, color=c)
            a.text(xx + 24, yy, f"{name} ", fontfamily=BODY, fontsize=17, color="#C9D6E3", va="baseline")
            a.text(xx + 24 + 120, yy, m["txt"], fontfamily=BODY, fontweight="bold", fontsize=17, color="white", va="baseline")
        mark = "MOCKUP: sample data" if TEST else "TEST CARD" if card.get("test") else ""
        a.text(36, 600, mark or "WeatherScoreboard.com", fontfamily=BODY if mark else HEAD, fontweight="heavy", fontsize=17, color="#F28AC0" if mark else "white", va="baseline")
        geom.update(band=[mapw, 0, W, 230], head=[mapw + 36, 140, round(hs * 100 / 72)], sub=[mapw + 36, 200, round(ss * 100 / 72)], top=78, short_sub=True)
    fig.savefig(path, dpi=100, facecolor=PAPER); plt.close(fig)
    return geom

# ---------------------------------------------------------------- choosing storms
def big_cities():
    return [c for c in M.CITIES if c["rank"] < 200 and c["st"] in STATE_TZ]

def find_storms(got):
    """Up to two snow areas and one rain area: (var, thr, seed city, chance of thr at every city)."""
    found = []
    for var, opts in (("snow", [(6, 50), (3, 50), (1, 60)]), ("rain", [(2, 50)])):
        mem = {c["k"]: members_at(got, var, c["lat"], c["lon"]) for c in big_cities()}
        seeds = []
        for thr, need in opts:
            for c in big_cities():
                ch = chance_of(mem[c["k"]], thr)
                if ch < need: continue
                if var == "snow" and thr == 1 and c["lat"] > 37: continue   # 1 inch only matters where snow is rare
                score = ch * (1 + 1 / (1 + c["rank"] / 40))
                seeds.append((score, thr, c, ch))
            if seeds: break
        seeds.sort(key=lambda s: -s[0]); picked = []
        for score, thr, c, ch in seeds:
            if any(dist_km(c, p[2]) < 800 for p in picked): continue
            picked.append((var, thr, c, ch))
            if len(picked) >= (2 if var == "snow" else 1): break
        found += picked
    if not found and FORCE:   # a test card: the best snow (or else rain) area this week, whatever the chance
        for var, thr in (("snow", 1), ("rain", 1)):
            best = max(big_cities(), key=lambda c: chance_of(members_at(got, var, c["lat"], c["lon"]), thr))
            ch = chance_of(members_at(got, var, best["lat"], best["lon"]), thr)
            if ch >= 5: return [(var, thr, best, ch)], True
    return found, False

def dist_km(a, b):
    return math.hypot((a["lat"] - b["lat"]) * 111, (a["lon"] - b["lon"]) * 111 * math.cos(math.radians((a["lat"] + b["lat"]) / 2)))

def build(got, points, var, thr, seed, now):
    """Everything on one card except the pictures."""
    start = min(e["run"] for e in got.values())   # the ensembles' clock: totals count from here
    near = [c for c in M.CITIES if c["st"] in STATE_TZ and dist_km(c, seed) < 520]
    rows = []
    for c in near:
        mem = members_at(got, var, c["lat"], c["lon"])
        if not len(mem): continue
        ch = chance_of(mem, thr); tier, color = tier_of(ch); lo, hi, rng = amount_range(mem, var)
        rows.append(dict(k=c["k"], name=c["name"], st=c["st"], lat=c["lat"], lon=c["lon"], rank=c["rank"], chance=round(ch), tier=tier, color=color, lo=lo, hi=hi, range=rng))
    # the map's middle: between the seed and the storm's chance-weighted middle nearby
    w = np.array([r["chance"] for r in rows], float) + 1e-6
    clat = 0.5 * seed["lat"] + 0.5 * float(np.average([r["lat"] for r in rows], weights=w ** 2))
    clon = 0.5 * seed["lon"] + 0.5 * float(np.average([r["lon"] for r in rows], weights=w ** 2))
    tz = ZoneInfo(STATE_TZ.get(seed["st"], "America/New_York"))
    loc = lambda t: t.astimezone(tz) if t else None
    feat = next(r for r in rows if r["k"] == seed["k"])
    # which cities get a label: in the storm first (by size), then up to two big ones it misses
    inview = [r for r in rows if abs(r["lat"] - clat) < 3.3 and abs(r["lon"] - clon) < 4.6]
    wet = sorted([r for r in inview if r["chance"] >= 20 and r["k"] != feat["k"]], key=lambda r: r["rank"])
    dry = sorted([r for r in inview if r["chance"] < 20 and r["rank"] < 80], key=lambda r: r["rank"])[:2]
    show = set(r["k"] for r in wet[:6] + dry); show.add(feat["k"])
    # spread them out: no two labeled cities within 45 km (keep the bigger)
    keep = []
    for r in sorted([r for r in inview if r["k"] in show], key=lambda r: (r["k"] != feat["k"], r["rank"])):
        if all(dist_km(r, o) > 45 for o in keep): keep.append(r)
    show = set(r["k"] for r in keep)
    for r in rows:
        r["show"] = r["k"] in show
        if r["show"] and r["tier"] != "Unlikely":
            t = timing(points, r["k"], var, start) if points else None
            r["t"] = [loc(x) for x in t] if t else None
    if not feat.get("t"):
        return None   # the models don't show it falling there: no card
    a, b, pa, pb = feat["t"]
    feat_now = dt.datetime.now(dt.timezone.utc).astimezone(tz)
    mt = model_totals(points, feat["k"], var, start, a.astimezone(dt.timezone.utc), b.astimezone(dt.timezone.utc)) if points else {}
    order = [m for m in ("gfs", "ecmwf", "gem", "nws") if m in mt] or []
    if len(order) < 4 and "hrrr" in mt: order.append("hrrr")
    unit = (lambda v: f"{round(v):d} in") if var == "snow" else (lambda v: f"{v:.1f} in")
    models = [dict(m=m, v=round(mt[m], 2), txt=unit(mt[m])) for m in order]
    tza = TZ_ABBR.get(STATE_TZ.get(seed["st"], ""), "ET")
    labeled = [r for r in rows if r["show"] and r.get("t")]
    w0 = min(r["t"][0] for r in labeled); w1 = max(r["t"][1] for r in labeled)
    key = f"{var}-{re.sub('[^a-z0-9]+', '-', (seed['name'] + ' ' + seed['st']).lower()).strip('-')}"
    feat["now"] = feat_now
    card = dict(id=f"{key}-{a.strftime('%Y%m%d')}", key=key, var=var, thr=thr, center=[clat, clon], tz=tza,
                headline=headline(var, thr, seed["name"], feat["hi"], key + a.strftime("%Y%m%d"), seed["lat"]),
                sub=f"Chance of {thr_text(var, thr)} or more, {when_phrase(a, b)}",
                kicker=f"{'SNOW' if var == 'snow' else 'RAIN'} CARD  ·  {span(w0, w1).upper()} {tza}",
                featured=feat, cities=[r for r in rows if r["show"]], models=models,
                panels=panels(var, thr, feat, labeled, tz),
                credit="Chances: European and American ensembles · Graded after the storm",
                window=[w0.isoformat(), w1.isoformat()], start=start.isoformat())
    return card

def chance_field(got, var, thr, card):
    lat0, lon0 = card["center"]
    lat = np.linspace(lat0 - 6, lat0 + 6, 360); lon = np.linspace(lon0 - 9, lon0 + 9, 520); LO, LA = np.meshgrid(lon, lat)
    fs = []
    for e in got.values():
        f = M.sampler(e, LA, LO)((e[var][WINDOW] >= thr).mean(axis=0).astype("float32") * 100)
        fs.append(f)
    field = np.nanmean(np.stack(fs), axis=0)
    # a light smoothing so the 0.25-0.5 degree grid doesn't show as blocks
    k = np.exp(-np.linspace(-2, 2, 25) ** 2); k /= k.sum()
    f0 = np.nan_to_num(field)
    f0 = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, f0); f0 = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 0, f0)
    return f0, LO, LA

def jsonable(card):
    def conv(v):
        if isinstance(v, dt.datetime): return v.isoformat()
        if isinstance(v, dict): return {k: conv(x) for k, x in v.items() if k != "now"}
        if isinstance(v, (list, tuple)): return [conv(x) for x in v]
        if isinstance(v, (np.floating,)): return float(v)
        return v
    return conv(card)

def make(got):
    """Called by ensembles.py with the ensembles it downloaded. Never raises: a failed card mustn't stop the odds."""
    try:
        os.makedirs(OUT, exist_ok=True)
        for f in os.listdir(OUT): os.remove(os.path.join(OUT, f))
        need = [e for e in got.values() if WINDOW in e["snow"]]
        if len(need) < len(got): log("cards: an ensemble lacks hour", WINDOW)
        storms, forced = find_storms(got)   # forced: no real storm, so this run's one card is a test (CARD_FORCE)
        log("cards:", ", ".join(f"{v} {t:g}in {c['name']} {ch:.0f}%" for v, t, c, ch in storms) or "no storm")
        points = load_points() if storms else None
        cards = []
        now = dt.datetime.now(dt.timezone.utc)
        for n, (var, thr, seed, ch) in enumerate(storms):
            try:
                card = build(got, points, var, thr, seed, now)
                if not card: log(f"cards: {seed['name']}: the models don't show it falling there; skipped"); continue
                if dt.datetime.fromisoformat(card["window"][1]) < now: log(f"cards: {seed['name']}: already over"); continue
                card["test"] = TEST or forced
                field, LO, LA = chance_field(got, var, thr, card)
                card["files"] = {}
                for size in ("feed", "story", "wide"):
                    name = f"card{n + 1}-{size}.png"
                    card.setdefault("geom", {})[size] = draw_card(card, size, os.path.join(OUT, name), field, LO, LA)
                    card["files"][size] = name
                cards.append(jsonable(card)); log(f"cards: drew {card['id']}")
            except Exception:
                log(f"cards: {seed['name']} failed:", traceback.format_exc()[-700:])
        json.dump({"made": now.isoformat(), "test": TEST, "runs": {k: e["run"].isoformat() for k, e in got.items()},
                   "models_runs": {k: v.isoformat() for k, v in (points or {}).get("runs", {}).items()}, "cards": cards},
                  open(os.path.join(OUT, "cards.json"), "w"))
        return cards
    except Exception:
        log("cards failed:", traceback.format_exc()[-800:])
        return []
