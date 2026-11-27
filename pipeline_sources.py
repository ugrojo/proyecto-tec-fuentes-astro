"""Source search of pipeline.py's status page: every source of every image, from its catalog, in SQLite.

A background thread keeps <root>/web/sources.sqlite up to date (a cache: deleting it only makes the page read
the catalogs again). Each image's latest stage decides what is read: once 04_classify is done, its
<name>_cascade.fits (SE++ measurements, CLASS_STAR, SPREAD_MODEL, MU_MAX, the cascade's p_star and
object_type); once 02_detect is done, its <name>_cat.fits (SE++ measurements only); before that, nothing. A
step's own output is never read while the step runs, and a catalog is read again only when its file changes.
Standard library only: the FITS tables are read with struct.

Saved source searches are SQLite files too, <root>/web/source_searches/<id>.sqlite (the rows as they were),
listed in source_searches.json; saved source filters are in source_filters.json.
"""
import csv
import io
import json
import math
import re
import sqlite3
import struct
import threading
import time
import traceback
import uuid
from contextlib import closing

from pipeline import STEPS, card_value
from pipeline_web import CCD_LIST, DATE, SAVED_ID, STATUSES, BadRequest, NotFound, ccd_set, number, separation

INDEX_SECONDS = 5
SCHEMA = 1  # bump when the tables change: the index is rebuilt
PAGE_ROWS = 200
MAX_SAVED = 500_000  # rows a saved search keeps
MAX_LIST = 1000  # values in one list filter
INF = float("inf")
OBJECT_TYPES = ("point_source", "spread_source", "undefined")
# (column, catalog column, SQL type): what is kept of each source.
SOURCE_COLUMNS = (
    ("source_id", "source_id", "INTEGER"),
    ("ra", "world_centroid_alpha", "REAL"), ("dec", "world_centroid_delta", "REAL"),
    ("x", "pixel_centroid_x", "REAL"), ("y", "pixel_centroid_y", "REAL"),
    ("mag", "auto_mag", "REAL"), ("mag_err", "auto_mag_err", "REAL"),
    ("flux", "auto_flux", "REAL"), ("flux_err", "auto_flux_err", "REAL"), ("iso_mag", "isophotal_mag", "REAL"),
    ("a", "ellipse_a", "REAL"), ("b", "ellipse_b", "REAL"), ("theta", "ellipse_theta", "REAL"),
    ("area", "area", "REAL"), ("elongation", "elongation", "REAL"), ("ellipticity", "ellipticity", "REAL"),
    ("flags", "source_flags", "INTEGER"), ("auto_flags", "auto_flags", "INTEGER"),
    ("class_star", "class_star", "REAL"), ("spread_model", "spread_model", "REAL"),
    ("spreaderr_model", "spreaderr_model", "REAL"), ("mu_max", "mu_max", "REAL"), ("mu_class", "mu_class", "INTEGER"),
    ("p_star", "cascade_p_star", "REAL"), ("measured", "cascade_measured", "INTEGER"),
    ("object_type", "object_type", "TEXT"),
)
# Facts of the image a source is in (from the status page's file records).
IMAGE_COLUMNS = (("exposure", "TEXT"), ("upload", "TEXT"), ("step", "TEXT"), ("folder", "TEXT"), ("status", "TEXT"),
                 ("updated", "REAL"), ("instrument", "TEXT"), ("band", "TEXT"), ("object", "TEXT"),
                 ("date_obs", "TEXT"), ("ccd", "INTEGER"), ("exptime", "REAL"), ("airmass", "REAL"),
                 ("seeing", "REAL"))
SOURCE_NAMES = ("image", *(c for c, _, _ in SOURCE_COLUMNS), "snr")
FLUX, FLUX_ERR = ([c for c, _, _ in SOURCE_COLUMNS].index(k) for k in ("flux", "flux_err"))
RESULT_NAMES = (*SOURCE_NAMES, *(c for c, _ in IMAGE_COLUMNS), "catalog")
# A result column in a query on the index (s: sources, i: images); a saved search has them as plain columns.
QUALIFIED = {**{c: f"s.{c}" for c in SOURCE_NAMES}, **{c: f"i.{c}" for c, _ in IMAGE_COLUMNS}, "catalog": "i.catalog"}
SELECT = ", ".join(f"{QUALIFIED[c]} AS {c}" for c in RESULT_NAMES)
FROM = "sources s JOIN images i ON i.image = s.image"
# Fields a filter can give a [min, max] for.
RANGES = {k: QUALIFIED[k] for k in ("mag", "mag_err", "snr", "iso_mag", "p_star", "class_star", "spread_model",
                                    "ellipticity", "elongation", "area", "a", "x", "y", "exptime", "airmass",
                                    "seeing")}
# SE++ flag bits (SourceFlags): 1 biased, 2 blended, 4 saturated, 8 at the image boundary, 16 neighbours.
FLAGS = {"saturated": ("s.flags", 4), "blended": ("s.flags", 2), "boundary": ("s.flags", 8),
         "aperture": ("s.auto_flags", 0)}  # 0: any of them
TABLES = f"""
DROP TABLE IF EXISTS sources;
DROP TABLE IF EXISTS images;
CREATE TABLE images (image TEXT PRIMARY KEY, {", ".join(f"{c} {t}" for c, t in IMAGE_COLUMNS)},
                     catalog TEXT, signature TEXT, sources INTEGER);
CREATE TABLE sources (image TEXT NOT NULL, {", ".join(f"{c} {t}" for c, _, t in SOURCE_COLUMNS)}, snr REAL);
CREATE INDEX sources_image ON sources (image);
CREATE INDEX sources_mag ON sources (mag);
CREATE INDEX sources_dec ON sources (dec);
PRAGMA user_version = {SCHEMA};
"""


# --- FITS binary tables --------------------------------------------------------------------------------------

TFORM = re.compile(r"(\d*)([LXBIJKAEDCMPQ])")
CODES = {"L": "c", "B": "B", "I": "h", "J": "i", "K": "q", "E": "f", "D": "d", "C": "ff", "M": "dd", "P": "ii",
         "Q": "qq"}


def header(f):
    """The next HDU header in f as {keyword: value}; f is left where its data starts."""
    cards = {}
    while True:
        block = f.read(2880)
        if len(block) < 2880:
            raise ValueError("no END card")
        for i in range(0, 2880, 80):
            card = block[i:i + 80].decode("ascii", "replace")
            if card[:8].strip() == "END":
                return cards
            if card[8:10] == "= ":
                cards[card[:8].strip()] = card_value(card[10:])


def finite(value):
    return value if -INF < value < INF else None


def converter(kind, scale, zero):
    if kind == "L":
        return lambda v: True if v == b"T" else False if v == b"F" else None
    if kind == "A":
        return lambda v: v.decode("ascii", "replace").rstrip(" \x00")
    if kind == "X":
        return lambda v: int.from_bytes(v, "big")
    if (scale, zero) != (1, 0):
        return lambda v: finite(v * scale + zero)
    return finite if kind in "ED" else (lambda v: v)


def read_table(path, columns):
    """The rows of the first binary table in a FITS file, as lists of the named scalar columns (None for a column
    it doesn't have). NaN and infinities become None, logicals booleans."""
    with open(path, "rb") as f:
        while True:
            h = header(f)
            if h.get("XTENSION") == "BINTABLE":
                break
            size = 0
            if h.get("NAXIS"):
                size = math.prod(h[f"NAXIS{n}"] for n in range(1, h["NAXIS"] + 1))
                size = abs(h["BITPIX"]) // 8 * h.get("GCOUNT", 1) * (h.get("PCOUNT", 0) + size)
            f.seek(-(-size // 2880) * 2880, 1)
        fmt, slots, position = [">"], {}, 0
        for n in range(1, h["TFIELDS"] + 1):
            m = TFORM.match(str(h[f"TFORM{n}"]).strip())
            if not m:
                raise ValueError(f"{path.name}: TFORM{n} = {h[f'TFORM{n}']!r}")
            repeat, kind = int(m[1]) if m[1] else 1, m[2]
            if kind in "AX":
                fmt.append(f"{repeat if kind == 'A' else (repeat + 7) // 8}s")
                count = 1
            else:
                fmt.append(CODES[kind] * repeat)
                count = len(CODES[kind]) * repeat
            if repeat == 1 or kind == "A":
                slots[str(h.get(f"TTYPE{n}", "")).strip()] = (position, kind, h.get(f"TSCAL{n}", 1),
                                                              h.get(f"TZERO{n}", 0))
            position += count
        row = struct.Struct("".join(fmt))
        if row.size != h["NAXIS1"]:
            raise ValueError(f"{path.name}: rows of {row.size} bytes, NAXIS1 says {h['NAXIS1']}")
        data = f.read(row.size * h["NAXIS2"])
        if len(data) < row.size * h["NAXIS2"]:
            raise ValueError(f"{path.name}: the table is cut short")
    plan = [(slots[c][0], converter(*slots[c][1:])) if c in slots else (None, None) for c in columns]
    return [[None if i is None else convert(values[i]) for i, convert in plan] for values in row.iter_unpack(data)]


# --- filters -------------------------------------------------------------------------------------------------

def names_list(f, key, allowed=None):
    values = f.get(key) or []
    if (not isinstance(values, list) or len(values) > MAX_LIST or not all(isinstance(v, str) for v in values)
            or (allowed and any(v not in allowed for v in values))):
        raise BadRequest(f"filter.{key}: a list of " + (", ".join(allowed) if allowed else "names"))
    return values


def choice(f, key, allowed):
    value = f.get(key) or allowed[0]
    if value not in allowed:
        raise BadRequest(f"filter.{key}: {', '.join(allowed)}")
    return value


def check_filter(f):
    """The source filter f with every field checked and defaulted (BadRequest if something can't be used)."""
    if not isinstance(f, dict):
        raise BadRequest("filter: expected an object")
    out = {key: str(f.get(key) or "").strip()[:200] for key in ("text", "object")}
    for key in ("exposures", "images", "instrument", "band"):
        out[key] = names_list(f, key)
    out["stages"] = names_list(f, "stages", STEPS)
    out["statuses"] = names_list(f, "statuses", STATUSES)
    out["object_types"] = names_list(f, "object_types", OBJECT_TYPES)
    out["catalog"] = choice(f, "catalog", ("any", "classified", "detected"))
    out["measured"] = choice(f, "measured", ("any", "yes", "no"))
    flags = f.get("flags") or {}
    if not isinstance(flags, dict) or any(k not in FLAGS or v not in ("any", "with", "without")
                                          for k, v in flags.items()):
        raise BadRequest(f"filter.flags: {{{', '.join(FLAGS)}: any, with or without}}")
    out["flags"] = {k: v for k, v in flags.items() if v != "any"}
    for key in ("updated_from", "updated_to", "updated_within_hours"):
        value = f.get(key)
        if value not in (None, "") and number(value) is None:
            raise BadRequest(f"filter.{key}: a number")
        out[key] = None if value in (None, "") else value
    for key in ("observed_from", "observed_to"):
        value = str(f.get(key) or "").strip()
        if value and not DATE.fullmatch(value):
            raise BadRequest(f"filter.{key}: a date like 2016-05-08 or 2016-05-08T06:00")
        out[key] = value.replace(" ", "T")
    out["ccd"] = str(f.get("ccd") or "").strip()
    if out["ccd"] and (not CCD_LIST.fullmatch(out["ccd"]) or len(ccd_set(out["ccd"])) > MAX_LIST):
        raise BadRequest(f"filter.ccd: numbers and ranges, like 0-3,7 (at most {MAX_LIST} CCDs)")
    cone = f.get("cone")
    if cone:
        if not isinstance(cone, dict) or any(number(cone.get(k)) is None for k in ("ra", "dec", "radius")):
            raise BadRequest("filter.cone: ra and dec in degrees, radius in arcsec")
        if not -90 <= cone["dec"] <= 90 or cone["radius"] <= 0:
            raise BadRequest("filter.cone: dec in [-90, 90], radius > 0")
        cone = {k: float(cone[k]) for k in ("ra", "dec", "radius")}
    out["cone"] = cone or None
    ranges = f.get("ranges") or {}
    if not isinstance(ranges, dict) or any(k not in RANGES for k in ranges):
        raise BadRequest(f"filter.ranges: {{field: [min, max]}} with fields {', '.join(RANGES)}")
    out["ranges"] = {}
    for key, bounds in ranges.items():
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(b is not None and number(b) is None for b in bounds)):
            raise BadRequest(f"filter.ranges.{key}: [min, max], null for no bound")
        if bounds != [None, None]:
            out["ranges"][key] = bounds
    return out


def like(text):
    return "%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def where(f, now):
    """SQL condition on sources s joined to images i, and its parameters."""
    sql, args = [], []

    def add(clause, *values):
        sql.append(clause)
        args.extend(values)

    def one_of(column, values):
        add(f"{column} IN ({', '.join('?' * len(values))})", *values)

    if f["text"]:
        add("(i.image LIKE ? ESCAPE '\\' OR i.exposure LIKE ? ESCAPE '\\' OR i.upload LIKE ? ESCAPE '\\')",
            *[like(f["text"])] * 3)
    for key, column in (("exposures", "i.exposure"), ("images", "s.image"), ("stages", "i.step"),
                        ("statuses", "i.status"), ("object_types", "s.object_type"), ("instrument", "i.instrument"),
                        ("band", "i.band")):
        if f[key]:
            one_of(column, f[key])
    if f["ccd"]:
        one_of("i.ccd", sorted(ccd_set(f["ccd"])))
    if f["catalog"] != "any":
        add("i.catalog = ?", f["catalog"])
    if f["measured"] != "any":
        add("s.measured = ?", int(f["measured"] == "yes"))
    for name, mode in f["flags"].items():
        column, bit = FLAGS[name]
        test = f"({column} & {bit})" if bit else column
        add(f"{test} != 0" if mode == "with" else f"{test} = 0")
    for key, (low, high) in f["ranges"].items():
        if low is not None:
            add(f"{RANGES[key]} >= ?", low)
        if high is not None:
            add(f"{RANGES[key]} <= ?", high)
    if f["object"]:
        add("i.object LIKE ? ESCAPE '\\'", like(f["object"]))
    if f["observed_from"]:
        add("i.date_obs >= ?", f["observed_from"])
    if f["observed_to"]:
        add("substr(i.date_obs, 1, ?) <= ?", len(f["observed_to"]), f["observed_to"])
    low, high = f["updated_from"], f["updated_to"]
    if f["updated_within_hours"] is not None:
        low = max(low or 0, now - f["updated_within_hours"] * 3600)
    if low is not None:
        add("i.updated >= ?", low)
    if high is not None:
        add("i.updated <= ?", high)
    if f["cone"]:  # a box on the indexed dec (and ra) first, then the exact distance
        ra, dec, radius = f["cone"]["ra"] % 360, f["cone"]["dec"], f["cone"]["radius"] / 3600
        add("s.dec BETWEEN ? AND ?", dec - radius, dec + radius)
        if abs(dec) + radius < 89:
            dra = radius / math.cos(math.radians(dec))
            if dra < 180:
                low, high = ra - dra, ra + dra
                if low < 0:
                    add("(s.ra >= ? OR s.ra <= ?)", low + 360, high)
                elif high >= 360:
                    add("(s.ra >= ? OR s.ra <= ?)", low, high - 360)
                else:
                    add("s.ra BETWEEN ? AND ?", low, high)
        add("sep(s.ra, s.dec, ?, ?) <= ?", ra, dec, radius)
    return " AND ".join(sql) or "1", args


def sep(ra1, dec1, ra2, dec2):
    return None if None in (ra1, dec1, ra2, dec2) else separation(ra1, dec1, ra2, dec2)


def check_order(query):
    """(sort column, descending, page) from a request."""
    sort = query.get("sort") or "mag"
    if sort not in RESULT_NAMES:
        raise BadRequest(f"sort: one of {', '.join(RESULT_NAMES)}")
    desc = query.get("desc") in (True, "1", "true")
    try:
        page = max(0, int(query.get("page") or 0))
    except (TypeError, ValueError):
        raise BadRequest("page: a number") from None
    return sort, desc, page


def order_by(sort, desc, qualified=True):
    column = QUALIFIED[sort] if qualified else sort
    tie = "s.image, s.source_id" if qualified else "image, source_id"
    return f"{column} IS NULL, {column} {'DESC' if desc else 'ASC'}, {tie}"


def signature(path):
    try:
        st = path.stat()
    except (OSError, AttributeError):  # no such file, or no catalog (None)
        return None
    return f"{st.st_dev}:{st.st_ino}:{st.st_mtime_ns}:{st.st_size}"


# --- the index -----------------------------------------------------------------------------------------------

class SourceIndex:
    def __init__(self, status):
        self.status, self.pipeline = status, status.pipeline
        self.path = status.web / "sources.sqlite"
        self.wake = threading.Event()
        self.state = {"synced": None, "indexing": None, "waiting": 0, "error": None}
        self.unreadable = {}  # image -> (catalog signature, why): not tried again until the file changes

    def connect(self, path=None, readonly=False):
        """The index, or a saved search's file (path). Searches only read the index, but not through a read-only
        connection: that can't open a WAL database whose -shm file is gone (the indexer not running)."""
        self.status.web.mkdir(exist_ok=True)
        target = path or self.path
        db = (sqlite3.connect(f"{target.as_uri()}?mode=ro", uri=True, timeout=30) if readonly
              else sqlite3.connect(target, timeout=30))
        db.create_function("sep", 4, sep, deterministic=True)
        return db

    def start(self):
        threading.Thread(target=self.run, name="source index", daemon=True).start()

    def run(self):
        try:
            db = self.connect()
            db.execute("PRAGMA journal_mode = WAL")  # searches read while the index writes
            if db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA:
                db.executescript(TABLES)
        except Exception as error:
            self.state["error"] = f"can't open {self.path}: {error}"
            return
        while True:
            try:
                self.sync(db)
                self.state["error"] = None
            except Exception as error:
                traceback.print_exc()
                self.state["error"] = f"{type(error).__name__}: {error}"
            self.state["synced"], self.state["indexing"] = time.time(), None
            self.wake.wait(INDEX_SECONDS)
            self.wake.clear()

    def catalogs(self):
        """image -> (its latest file record, the catalog to read or None, 'classified' | 'detected' | None)."""
        want = {}
        for rec in self.status.snapshot().records:
            if rec["kind"] != "image" or not rec["latest"]:
                continue
            done = STEPS.index(rec["step"]) - (rec["folder"] != "processed")  # the last step it went through
            item = self.pipeline.dir(rec["step"], rec["folder"]) / rec["name"]
            if done >= STEPS.index("04_classify"):
                want[rec["name"]] = (rec, item / f"{rec['name']}_cascade.fits", "classified")
            elif done >= STEPS.index("02_detect"):
                want[rec["name"]] = (rec, item / f"{rec['name']}_cat.fits", "detected")
            else:
                want[rec["name"]] = (rec, None, None)
        return want

    @staticmethod
    def facts(rec):
        return (rec.get("exposure"), rec.get("upload"), rec["step"], rec["folder"], rec["status"], rec["updated"],
                rec.get("instrument"), rec.get("band"), rec.get("object"), rec.get("date_obs"), rec.get("ccd"),
                rec.get("exptime"), rec.get("airmass"), rec.get("fwhm"))

    def sync(self, db):
        want = self.catalogs()
        have = {row[0]: (row[1], tuple(row[2:])) for row in db.execute(
            f"SELECT image, signature, {', '.join(c for c, _ in IMAGE_COLUMNS)} FROM images")}
        gone = [(name,) for name in have if name not in want]
        meta, todo = [], []
        for name, (rec, path, catalog) in want.items():
            sig = signature(path)
            if name not in have or have[name][0] != sig:
                if self.unreadable.get(name, (None,))[0] != sig or sig is None:
                    todo.append((name, rec, path if sig else None, catalog if sig else None, sig))
            elif have[name][1] != self.facts(rec):  # moved on (same catalog file): only its facts change
                meta.append((*self.facts(rec), name))
        with db:
            db.executemany("DELETE FROM sources WHERE image = ?", gone)
            db.executemany("DELETE FROM images WHERE image = ?", gone)
            db.executemany(f"UPDATE images SET {', '.join(f'{c} = ?' for c, _ in IMAGE_COLUMNS)} WHERE image = ?",
                           meta)
        for n, (name, rec, path, catalog, sig) in enumerate(todo):
            self.state["indexing"], self.state["waiting"] = name, len(todo) - n
            rows = []
            if path is not None:
                try:
                    rows = read_table(path, [c for _, c, _ in SOURCE_COLUMNS])
                except (OSError, ValueError, KeyError, struct.error) as error:
                    if not path.exists():
                        continue  # moved on while we looked: the next pass finds it
                    self.unreadable[name] = (sig, f"{type(error).__name__}: {error}")
                    continue
            self.unreadable.pop(name, None)
            with db:
                db.execute("DELETE FROM sources WHERE image = ?", (name,))
                db.executemany(f"INSERT INTO sources VALUES ({', '.join('?' * (len(SOURCE_COLUMNS) + 2))})",
                               ((name, *row, finite(row[FLUX] / row[FLUX_ERR])
                                 if row[FLUX] is not None and row[FLUX_ERR] else None) for row in rows))
                db.execute(f"INSERT OR REPLACE INTO images VALUES ({', '.join('?' * (len(IMAGE_COLUMNS) + 4))})",
                           (name, *self.facts(rec), catalog, sig, len(rows)))
        self.state["waiting"] = 0

    # --- the API ---------------------------------------------------------------------------------------------

    def info(self):
        """How far the index is, and the values the filters can choose from."""
        out = {**self.state, "unreadable": {k: why for k, (_, why) in dict(self.unreadable).items()},
               "images": 0, "sources": 0, "classified": 0, "detected": 0, "exposures": [], "instrument": [],
               "band": []}
        if not self.path.exists():
            return out
        with closing(self.connect()) as db:
            try:
                n, total, classified, detected = db.execute(
                    "SELECT COUNT(*), COALESCE(SUM(sources), 0), COALESCE(SUM(catalog = 'classified'), 0), "
                    "COALESCE(SUM(catalog = 'detected'), 0) FROM images").fetchone()
            except sqlite3.OperationalError:  # not created yet
                return out
            out.update(images=n, sources=total, classified=classified, detected=detected)
            for key, column in (("exposures", "exposure"), ("instrument", "instrument"), ("band", "band")):
                out[key] = [r[0] for r in db.execute(
                    f"SELECT DISTINCT {column} FROM images WHERE sources > 0 AND {column} IS NOT NULL "
                    f"ORDER BY {column}")]
        return out

    @staticmethod
    def page(db, table, condition, args, sort, desc, page, qualified):
        counts = {(k or "unclassified"): v for k, v in db.execute(
            f"SELECT {'s.' if qualified else ''}object_type, COUNT(*) FROM {table} WHERE {condition} "
            f"GROUP BY 1", args)}
        total = sum(counts.values())
        cursor = db.execute(f"SELECT {SELECT if qualified else '*'} FROM {table} WHERE {condition} "
                            f"ORDER BY {order_by(sort, desc, qualified)} LIMIT ? OFFSET ?",
                            [*args, PAGE_ROWS, page * PAGE_ROWS])
        names = [d[0] for d in cursor.description]
        return {"total": total, "counts": counts, "sort": sort, "desc": desc, "page": page, "size": PAGE_ROWS,
                "rows": [dict(zip(names, row)) for row in cursor]}

    def search(self, body):
        if not isinstance(body, dict):
            raise BadRequest("expected an object")
        f = check_filter(body.get("filter") or {})
        sort, desc, page = check_order(body)
        if not self.path.exists():
            return {"filter": f, "total": 0, "counts": {}, "sort": sort, "desc": desc, "page": 0, "size": PAGE_ROWS,
                    "rows": [], "index": self.info()}
        condition, args = where(f, time.time())
        with closing(self.connect()) as db:
            result = self.page(db, FROM, condition, args, sort, desc, page, True)
        return {"filter": f, **result, "index": self.info()}

    def searches(self):
        return self.status.read_index("source_searches.json")

    def save_search(self, body):
        name = self.status.name_of(body)
        f = check_filter(body.get("filter") or {})
        sort, desc, _ = check_order(body)
        condition, args = where(f, time.time())
        entry = {"id": uuid.uuid4().hex, "name": name, "saved": time.time(), "filter": f, "sort": sort, "desc": desc}
        folder = self.status.web / "source_searches"
        folder.mkdir(parents=True, exist_ok=True)
        tmp, final = folder / f".{entry['id']}.sqlite.tmp", folder / f"{entry['id']}.sqlite"
        tmp.unlink(missing_ok=True)
        if not self.path.exists():
            raise NotFound("no sources indexed yet")
        with closing(self.connect()) as db:
            entry["matched"] = db.execute(f"SELECT COUNT(*) FROM {FROM} WHERE {condition}", args).fetchone()[0]
            db.execute("ATTACH DATABASE ? AS saved", (str(tmp),))
            db.execute(f"CREATE TABLE saved.sources AS SELECT {SELECT} FROM {FROM} WHERE {condition} "
                       f"ORDER BY {order_by(sort, desc)} LIMIT ?", [*args, MAX_SAVED])
            entry["total"] = db.execute("SELECT COUNT(*) FROM saved.sources").fetchone()[0]
            entry["counts"] = {(k or "unclassified"): v for k, v in db.execute(
                "SELECT object_type, COUNT(*) FROM saved.sources GROUP BY 1")}
            db.execute("DETACH DATABASE saved")
        tmp.replace(final)
        entry["truncated"] = entry["matched"] > entry["total"]
        with self.status.files_lock:
            self.status.write_index("source_searches.json", [*self.searches(), entry])
        return entry

    def saved(self, saved_id):
        entry = next((s for s in self.searches() if s.get("id") == saved_id), None)
        path = self.status.web / "source_searches" / f"{saved_id}.sqlite"
        if entry is None or not path.exists():
            raise NotFound("no such saved search")
        return entry, path

    def saved_search(self, saved_id, query):
        entry, path = self.saved(saved_id)
        sort, desc, page = check_order({"sort": entry.get("sort"), "desc": entry.get("desc"), **query})
        with closing(self.connect(path, readonly=True)) as db:
            result = self.page(db, "sources", "1", [], sort, desc, page, False)
        return {**entry, **result}

    def delete_search(self, saved_id):
        with self.status.files_lock:
            items = self.searches()
            if not any(i.get("id") == saved_id for i in items):
                raise NotFound("no such saved search")
            self.status.write_index("source_searches.json", [i for i in items if i.get("id") != saved_id])
            (self.status.web / "source_searches" / f"{saved_id}.sqlite").unlink(missing_ok=True)
        return {"deleted": saved_id}

    def export(self, query):
        """(file name, CSV text chunks) of a saved search (?search=<id>) or of a filter (?filter=<JSON>)."""
        one = {k: v[0] for k, v in query.items()}
        if one.get("search"):
            if not SAVED_ID.fullmatch(one["search"]):
                raise NotFound("no such saved search")
            entry, path = self.saved(one["search"])
            sort, desc, _ = check_order({"sort": entry.get("sort"), "desc": entry.get("desc"), **one})
            db = self.connect(path, readonly=True)
            sql, args, name = f"SELECT * FROM sources ORDER BY {order_by(sort, desc, False)}", [], entry["name"]
        else:
            try:
                f = check_filter(json.loads(one.get("filter") or "{}"))
            except ValueError as error:
                raise BadRequest(f"filter: {error}") from None
            sort, desc, _ = check_order(one)
            if not self.path.exists():
                raise NotFound("no sources indexed yet")
            condition, args = where(f, time.time())
            db = self.connect()
            sql, name = f"SELECT {SELECT} FROM {FROM} WHERE {condition} ORDER BY {order_by(sort, desc)}", "sources"
        cursor = db.execute(sql, args)

        def chunks():
            try:
                buffer = io.StringIO()
                out = csv.writer(buffer, lineterminator="\r\n")
                out.writerow(d[0] for d in cursor.description)
                while rows := cursor.fetchmany(5000):
                    # A leading = + - @ would be a formula in a spreadsheet: names may start with + or -.
                    out.writerows([f"'{v}" if isinstance(v, str) and v[:1] in ("=", "+", "-", "@") else v
                                   for v in row] for row in rows)
                    yield buffer.getvalue()
                    buffer.seek(0)
                    buffer.truncate()
                if buffer.getvalue():
                    yield buffer.getvalue()
            finally:
                db.close()

        stamp = time.strftime("%Y-%m-%dT%H-%M-%S")
        return f"{re.sub(r'[^A-Za-z0-9._-]+', '_', name)}-{stamp}.csv", chunks()

