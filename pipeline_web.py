"""Status page of pipeline.py: overall and per-step counts, the latest and the failed files, and a search with
saved filters and saved results. Standard library only. `pipeline.py watch` starts it (and `pipeline.py web`
serves it alone); the page is pipeline_web.html.

Everything shown is read from the pipeline folder, at most once every SNAPSHOT_SECONDS:
  - in a step, input/ is pending, work/ being processed, failed/ failed and processed/ completed. 01_split counts
    uploads (its input/ is the inbox), the later steps count images (one per CCD of a mosaic);
  - overall, an upload (one exposure) is pending in the inbox, being processed once claimed, failed while it or
    one of its images is in a failed/ folder, and completed once its images are through 05_assemble;
  - the FITS facts come from item.json (images.py split, under "fits"), the PSF size and the source counts from
    the 03_psf and 04_classify entries of its history.
Saved filters and saved searches are kept in <root>/web/. The source search (every detected source, with
its measurements and classification) is pipeline_sources.py; the image of a source, pipeline_cutout.py; the Help
tab's text (every step's parameters, every field of the page), pipeline_help.html; the Walkthrough tab's,
pipeline_guide.html, with its screenshots in pipeline_guide/ (made by pipeline_guide_shots.sh).

JSON API: GET /api/status; POST /api/search {filter}; GET /api/unit?step=&folder=&name=;
GET|POST /api/filters, DELETE /api/filters/<id>; GET|POST /api/searches, GET|DELETE /api/searches/<id>;
sources: GET /api/sources/index; POST /api/sources/search {filter, sort, desc, page};
GET /api/sources/export?filter=<JSON>|search=<id> (CSV); GET|POST /api/sources/filters,
DELETE /api/sources/filters/<id>; GET|POST /api/sources/searches, GET|DELETE /api/sources/searches/<id>;
GET /api/sources/cutout?image=&source=&size=&stretch= (one source's image, pipeline_cutout.py);
GET /api/help ({html}: pipeline_help.html); GET /api/guide ({html}: pipeline_guide.html), GET /guide/<name>.webp.
"""
import fcntl
import json
import math
import os
import re
import shlex
import socket
import stat
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from pipeline import KINDS, STEPS, upload_kind, write_new

PAGE = Path(__file__).with_name("pipeline_web.html")
HELP = Path(__file__).with_name("pipeline_help.html")
GUIDE = Path(__file__).with_name("pipeline_guide.html")
SHOTS = Path(__file__).with_name("pipeline_guide")  # the guide's screenshots
SHOT_NAME = re.compile(r"[a-z0-9][a-z0-9-]*\.webp")
SNAPSHOT_SECONDS = 2
STATUS = {"input": "pending", "work": "processing", "failed": "failed", "processed": "completed"}
STATUSES = ("pending", "processing", "failed", "completed")
RECENT = 10  # files in each "latest" list
MAX_ROWS = 10000  # search results returned, and kept by a saved search
MAX_BODY = 1 << 20
LOG_LINES = 150
STEP_INFO = {  # title, what it counts, what it does
    "01_split": ("Split", "uploads", "images.py split: one image per CCD of a mosaic; needs a model for the "
                                     "instrument"),
    "02_detect": ("Detect", "images", "SourceXtractor++: catalog, background, variance and segmentation maps"),
    "03_psf": ("PSF", "images", "SExtractor + PSFEx: the PSF model of the image"),
    "04_classify": ("Classify", "images", "combined.py cascade: object_type of every source"),
    "05_assemble": ("Assemble", "images", "waits for every image of the exposure, then writes "
                                          "output/<exposure>/"),
}
FITS_KEYS = ("object", "telescope", "band", "date_obs", "mjd", "exptime", "airmass", "ra", "dec", "naxis1", "naxis2")
# Fields a filter can give a [min, max] for.
NUMERIC = ("ccd", "exptime", "airmass", "fwhm", "psf_stars", "sources", "star_pct", "zero_point", "pixel_scale")
LOOPBACK = {"localhost", "127.0.0.1", "::1"}
SAVED_ID = re.compile(r"[0-9a-f]{32}")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}([T ]\d{2}(:\d{2}(:\d{2}(\.\d+)?)?)?)?")
CCD_LIST = re.compile(r"\s*\d+\s*(-\s*\d+\s*)?(,\s*\d+\s*(-\s*\d+\s*)?)*")


class BadRequest(ValueError):
    pass


class NotFound(Exception):
    pass


def entries(folder: Path):
    """(name, path, lstat) of the visible entries of folder; whatever moves away meanwhile is left out."""
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    out = []
    for name in sorted(names):
        if not name.startswith("."):
            try:
                out.append((name, folder / name, (folder / name).lstat()))
            except OSError:
                pass
    return out


def text_tail(path: Path, n):
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return None
    return "\n".join((["…"] if len(lines) > n else []) + lines[-n:])


def error_of(unit: Path):
    try:
        for line in (unit / "error.log").read_text(errors="replace").splitlines():
            if line.startswith("error:"):
                return line.removeprefix("error:").strip()
    except OSError:
        pass
    return None


def number(value):
    """value if it is a finite number, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return value


def plain(value):
    """A header value as JSON can carry it: no NaN or infinity."""
    return None if isinstance(value, float) and not math.isfinite(value) else value


def facts(info):
    """The searchable facts of an item.json: header facts, calibration and what 03_psf and 04_classify found."""
    fits = info.get("fits") or {}
    last = {h.get("step"): h for h in info.get("history", []) if h.get("status") == "ok"}
    psf, cls = last.get("03_psf", {}), last.get("04_classify", {})
    scale, fwhm = number(info.get("pixel_scale")), number(psf.get("psf_fwhm_px"))
    sources, stars = number(cls.get("sources")), number(cls.get("point_source"))
    return {"exposure": info.get("exposure"), "upload": info.get("upload"), "ccd": info.get("part"),
            "parts": info.get("parts"), "instrument": info.get("instrument"), "weight": info.get("weight"),
            "zero_point": number(info.get("zero_point")), "pixel_scale": scale,
            **{k: plain(fits.get(k)) for k in FITS_KEYS},
            "fwhm": round(fwhm * scale, 3) if fwhm is not None and scale is not None else None,
            "psf_stars": number(psf.get("psf_stars")), "sources": sources, "stars": stars,
            "galaxies": number(cls.get("spread_source")), "undefined": number(cls.get("undefined")),
            "star_pct": round(100 * stars / sources, 1) if sources and stars is not None else None}


def mean_position(rows):
    """Mean sky position (deg) of rows with ra/dec, averaged as unit vectors (RA wraps at 0/360)."""
    vectors = [(math.cos(math.radians(r["dec"])) * math.cos(math.radians(r["ra"])),
                math.cos(math.radians(r["dec"])) * math.sin(math.radians(r["ra"])), math.sin(math.radians(r["dec"])))
               for r in rows if number(r.get("ra")) is not None and number(r.get("dec")) is not None]
    if not vectors:
        return None, None
    x, y, z = (sum(v[i] for v in vectors) / len(vectors) for i in range(3))
    return round(math.degrees(math.atan2(y, x)) % 360, 6), round(math.degrees(math.atan2(z, math.hypot(x, y))), 6)


def separation(ra1, dec1, ra2, dec2):
    """Angle between two sky positions, degrees in and out (haversine)."""
    ra1, dec1, ra2, dec2 = map(math.radians, (ra1, dec1, ra2, dec2))
    a = math.sin((dec2 - dec1) / 2) ** 2 + math.cos(dec1) * math.cos(dec2) * math.sin((ra2 - ra1) / 2) ** 2
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(a))))


def ccd_set(text):
    out = set()
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def check_filter(f):
    """The filter f with every field checked and defaulted (BadRequest if something can't be used)."""
    if not isinstance(f, dict):
        raise BadRequest("filter: expected an object")
    out = {"scope": f.get("scope") or "images"}
    if out["scope"] not in ("images", "exposures"):
        raise BadRequest("filter.scope: images or exposures")
    for key in ("text", "object"):
        out[key] = str(f.get(key) or "").strip()[:200]
    for key, allowed in (("stages", STEPS), ("statuses", STATUSES)):
        values = f.get(key) or []
        if not isinstance(values, list) or any(v not in allowed for v in values):
            raise BadRequest(f"filter.{key}: a list of {', '.join(allowed)}")
        out[key] = values
    for key in ("instrument", "band"):
        values = f.get(key) or []
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise BadRequest(f"filter.{key}: a list of names")
        out[key] = values
    out["latest_only"] = f.get("latest_only", True) is not False
    out["weight"] = f.get("weight") or "any"
    if out["weight"] not in ("any", "yes", "no"):
        raise BadRequest("filter.weight: any, yes or no")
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
    if out["ccd"] and not CCD_LIST.fullmatch(out["ccd"]):
        raise BadRequest("filter.ccd: numbers and ranges, like 0-3,7")
    cone = f.get("cone")
    if cone:
        if not isinstance(cone, dict) or any(number(cone.get(k)) is None for k in ("ra", "dec", "radius")):
            raise BadRequest("filter.cone: ra, dec and radius in degrees")
        if not -90 <= cone["dec"] <= 90 or cone["radius"] <= 0:
            raise BadRequest("filter.cone: dec in [-90, 90], radius > 0")
        cone = {k: float(cone[k]) for k in ("ra", "dec", "radius")}
    out["cone"] = cone or None
    ranges = f.get("ranges") or {}
    if not isinstance(ranges, dict) or any(k not in NUMERIC for k in ranges):
        raise BadRequest(f"filter.ranges: {{field: [min, max]}} with fields {', '.join(NUMERIC)}")
    out["ranges"] = {}
    for key, bounds in ranges.items():
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(b is not None and number(b) is None for b in bounds)):
            raise BadRequest(f"filter.ranges.{key}: [min, max], null for no bound")
        if bounds != [None, None]:
            out["ranges"][key] = bounds
    return out


def matches(row, f, now):
    if f["text"]:
        text = f["text"].lower()
        if not any(text in str(row.get(k) or "").lower() for k in ("name", "exposure", "upload")):
            return False
    if f["stages"] and not set(row["stages"]) & set(f["stages"]):
        return False
    if f["statuses"] and row["status"] not in f["statuses"]:
        return False
    if f["latest_only"] and not row["latest"]:
        return False
    low, high = f["updated_from"], f["updated_to"]
    if f["updated_within_hours"] is not None:
        low = max(low or 0, now - f["updated_within_hours"] * 3600)
    if (low is not None and row["updated"] < low) or (high is not None and row["updated"] > high):
        return False
    for key in ("instrument", "band"):
        if f[key] and row.get(key) not in f[key]:
            return False
    if f["object"] and f["object"].lower() not in str(row.get("object") or "").lower():
        return False
    if f["weight"] != "any" and bool(row.get("weight")) != (f["weight"] == "yes"):
        return False
    observed = str(row.get("date_obs") or "")
    if f["observed_from"] and (not observed or observed < f["observed_from"]):
        return False
    if f["observed_to"] and (not observed or observed[:len(f["observed_to"])] > f["observed_to"]):
        return False
    if f["ccd"] and row.get("ccd") not in ccd_set(f["ccd"]):
        return False
    if f["cone"]:
        ra, dec = number(row.get("ra")), number(row.get("dec"))
        if ra is None or dec is None or separation(ra, dec, f["cone"]["ra"], f["cone"]["dec"]) > f["cone"]["radius"]:
            return False
    for key, (low, high) in f["ranges"].items():
        value = number(row.get(key))
        if value is None or (low is not None and value < low) or (high is not None and value > high):
            return False
    return True


class Snapshot:
    def __init__(self, records, exposures, notes, models, taken, seconds):
        self.records, self.exposures, self.notes, self.models = records, exposures, notes, models
        self.taken, self.seconds = taken, seconds
        self.status = None  # the /api/status payload, made once


class Status:
    """What the page shows, read from the pipeline folder; saved filters and searches."""

    def __init__(self, pipeline, mode):
        self.pipeline, self.root, self.mode = pipeline, pipeline.root, mode
        self.web = pipeline.root / "web"
        self.scan_lock, self.files_lock = threading.Lock(), threading.Lock()
        self.cache, self.used = {}, {}  # parsed JSON by (device, inode, mtime, size): processed/ copies share files
        self.current = None
        from pipeline_cutout import Cutouts  # here: both import this module
        from pipeline_sources import SourceIndex
        self.sources, self.cutouts = SourceIndex(self), Cutouts(self)

    # --- reading the folders ------------------------------------------------------------------------------

    def load(self, path: Path):
        try:
            st = path.stat()
            key = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
            data = self.used.get(key) or self.cache.get(key)
            if data is None:
                data = json.loads(path.read_text())
            self.used[key] = data
            return data
        except (OSError, ValueError):
            return None

    def snapshot(self):
        with self.scan_lock:
            if self.current is None or time.time() - self.current.taken >= SNAPSHOT_SECONDS:
                start = time.time()
                self.cache, self.used = self.used, {}
                self.current = self.scan(start)
                self.current.seconds = round(time.time() - start, 3)
            return self.current

    @staticmethod
    def record(step, folder, name, kind, updated, **fields):
        return {"key": f"{step}/{folder}/{name}", "name": name, "kind": kind, "step": step, "stages": [step],
                "folder": folder, "status": STATUS[folder], "updated": updated, "latest": True, **fields}

    def scan(self, now):
        p = self.pipeline
        with p.lock:
            running = dict(p.running)
        stuck = dict(p.stuck)
        records, notes = [], []

        inbox = entries(p.inbox)
        names = {name for name, _, _ in inbox}
        for name, path, st in inbox:
            kind, base, suffix = upload_kind(name)
            weight = f"{base}.weight{suffix}"
            if kind == "weight":
                if f"{base}{suffix}" not in names:
                    notes.append(f"inbox: {name} has no image {base}{suffix}, so it is not processed")
                continue
            rec = self.record("01_split", "input", name, "upload", st.st_ctime, exposure=base, upload=name,
                              weight=kind == "image" and weight in names, size=st.st_size)
            if name in stuck:
                rec["note"] = f"can't take it from the inbox: {stuck[name]}"
            records.append(rec)

        for folder in ("work", "processed", "failed"):
            for name, path, st in entries(p.dir("01_split", folder)):
                if not stat.S_ISDIR(st.st_mode):
                    continue
                infos = self.load(path / "images.json") or []
                uploads = [n for n, _, _ in entries(path / "upload")]
                upload = next((n for n in uploads if upload_kind(n)[0] == "image"), uploads[0] if uploads else name)
                rec = self.record("01_split", folder, name, "upload",
                                  running.get(("01_split", name), st.st_ctime) if folder == "work" else st.st_ctime,
                                  exposure=upload_kind(upload)[1], upload=upload, weight=len(uploads) > 1)
                if infos:
                    first = facts(infos[0])
                    rec.update({k: first[k] for k in ("exposure", "instrument", "zero_point", "pixel_scale",
                                                      *FITS_KEYS)}, parts=len(infos))
                    rec["ra"], rec["dec"] = mean_position([facts(i) for i in infos])
                if folder == "failed":
                    rec["error"] = error_of(path)
                records.append(rec)

        for step in STEPS[1:]:
            for folder in KINDS:
                for name, path, st in entries(p.dir(step, folder)):
                    if not stat.S_ISDIR(st.st_mode):
                        continue
                    info = self.load(path / "item.json") or {"name": name}
                    updated = running.get((step, name), st.st_ctime) if folder == "work" else st.st_ctime
                    rec = self.record(step, folder, name, "image", updated, **facts(info))
                    if folder == "failed":
                        rec["error"] = error_of(path) or next(
                            (h.get("error") for h in reversed(info.get("history", [])) if h.get("status") == "failed"),
                            None)
                    records.append(rec)

        # A file's latest stage. An image is waiting, running or failed in at most one place (01_split checks), and
        # that beats every processed/ copy, also those a previous run of the same name left in later steps;
        # otherwise it is the furthest processed/ copy. An upload: waiting or running, else the most recent.
        best = {}
        for rec in records:
            key = (rec["kind"], rec["name"] if rec["kind"] == "image" else rec["exposure"])
            if rec["kind"] == "image":
                rank = (rec["folder"] != "processed", STEPS.index(rec["step"]), rec["updated"])
            else:
                rank = (rec["folder"] in ("input", "work"), 0, rec["updated"])
            if key not in best or rank > best[key][0]:
                best[key] = (rank, rec)
        latest = {id(rec) for _, rec in best.values()}
        for rec in records:
            rec["latest"] = id(rec) in latest

        waiting = {}
        for rec in records:
            if rec["step"] == "05_assemble" and rec["folder"] == "input":
                waiting.setdefault(rec["exposure"], []).append(rec)
        for exposure, recs in waiting.items():
            for rec in recs:
                rec["note"] = f"waiting for the other images of {exposure}: {len(recs)}/{rec.get('parts')} ready"

        outputs = {}
        for name, path, st in entries(p.output):
            if stat.S_ISDIR(st.st_mode) and (path / f"{name}_cat.fits").exists():
                outputs[name] = {"updated": st.st_ctime, "run": self.load(path / "run.json") or {}}
        models = sorted(name for name, path, _ in entries(p.models) if (path / "combined.pkl").exists())
        return Snapshot(records, self.exposures(records, outputs), notes, models, now, 0)

    @staticmethod
    def exposures(records, outputs):
        """One row per exposure (upload), with its overall status."""
        uploads, images = {}, {}
        for rec in records:
            if rec["kind"] == "upload":
                uploads.setdefault(rec["exposure"], []).append(rec)
            elif rec["latest"] and rec.get("exposure"):
                images.setdefault(rec["exposure"], []).append(rec)
        rows = []
        for exposure in sorted(set(uploads) | set(images) | set(outputs)):
            ups, imgs, out = uploads.get(exposure, []), images.get(exposure, []), outputs.get(exposure)
            live = [r for r in ups if r["folder"] in ("input", "work")]
            failed_up = [r for r in ups if r["folder"] == "failed"]
            done_up = [r for r in ups if r["folder"] == "processed"]
            failed = [r for r in imgs if r["status"] == "failed"]
            active = [r for r in imgs if r["status"] in ("pending", "processing")]
            stage_counts = {}
            for r in active + failed:
                stage_counts[r["step"]] = stage_counts.get(r["step"], 0) + 1
            if live:  # a new upload of the exposure is what counts
                status, stages, stage_counts = STATUS[max(live, key=lambda r: r["updated"])["folder"]], ["01_split"], {}
            elif failed_up and (not done_up or max(r["updated"] for r in failed_up)
                                >= max(r["updated"] for r in done_up)):
                status, stages, stage_counts = "failed", ["01_split"], {}
            elif failed or active:
                status, stages = "failed" if failed else "processing", sorted(stage_counts)
            elif out or imgs:
                status, stages = "completed", ["05_assemble"]
            else:
                status, stages = "processing", []
            newest = max(ups, key=lambda r: r["updated"]) if ups else None
            source = newest if newest and (newest.get("instrument") or not imgs) else (imgs[0] if imgs else {})
            run = (out or {}).get("run", {})
            errors = [r for r in ([newest] if status == "failed" and stages == ["01_split"] else failed) if r]
            measured = [r for r in imgs if r.get("sources") is not None]
            fwhms = sorted(r["fwhm"] for r in imgs if r.get("fwhm") is not None)
            row = {"key": f"exposure/{exposure}", "name": exposure, "kind": "exposure", "status": status,
                   "stages": stages, "stage_counts": stage_counts, "step": stages[0] if stages else None,
                   "folder": None, "latest": True,
                   "upload": (newest or {}).get("upload") or source.get("upload") or run.get("upload"),
                   "parts": source.get("parts") or run.get("images") or len(imgs) or None,
                   "done": sum(r["status"] == "completed" and r["step"] == "05_assemble" for r in imgs),
                   "failed": len(failed), "output": out is not None,
                   "updated": max([r["updated"] for r in ups + imgs] + ([out["updated"]] if out else [])),
                   "error": next((f"{r['step']}: {r['error']}" for r in errors if r.get("error")), None),
                   "error_key": errors[0]["key"] if errors else None,
                   "instrument": source.get("instrument") or run.get("instrument")}
            for key in ("zero_point", "pixel_scale", "weight", *FITS_KEYS):
                row.setdefault(key, source.get(key))
            if imgs:
                row["ra"], row["dec"] = mean_position(imgs)
            row["ccd"] = None
            row["fwhm"] = fwhms[len(fwhms) // 2] if fwhms else None
            row["psf_stars"] = None
            for key in ("sources", "stars", "galaxies", "undefined"):
                row[key] = sum(r.get(key) or 0 for r in measured) if measured else None
            row["star_pct"] = round(100 * row["stars"] / row["sources"], 1) if row["sources"] else None
            rows.append(row)
        return rows

    # --- the API ------------------------------------------------------------------------------------------

    def runner(self):
        if self.mode == "watch":
            return "stopping" if self.pipeline.signals else "watching"
        try:  # pipeline.py run / watch hold an exclusive lock on <root>/.lock
            with open(self.root / ".lock") as f:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return "running"
        except OSError:
            pass
        return "idle"

    def status(self):
        snap = self.snapshot()
        if snap.status is None:
            def summary(rows):
                ordered = sorted(rows, key=lambda r: r["updated"], reverse=True)
                return ({s: sum(r["status"] == s for r in rows) for s in STATUSES},
                        {s: [r for r in ordered if r["status"] == s][:RECENT] for s in STATUSES if s != "failed"},
                        [r for r in ordered if r["status"] == "failed"])

            counts, recent, failed = summary(snap.exposures)
            images = [r for r in snap.records if r["kind"] == "image" and r["latest"]]
            done = [r for r in snap.exposures if r["status"] == "completed" and r["sources"] is not None]
            steps = []
            for step in STEPS:
                step_counts, step_recent, step_failed = summary([r for r in snap.records if r["step"] == step])
                title, unit, what = STEP_INFO[step]
                steps.append({"step": step, "title": title, "unit": unit, "description": what, "counts": step_counts,
                              "recent": step_recent, "failed": step_failed})
            snap.status = {
                "root": str(self.root), "taken": snap.taken, "scan_seconds": snap.seconds, "models": snap.models,
                "notes": snap.notes, "steps": steps,
                "overall": {"counts": counts, "recent": recent, "failed": failed,
                            "images": {s: sum(r["status"] == s for r in images) for s in STATUSES},
                            "sources": {k: sum(r[k] or 0 for r in done) for k in ("sources", "stars", "galaxies")}},
                "facets": {k: sorted({str(r[k]) for r in snap.records + snap.exposures if r.get(k)})
                           for k in ("instrument", "band")}}
        return {**snap.status, "runner": self.runner(), "now": time.time()}

    def search(self, f):
        f = check_filter(f)
        snap = self.snapshot()
        rows = [r for r in (snap.exposures if f["scope"] == "exposures" else snap.records)
                if matches(r, f, snap.taken)]
        rows.sort(key=lambda r: r["updated"], reverse=True)
        return {"filter": f, "taken": snap.taken, "total": len(rows), "truncated": len(rows) > MAX_ROWS,
                "rows": rows[:MAX_ROWS]}

    def unit(self, query):
        """Everything about one file of one step folder: item.json, error.log, the logs and the files."""
        step, folder, name = (query.get(k, [""])[0] for k in ("step", "folder", "name"))
        if step not in STEPS or folder not in KINDS:
            raise BadRequest("step and folder: a step folder")
        parent = self.pipeline.dir(step, folder)
        if not name or name.startswith(".") or name not in os.listdir(parent):  # only what is listed there
            raise NotFound(f"{step}/{folder}/{name} is not there (any more)")
        path = parent / name
        st = path.lstat()
        out = {"step": step, "folder": folder, "name": name, "status": STATUS[folder], "updated": st.st_ctime}
        if folder == "failed":
            out["retry"] = f"pipeline.py retry {step} {shlex.quote(name)}"
        if not stat.S_ISDIR(st.st_mode):  # an upload waiting in the inbox
            out["file"] = {"size": st.st_size, "modified": st.st_mtime, "symlink": stat.S_ISLNK(st.st_mode)}
            return out
        for key, file in (("item", "item.json"), ("images", "images.json")):
            data = self.load(path / file)
            if data is not None:
                out[key] = data
        out["error_log"] = text_tail(path / "error.log", LOG_LINES)
        logs = sorted([*path.glob("*.log"), *(path / "logs").glob("*.log")])
        out["logs"] = {log.name: text_tail(log, LOG_LINES) for log in logs if log.name != "error.log"}
        files = []
        for folder_path, dirs, names in os.walk(path):
            dirs.sort()
            for n in sorted(names):
                file = Path(folder_path) / n
                try:
                    files.append({"path": file.relative_to(path).as_posix(), "size": file.lstat().st_size})
                except OSError:
                    pass
        out["files"] = files[:300]
        return out

    # --- saved filters and searches -------------------------------------------------------------------------

    def read_json(self, path: Path):
        """A saved file, read afresh (not through the cache: the caller may change what it gets)."""
        try:
            return json.loads(path.read_text())
        except FileNotFoundError:
            return None

    def read_index(self, name):
        data = self.read_json(self.web / name)
        return data if isinstance(data, list) else []

    def write_index(self, name, items):
        self.web.mkdir(exist_ok=True)
        write_new(self.web / name, json.dumps(items, indent=2) + "\n")

    @staticmethod
    def name_of(body):
        if not isinstance(body, dict):
            raise BadRequest("expected an object")
        name = " ".join(str(body.get("name") or "").split())[:120]
        if not name:
            raise BadRequest("name: give it a name")
        return name

    def filters(self, store="filters.json"):
        return self.read_index(store)

    def save_filter(self, body, store="filters.json", check=check_filter):
        """Save a filter under a name (in store: filters.json for files, source_filters.json for sources)."""
        name, f = self.name_of(body), check(body.get("filter") or {})
        with self.files_lock:
            items = self.filters(store)
            same = next((i for i in items if i.get("name") == name), None)
            if same:  # saving under an existing name updates that filter
                same.update(filter=f, saved=time.time())
            else:
                same = {"id": uuid.uuid4().hex, "name": name, "filter": f, "saved": time.time()}
                items.append(same)
            self.write_index(store, items)
        return same

    def delete_filter(self, saved_id, store="filters.json"):
        with self.files_lock:
            items = self.filters(store)
            if not any(i.get("id") == saved_id for i in items):
                raise NotFound("no such saved filter")
            self.write_index(store, [i for i in items if i.get("id") != saved_id])
        return {"deleted": saved_id}

    def searches(self):
        return self.read_index("searches.json")

    def save_search(self, body):
        name = self.name_of(body)
        result = self.search(body.get("filter") or {})
        entry = {"id": uuid.uuid4().hex, "name": name, "saved": time.time(), "scope": result["filter"]["scope"],
                 "total": result["total"], "truncated": result["truncated"]}
        with self.files_lock:
            (self.web / "searches").mkdir(parents=True, exist_ok=True)
            write_new(self.web / "searches" / f"{entry['id']}.json", json.dumps({**entry, **result}) + "\n")
            self.write_index("searches.json", [*self.searches(), entry])
        return entry

    def saved_search(self, saved_id):
        data = self.read_json(self.web / "searches" / f"{saved_id}.json")
        if data is None:
            raise NotFound("no such saved search")
        return data

    def delete_search(self, saved_id):
        with self.files_lock:
            items = self.searches()
            if not any(i.get("id") == saved_id for i in items):
                raise NotFound("no such saved search")
            self.write_index("searches.json", [i for i in items if i.get("id") != saved_id])
            (self.web / "searches" / f"{saved_id}.json").unlink(missing_ok=True)
        return {"deleted": saved_id}


class Handler(BaseHTTPRequestHandler):
    server_version = "stargal-pipeline"

    def log_message(self, *args):  # the watcher's output is for the pipeline
        pass

    def send(self, code, body, content_type="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if content_type.startswith("text/html"):
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def stream(self, name, chunks):
        """A CSV download of unknown length: sent as it is made, the connection closes at its end."""
        try:
            first = next(chunks, "")  # errors in the query show up here, before the 200
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.close_connection = True
            self.wfile.write(first.encode())
            for chunk in chunks:
                self.wfile.write(chunk.encode())
        finally:
            chunks.close()

    def body(self):
        # JSON only: a browser can't send that to another site without its consent (CORS preflight).
        if self.headers.get_content_type() != "application/json":
            raise BadRequest("send JSON (Content-Type: application/json)")
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise BadRequest("request too large")
        return json.loads(self.rfile.read(length) or b"{}")

    def host_allowed(self):
        """Only requests to a local name (no DNS rebinding): localhost, the address it listens on, or
        $PIPELINE_WEB_HOSTS."""
        host = (self.headers.get("Host") or "").strip().lower()
        host = host[1:].split("]")[0] if host.startswith("[") else host.rsplit(":", 1)[0]
        return host in self.server.hosts

    def do_GET(self):
        self.route("GET")

    def do_POST(self):
        self.route("POST")

    def do_DELETE(self):
        self.route("DELETE")

    def route(self, method):
        status: Status = self.server.status
        url = urlsplit(self.path)
        path = url.path.rstrip("/") or "/"
        saved = re.fullmatch(r"/api/(sources/)?(filters|searches)/([^/]+)", path)
        query = parse_qs(url.query)
        try:
            if not self.host_allowed():
                return self.send(403, {"error": "the status page only answers to localhost "
                                                "(add other names to PIPELINE_WEB_HOSTS)"})
            if saved and not SAVED_ID.fullmatch(saved[3]):
                raise NotFound("no such id")
            if method == "GET" and path == "/api/sources/export":
                return self.stream(*status.sources.export(query))
            if method == "GET" and path in ("/", "/index.html"):
                return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if method == "GET" and path.startswith("/guide/"):
                name = path.removeprefix("/guide/")
                if not SHOT_NAME.fullmatch(name) or not (SHOTS / name).is_file():
                    raise NotFound("no such screenshot")
                return self.send(200, (SHOTS / name).read_bytes(), "image/webp")
            sources, source_filters = status.sources, "source_filters.json"
            routes = {
                ("GET", "/api/status"): status.status,
                ("GET", "/api/help"): lambda: {"html": HELP.read_text()},
                ("GET", "/api/guide"): lambda: {"html": GUIDE.read_text()},
                ("GET", "/api/unit"): lambda: status.unit(query),
                ("POST", "/api/search"): lambda: status.search(self.body()),
                ("GET", "/api/filters"): status.filters,
                ("POST", "/api/filters"): lambda: status.save_filter(self.body()),
                ("GET", "/api/searches"): status.searches,
                ("POST", "/api/searches"): lambda: status.save_search(self.body()),
                ("GET", "/api/sources/index"): sources.info,
                ("GET", "/api/sources/cutout"): lambda: status.cutouts.render(query),
                ("POST", "/api/sources/search"): lambda: sources.search(self.body()),
                ("GET", "/api/sources/filters"): lambda: status.filters(source_filters),
                ("POST", "/api/sources/filters"): lambda: status.save_filter(self.body(), source_filters,
                                                                             sources_check),
                ("GET", "/api/sources/searches"): sources.searches,
                ("POST", "/api/sources/searches"): lambda: sources.save_search(self.body()),
            }
            if saved:
                saved_id = saved[3]
                routes = {("DELETE", "/api/filters"): lambda: status.delete_filter(saved_id),
                          ("GET", "/api/searches"): lambda: status.saved_search(saved_id),
                          ("DELETE", "/api/searches"): lambda: status.delete_search(saved_id),
                          ("DELETE", "/api/sources/filters"): lambda: status.delete_filter(saved_id, source_filters),
                          ("GET", "/api/sources/searches"): lambda: sources.saved_search(
                              saved_id, {k: v[0] for k, v in query.items()}),
                          ("DELETE", "/api/sources/searches"): lambda: sources.delete_search(saved_id)}
                path = f"/api/{saved[1] or ''}{saved[2]}"
            handler = routes.get((method, path))
            if handler is None:
                known = any(p == path for _, p in routes)
                return self.send(405 if known else 404, {"error": "method not allowed" if known else "not found"})
            self.send(200, handler())
        except (BrokenPipeError, ConnectionResetError):
            pass
        except NotFound as error:
            self.send(404, {"error": str(error)})
        except ValueError as error:  # BadRequest, bad JSON
            self.send(400, {"error": str(error)})
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            self.send(500, {"error": f"internal error: {type(error).__name__}: {error}"})


def sources_check(f):
    from pipeline_sources import check_filter
    return check_filter(f)


class Server(ThreadingHTTPServer):
    daemon_threads = True


class Server6(Server):
    address_family = socket.AF_INET6


def serve(pipeline, address, mode="watch"):
    """Serve the status page of pipeline at [host:]port in a background thread; None if it can't listen."""
    host, _, port = address.rpartition(":")
    host = host.strip("[]") or "127.0.0.1"
    try:
        server = (Server6 if ":" in host else Server)((host, int(port)), Handler)
    except (OSError, ValueError, OverflowError) as error:
        print(f"status page: can't listen on {address}: {error}", flush=True)
        return None
    server.status = Status(pipeline, mode)
    server.status.sources.start()
    server.hosts = LOOPBACK | {host.lower()} - {"0.0.0.0", "::"} | {
        h.strip().lower() for h in os.environ.get("PIPELINE_WEB_HOSTS", "").split(",") if h.strip()}
    server.thread = threading.Thread(target=server.serve_forever, name="status page", daemon=True)
    server.thread.start()
    shown = "localhost" if host in ("0.0.0.0", "::") else f"[{host}]" if ":" in host else host
    listening = f" (listening on {address})" if shown == "localhost" and host != "localhost" else ""
    print(f"status page: http://{shown}:{server.server_address[1]}/{listening}", flush=True)
    return server
