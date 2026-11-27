#!/usr/bin/env python3
"""Folder-based star/galaxy classification: drop images into pipeline/inbox/, get classified catalogs in
pipeline/output/. Classification only: the model comes from the separate training process.

  ./pipeline.py run                    batch mode: process everything waiting, then exit
  ./pipeline.py watch                  watcher mode: keep running and pick up new uploads as they arrive
  ./pipeline.py status                 what is waiting, running, failed and done in every step
  ./pipeline.py retry STEP [NAME ...]  move failed items of STEP (all, or the named ones) back to its input
  ./pipeline.py web                    only the status page (pipeline_web.py), e.g. after a batch run

The watcher also serves the status page, by default at http://127.0.0.1:8023/ (--web ADDRESS, or off).

Folders, under --root (default pipeline/, inside this repository so the containers can see it):
  inbox -> 01_split/input   drop <name>.fits or <base>.fits.fz, with the matching .weight.fits(.fz) if any
  01_split/                 images.py split: one item per image, one per CCD for a mosaic. Fails when
                            models/ has no model for the image's instrument (e.g. Rubin coadds)
  02_detect/                run_sourcextractor.sh: <name>_cat / _bkg / _var / _seg.fits
  03_psf/                   config/psf_pipeline.sh (REFERENCE=0): psf/<name>_prepsfex.psf
  04_classify/              combined.py cascade: <name>_classified.fits (SE++ catalog + object_type)
  05_assemble/              waits for every image of an exposure, then assemble.py
  output/<exposure>/        <exposure>_cat.fits (all images, with object_type) and run.json
  models/<instrument>/combined.pkl   from the training process, e.g. models/SuprimeCam/combined.pkl
  web/                      the status page: saved filters and searches, the source index (sources.sqlite)
Every step folder has input/ (waiting), work/ (running), processed/ (done) and failed/ (with error.log).

Upload names may use letters, digits and . _ + - only. In 01_split, a unit keeps the upload in upload/ next
to the step's own 01_split.log / error.log; retrying puts upload/ back in the inbox.

An item is a folder: item.json, image/<name>.fits (+ .weight.fits), logs/ and whatever the steps added. Steps
only add files, so passing an item on is a hardlink copy (no extra disk space) and processed/ keeps each
step's copy for free. Claiming is a rename into work/, so an item never runs twice; after Ctrl-C or a crash,
the next start resumes whatever was in work/. An upload is claimed once it hasn't changed for SETTLE_SECONDS
(copy the weight map before or together with its image). An exposure with a failed image waits in
05_assemble/input until that image is retried.

On the host, every step runs in a container (stargal-python, sourcextractor:1.1.0-conda). pipeline.Dockerfile
packs the whole pipeline into one image instead: there NO_DOCKER=1 makes the steps local processes and the
pipeline folder is the /data volume (PIPELINE_ROOT).
"""
import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent
# Set in pipeline.Dockerfile's image, which has every tool installed: steps run as local processes.
NO_DOCKER = os.environ.get("NO_DOCKER") == "1"
SE_IMAGE, PY_IMAGE = "sourcextractor:1.1.0-conda", "stargal-python"
DOCKERFILES = {PY_IMAGE: "python_tools.Dockerfile", SE_IMAGE: "conda_sourcextractor_1_1_0.Dockerfile"}
STEPS = ("01_split", "02_detect", "03_psf", "04_classify", "05_assemble")
KINDS = ("input", "work", "processed", "failed")
# Items each step runs at once. SE++ and PSFEx use 4 threads each; the cascade shares out the CPUs.
WORKERS = {"01_split": 1, "02_detect": 2, "03_psf": 3, "04_classify": 2, "05_assemble": 1}
SETTLE_SECONDS = 5
POLL_SECONDS = 2
# How long a stop waits for the interrupted steps before killing them. In pipeline.Dockerfile's image it stays
# below `docker stop`'s default 10 s, after which Docker kills the whole container.
STOP_GRACE_SECONDS = 8 if NO_DOCKER else 30
# Upload names the steps can pass around: the shell steps split images.py's output on whitespace, and
# CFITSIO reads brackets in a path as an HDU or filter.
SAFE_NAME = re.compile(r"[A-Za-z0-9._+-]+")
# Docker label on every step container, with the pipeline folder as its value: a container that outlives its
# `docker run` client (killed on a forced stop, or the runner crashed) can still be found and stopped.
LABEL = "stargal.pipeline"


class StepFailed(Exception):
    def __init__(self, message, log: Path | None = None):
        super().__init__(message)
        self.log = log


def iso(timestamp=None):
    return datetime.fromtimestamp(timestamp or time.time(), timezone.utc).isoformat(timespec="seconds")


def arg(path):
    """path as the steps see it: relative to the repository, which the containers mount as their working
    directory, or absolute when the steps run locally (NO_DOCKER)."""
    path = Path(path).resolve()
    return str(path) if NO_DOCKER else path.relative_to(REPO).as_posix()


def link_or_copy(src, dst):
    """Hardlink, or copy where the filesystem has no hardlinks (e.g. some Docker Desktop bind mounts)."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_new(path: Path, text):
    """Write path as a new file, never in place: the old one may be hardlinked into processed/."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def replace_dir(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    os.rename(src, dst)


def link_tree(src: Path, dst: Path):
    """Hardlink copy of src at dst, built under a hidden name so dst appears complete or not at all."""
    tmp = dst.with_name(f".{dst.name}.tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(src, tmp, copy_function=link_or_copy)
    os.rename(tmp, dst)


def visible(folder: Path):
    return sorted(p for p in folder.iterdir() if not p.name.startswith(".")) if folder.exists() else []


def tail(path: Path, n):
    return path.read_text(errors="replace").splitlines()[-n:]


def sha256(path: Path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fits_header(path: Path, hdu=0):
    """{keyword: value} of one HDU's header, read with the standard library (strings, numbers, booleans)."""
    with open(path, "rb") as f:
        for index in range(hdu + 1):
            cards = {}
            while "END" not in cards:
                block = f.read(2880)
                if len(block) < 2880:
                    raise ValueError(f"{path.name}: no HDU {hdu}")
                for i in range(0, 2880, 80):
                    card = block[i:i + 80].decode("ascii", "replace")
                    key = card[:8].strip()
                    if key == "END":
                        cards["END"] = True
                        break
                    if card[8:10] == "= ":
                        cards[key] = card_value(card[10:])
            if index < hdu:  # skip the data: BITPIX/8 bytes x GCOUNT x (PCOUNT + NAXIS1 x NAXIS2 x ...)
                size = 0
                if cards.get("NAXIS"):
                    size = 1
                    for axis in range(1, cards["NAXIS"] + 1):
                        size *= cards[f"NAXIS{axis}"]
                    size = abs(cards["BITPIX"]) // 8 * cards.get("GCOUNT", 1) * (cards.get("PCOUNT", 0) + size)
                f.seek(-(-size // 2880) * 2880, 1)
    del cards["END"]
    return cards


def card_value(text):
    text = text.strip()
    if text.startswith("'"):  # a string: '' is a quote, trailing blanks don't count
        value, i = "", 1
        while i < len(text):
            if text[i] == "'":
                if text[i + 1:i + 2] != "'":
                    break
                i += 1
            value += text[i]
            i += 1
        return value.rstrip()
    text = text.split("/", 1)[0].strip()
    if text in ("T", "F"):
        return text == "T"
    for kind in (int, float):
        try:
            return kind(text.replace("D", "E"))
        except ValueError:
            pass
    return text or None


def upload_kind(name):
    """('image' | 'weight' | 'other', base, suffix) of an inbox file name; suffix is .fits or .fits.fz."""
    for suffix in (".weight.fits.fz", ".weight.fits"):
        if name.endswith(suffix):
            return "weight", name.removesuffix(suffix), suffix.removeprefix(".weight")
    for suffix in (".fits.fz", ".fits"):
        if name.endswith(suffix):
            return "image", name.removesuffix(suffix), suffix
    return "other", name, ""


def docker(image, *args, env=(), amd64=False, label=None):
    """docker run as the host user (files stay theirs) with the repository at /work; --init so SIGINT stops it."""
    cmd = ["docker", "run", "--rm", "--init", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
           "-v", f"{REPO}:/work", "-w", "/work"]
    if amd64:
        cmd += ["--platform", "linux/amd64"]
    if label:
        cmd += ["--label", label]
    for key, value in env:
        cmd += ["-e", f"{key}={value}"]
    return cmd + [image, *args]


class Pipeline:
    def __init__(self, root: Path):
        self.root = root
        self.inbox = root / "01_split" / "input"
        self.models = root / "models"
        self.output = root / "output"
        self.seen = {}  # inbox path -> ((size, mtime), time first seen like that)
        self.stuck = {}  # inbox name -> why it can't be taken from the inbox (left alone until it changes)
        self.signals = 0  # SIGINT / SIGTERM received; the handler only counts, the loop acts on it
        self.stop = threading.Event()  # set by the loop once stopping: failing steps are then "interrupted"
        self.procs = set()
        self.lock = threading.Lock()
        self.versions = {}
        self.label = f"{LABEL}={root}"
        self.running = {}  # (step, unit name) -> start time, for the status page

    def dir(self, step, kind):
        return self.root / step / kind

    def model_path(self, instrument):
        return self.models / instrument / "combined.pkl"

    def say(self, step, name, message):
        with self.lock:
            print(f"{datetime.now():%H:%M:%S} [{step}] {name}: {message}", flush=True)

    def setup(self):
        for step in STEPS:
            for kind in KINDS:
                self.dir(step, kind).mkdir(parents=True, exist_ok=True)
        self.models.mkdir(exist_ok=True)
        self.output.mkdir(exist_ok=True)
        inbox = self.root / "inbox"
        if not inbox.exists() and not inbox.is_symlink():
            inbox.symlink_to(Path("01_split") / "input")

    def prepare(self):
        """Build the images and note the versions run.json records."""
        if NO_DOCKER:
            self.versions = {"git_commit": os.environ.get("GIT_COMMIT", "unknown"), "runtime": "pipeline.Dockerfile"}
            return
        for tag, dockerfile in DOCKERFILES.items():
            print(f"building {tag} ({dockerfile})", flush=True)
            subprocess.run(["docker", "build", "-q", "-f", dockerfile, "-t", tag, "."], cwd=REPO, check=True,
                           stdout=subprocess.DEVNULL)
        images = {tag: subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", tag], capture_output=True,
                                      text=True, check=True).stdout.strip() for tag in DOCKERFILES}
        git = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
        self.versions = {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
                         "docker_images": images}

    # --- running commands -------------------------------------------------------------------------------

    def exec(self, what, log: Path, cmd, env=None):
        """Run cmd from the repository, output in log (a new file); StepFailed if it exits non-zero."""
        log.parent.mkdir(parents=True, exist_ok=True)
        log.unlink(missing_ok=True)
        with open(log, "w") as f:
            f.write(" ".join([*(f"{k}={v}" for k, v in (env or {}).items()), *cmd]) + "\n")
            f.flush()
            # Own session: Ctrl-C reaches only this runner, which then interrupts the steps itself.
            p = subprocess.Popen(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 env=None if env is None else {**os.environ, **env}, start_new_session=True)
            with self.lock:
                self.procs.add(p)
            try:
                code = p.wait()
            finally:
                with self.lock:
                    self.procs.discard(p)
        if code:
            raise StepFailed(f"{what} exited with code {code}", log)

    def interrupt(self, sig=signal.SIGINT):
        with self.lock:
            for p in self.procs:
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    pass

    def tool(self, image, *args, env=(), amd64=False):
        """(command, extra environment) running args in image, or directly where the tools are installed."""
        if NO_DOCKER:
            return list(args), dict(env)
        return docker(image, *args, env=env, amd64=amd64, label=self.label), None

    def kill_containers(self):
        """Stop the step containers started for this pipeline folder: killing `docker run` doesn't stop them."""
        if NO_DOCKER:
            return 0
        ids = subprocess.run(["docker", "ps", "-q", "--filter", f"label={self.label}"], capture_output=True,
                             text=True).stdout.split()
        if ids:
            subprocess.run(["docker", "kill", *ids], capture_output=True)
            subprocess.run(["docker", "wait", *ids], capture_output=True)  # gone (--rm) or exited
        return len(ids)

    @staticmethod
    def expect(item: Path, names):
        missing = [n for n in names if not (item / n).exists()]
        if missing:
            raise StepFailed(f"missing output: {', '.join(missing)}")

    # --- the steps --------------------------------------------------------------------------------------

    def split(self, unit: Path):
        """01_split. unit is work/<base>/ with the upload (+ weight) in upload/; returns the item folders it made."""
        upload = next(p for p in visible(unit / "upload") if upload_kind(p.name)[0] == "image")
        staging = unit / "items"
        if staging.exists():
            shutil.rmtree(staging)
        log = unit / "01_split.log"
        self.exec("images.py split", log,
                  *self.tool(PY_IMAGE, "python", "images.py", "split", arg(upload), arg(staging)))
        items = visible(staging)
        if not items:
            raise StepFailed("images.py split made no items", log)
        # What the upload holds, for the status page; kept in processed/ or failed/ (also without a model).
        infos = [{k: v for k, v in read_json(item / "item.json").items() if k != "history"} for item in items]
        write_new(unit / "images.json", json.dumps(infos, indent=2) + "\n")
        for item in items:
            info = read_json(item / "item.json")
            model = self.model_path(info["instrument"])
            if not model.exists():
                raise StepFailed(f"no model for instrument {info['instrument']!r} (expected {arg(model)}); "
                                 "install one from the training process, then retry 01_split")
            where = self.find(item.name)
            if where:
                raise StepFailed(f"{item.name} is already in the pipeline ({where}): retry or delete it there, "
                                 "then retry 01_split")
        for item in items:
            (item / "logs").mkdir(exist_ok=True)
            link_or_copy(log, item / "logs" / "01_split.log")
        return items

    def detect(self, item: Path, info):
        name = info["name"]
        # SKIP_BUILD: prepare() built the images once (and recorded their IDs); DOCKER_LABEL as for our own runs.
        self.exec("run_sourcextractor.sh", item / "logs" / "02_detect.log", ["./run_sourcextractor.sh"],
                  {"SAMPLES": arg(item / "image"), "OUTPUT": arg(item), "SKIP_BUILD": "1", "DOCKER_LABEL": self.label})
        self.expect(item, [f"{name}{s}.fits" for s in ("_cat", "_bkg", "_var", "_seg")])

    def psf(self, item: Path, info):
        name = info["name"]
        self.exec("psf_pipeline.sh", item / "logs" / "03_psf.log",
                  *self.tool(SE_IMAGE, "bash", "config/psf_pipeline.sh", name, amd64=True,
                             env=[("SAMPLES", arg(item / "image")), ("OUTPUT", arg(item)), ("REFERENCE", "0")]))
        self.expect(item, [f"psf/{name}_prepsfex.psf"])
        for scratch in (f"{name}.fits", f"{name}.weight.fits", f"{name}_prepsfex.cat"):  # psf_pipeline.sh inputs
            (item / "psf" / scratch).unlink(missing_ok=True)
        try:  # PSFEx's PSF size and star count, for the status page
            header = fits_header(item / "psf" / f"{name}_prepsfex.psf", 1)
            return {"psf_fwhm_px": header.get("PSF_FWHM"), "psf_stars": header.get("ACCEPTED")}
        except (OSError, ValueError, KeyError, TypeError):
            return {}

    def classify(self, item: Path, info):
        name, model = info["name"], self.model_path(info["instrument"])
        if not model.exists():
            raise StepFailed(f"no model for instrument {info['instrument']!r} (expected {arg(model)})")
        jobs = max(1, (os.cpu_count() or 1) // WORKERS["04_classify"])
        self.exec("combined.py cascade", item / "logs" / "04_classify.log",
                  *self.tool(PY_IMAGE, "python", "-W", "ignore", "combined.py", "cascade",
                             "--samples", arg(item / "image"), "--output", arg(item), "--only", name,
                             "--model", arg(model), "--jobs", str(jobs), "--catalog-suffix", "_classified",
                             "--summary"))
        self.expect(item, [f"{name}_classified.fits", f"{name}_cascade.fits", f"{name}_summary.json"])
        return {"model": arg(model), "model_sha256": sha256(model), **read_json(item / f"{name}_summary.json")}

    def assemble(self, parts, infos, start):
        exposure = infos[0]["exposure"]
        tmp, final, old = (self.output / n for n in (f".{exposure}.tmp", exposure, f".{exposure}.old"))
        for leftover in (tmp, old):
            if leftover.exists():
                shutil.rmtree(leftover)
        log = parts[0] / "logs" / "05_assemble.log"
        try:
            self.exec("assemble.py", log, *self.tool(PY_IMAGE, "python", "assemble.py", arg(tmp), *map(arg, parts)))
        finally:  # every part gets the log, also when assemble.py failed
            for part in parts[1:]:
                (part / "logs" / log.name).unlink(missing_ok=True)
                if log.exists():
                    link_or_copy(log, part / "logs" / log.name)
        write_new(tmp / "run.json", json.dumps(self.run_record(infos, start), indent=2) + "\n")
        if final.exists():
            os.rename(final, old)
        os.rename(tmp, final)
        if old.exists():
            shutil.rmtree(old)

    def run_record(self, infos, start):
        images, models = [], []
        for info in sorted(infos, key=lambda i: i["part"]):
            last = {h["step"]: h for h in info["history"] if h["status"] == "ok"}
            images.append({"name": info["name"], "part": info["part"],
                           "seconds": {step: h["seconds"] for step, h in last.items()}})
            classify = last.get("04_classify", {})
            model = {"path": classify.get("model"), "sha256": classify.get("model_sha256")}
            if model not in models:
                models.append(model)
        return {"exposure": infos[0]["exposure"], "upload": infos[0]["upload"],
                "instrument": infos[0]["instrument"], "images": len(infos), "finished": iso(),
                "assemble_seconds": round(time.time() - start, 1), "model": models[0] if len(models) == 1 else models,
                **self.versions, "per_image": images}

    # --- moving items between folders -------------------------------------------------------------------

    def find(self, name, after="01_split"):
        """Where an item called name is waiting, running or failed in the steps after `after` ('' if nowhere).
        01_split admits an item only if it is nowhere, so there is at most one such copy of any item."""
        for step in STEPS[STEPS.index(after) + 1:]:
            for kind in ("input", "work", "failed"):
                if (self.dir(step, kind) / name).exists():
                    return f"{step}/{kind}"
        return ""

    def record(self, item: Path, step, start, status, **extra):
        info = read_json(item / "item.json")
        info["history"].append({"step": step, "start": iso(start), "seconds": round(time.time() - start, 1),
                                "status": status, **extra})
        write_new(item / "item.json", json.dumps(info, indent=2) + "\n")

    def done_marker(self, step, name):
        """Exists while step's results for name (an item, or for 05_assemble an exposure) are being handed on."""
        return self.dir(step, "work") / f".{name}.done"

    def finish(self, step, unit: Path, outputs):
        """step succeeded on unit: hand outputs to the next step, then archive unit. Resumable after a crash."""
        marker = self.done_marker(step, unit.name)
        marker.touch()
        nxt = self.dir(STEPS[STEPS.index(step) + 1], "input")
        for out in outputs:
            # Already somewhere downstream only if an interrupted run handed it on (and maybe it moved on since).
            if not self.find(out.name, after=step):
                link_tree(out, nxt / out.name)
        if step == "01_split" and (unit / "items").exists():
            shutil.rmtree(unit / "items")
        replace_dir(unit, self.dir(step, "processed") / unit.name)
        marker.unlink()

    def finish_exposure(self, exposure, parts):
        """05_assemble published output/<exposure>/: archive all its items (one marker, so all or none)."""
        marker = self.done_marker("05_assemble", exposure)
        marker.touch()
        for part in parts:
            replace_dir(part, self.dir("05_assemble", "processed") / part.name)
        marker.unlink()

    def fail(self, step, units, error, start, trace):
        message = str(error) if isinstance(error, StepFailed) else f"{type(error).__name__}: {error}"
        log = error.log if isinstance(error, StepFailed) else None
        details = []  # read once: the log may sit in one of the units, which the loop moves away
        if log is not None and log.exists():
            details = ["", f"last lines of {log.name}:", *tail(log, 40)]
        elif not isinstance(error, StepFailed):
            details = ["", trace]
        for unit in units:
            lines = [f"step:  {step}", f"time:  {iso()}", f"error: {message}", *details]
            if (unit / "item.json").exists():
                self.record(unit, step, start, "failed", error=message)
            if step == "01_split" and (unit / "items").exists():
                shutil.rmtree(unit / "items")
            write_new(unit / "error.log", "\n".join(lines) + "\n")
            replace_dir(unit, self.dir(step, "failed") / unit.name)
        self.say(step, units[0].name if len(units) == 1 else f"{len(units)} items", f"FAILED: {message}")

    def move_upload(self, unit: Path, entries):
        """Claim inbox entries (an upload and its weight map, or something rejected) into unit/upload/."""
        (unit / "upload").mkdir(parents=True)
        for entry in entries:
            if entry is not None:
                os.rename(entry, unit / "upload" / entry.name)

    def reject(self, unit: Path, entries, why):
        self.move_upload(unit, entries)
        self.fail("01_split", [unit], StepFailed(why), time.time(), "")

    def unclaim_upload(self, unit: Path):
        """Put the upload of a 01_split work/ or failed/ unit back in the inbox. Returns the names that block it
        (nothing is moved then): the inbox already has an entry of that name, e.g. a newer upload."""
        entries = visible(unit / "upload")
        clashes = [e.name for e in entries if os.path.lexists(self.inbox / e.name)]
        if clashes or not (unit / "upload").is_dir():
            return clashes or ["(no upload/ folder)"]
        for entry in entries:
            os.rename(entry, self.inbox / entry.name)
        shutil.rmtree(unit)
        return []

    def to_input(self, step, unit: Path):
        """Return a claimed unit to its step's input/ (to redo the step)."""
        dst = self.dir(step, "input") / unit.name
        if dst.exists():  # a second copy of the same hand-over: keep the pristine one in input/
            shutil.rmtree(unit)
        else:
            os.rename(unit, dst)

    def recover(self):
        """Resume what a stopped or crashed run left in work/: finish it if the step had succeeded, else redo it."""
        leftovers = [*self.output.glob(".*.tmp"), *self.output.glob(".*.old"),  # assemble()
                     *(p for step in STEPS[1:] for p in self.dir(step, "input").glob(".*.tmp"))]  # link_tree()
        for tmp in leftovers:
            if tmp.is_dir() and not tmp.is_symlink():
                shutil.rmtree(tmp)
        for step in STEPS:
            work = self.dir(step, "work")
            for unit in visible(work):
                if step == "05_assemble":
                    exposure = read_json(unit / "item.json")["exposure"]
                    if self.done_marker(step, exposure).exists():
                        replace_dir(unit, self.dir(step, "processed") / unit.name)
                        action = "finished"
                    else:
                        self.to_input(step, unit)
                        action = "back in input/"
                elif self.done_marker(step, unit.name).exists():
                    self.finish(step, unit, visible(unit / "items") if step == "01_split" else [unit])
                    action = "finished"
                elif step == "01_split":
                    clashes = self.unclaim_upload(unit)
                    if clashes:
                        self.fail(step, [unit], StepFailed(f"not put back in the inbox, which already has "
                                                           f"{', '.join(clashes)}"), time.time(), "")
                        continue
                    action = "back in the inbox"
                else:
                    self.to_input(step, unit)
                    action = "back in input/"
                self.say(step, unit.name, f"left over from the last run: {action}")
            for marker in work.glob(".*.done"):
                marker.unlink()

    # --- claiming (main thread only) --------------------------------------------------------------------

    def settled(self, path: Path, now):
        st = path.stat()
        key = (st.st_size, st.st_mtime_ns)
        seen = self.seen.get(path)
        if seen is None or seen[0] != key:
            self.seen[path] = (key, now)
            return False
        return now - seen[1] >= SETTLE_SECONDS

    def claim(self, step, n):
        if n <= 0:
            return []
        if step == "01_split":
            return self.claim_uploads(n)
        if step == "05_assemble":
            return self.claim_exposures(n)
        units = []
        for item in [p for p in visible(self.dir(step, "input")) if p.is_dir()][:n]:
            units.append(self.dir(step, "work") / item.name)
            os.rename(item, units[-1])
        return units

    def claim_uploads(self, n):
        """Claim settled uploads (with their weight maps) into 01_split/work/; fail what can't be processed."""
        now, units = time.time(), []
        entries = {p.name: p for p in visible(self.inbox)}
        self.seen = {p: s for p, s in self.seen.items() if p.name in entries}
        self.stuck = {name: why for name, why in self.stuck.items() if name in entries}
        for name, path in entries.items():
            kind, base, suffix = upload_kind(name)
            if kind == "weight" or name in self.stuck or (kind == "image" and len(units) >= n):
                continue
            weight = entries.get(f"{base}.weight{suffix}") if kind == "image" else None
            try:
                broken = [e.name for e in (path, weight) if e is not None and e.is_symlink() and not e.exists()]
                if not broken and not (self.settled(path, now) and (weight is None or self.settled(weight, now))):
                    continue
                why = (f"a symlink to a missing file: {', '.join(broken)}" if broken
                       else "a folder: drop the .fits files themselves" if path.is_dir()
                       else "not a .fits or .fits.fz" if kind == "other"
                       else "unsupported characters in the name: use letters, digits and . _ + -"
                       if not SAFE_NAME.fullmatch(name) else None)
                unit = self.dir("01_split", "work") / (name if why else base)
                if unit.exists():
                    continue
                if why:
                    self.reject(unit, [path, weight], why)
                else:
                    self.move_upload(unit, [path, weight])
                    units.append(unit)
            except FileNotFoundError:
                continue  # removed or renamed while we looked: the next pass sees what is there now
            except OSError as error:
                self.stuck[name] = str(error)
                self.say("01_split", name, f"left in the inbox, can't take it: {error}")
        return units

    def claim_exposures(self, n):
        groups = {}
        for item in visible(self.dir("05_assemble", "input")):
            if item.is_dir():
                groups.setdefault(read_json(item / "item.json")["exposure"], []).append(item)
        units = []
        for exposure, items in sorted(groups.items()):
            if len(units) < n and len(items) >= read_json(items[0] / "item.json")["parts"]:
                parts = [self.dir("05_assemble", "work") / item.name for item in items]
                for item, part in zip(items, parts):
                    os.rename(item, part)
                units.append(parts)
        return units

    def uploads_waiting(self):
        return any(upload_kind(p.name)[0] != "weight" and p.name not in self.stuck for p in visible(self.inbox))

    # --- the loop ---------------------------------------------------------------------------------------

    def process(self, step, unit):
        """Run step on a claimed unit (a work/ folder; for 05_assemble, the list of an exposure's items)."""
        start = time.time()
        units = unit if step == "05_assemble" else [unit]
        label = read_json(units[0] / "item.json")["exposure"] if step == "05_assemble" else unit.name
        self.say(step, label, "started")
        with self.lock:
            self.running.update({(step, u.name): start for u in units})
        try:
            if step == "01_split":
                items = self.split(unit)
                for item in items:
                    self.record(item, step, start, "ok")
                self.finish(step, unit, items)
                done = f"{len(items)} image(s)"
            elif step == "05_assemble":
                infos = [read_json(part / "item.json") for part in units]
                self.assemble(units, infos, start)
                for part in units:
                    self.record(part, step, start, "ok")
                self.finish_exposure(label, units)
                done = f"output/{label}/"
            else:
                extra = getattr(self, {"02_detect": "detect", "03_psf": "psf", "04_classify": "classify"}[step])(
                    unit, read_json(unit / "item.json")) or {}
                self.record(unit, step, start, "ok", **extra)
                self.finish(step, unit, [unit])
                done = "ok"
            self.say(step, label, f"{done} in {time.time() - start:.0f} s")
        except Exception as error:
            if self.stop.is_set():
                self.say(step, label, "interrupted; resumes on the next start")
            else:
                self.fail(step, units, error, start, traceback.format_exc())
        finally:
            with self.lock:
                for u in units:
                    self.running.pop((step, u.name), None)

    def on_signal(self, *_):
        """SIGINT / SIGTERM: only count. A handler runs between two bytecodes of the main thread, so taking a
        lock or printing here can deadlock with the code it interrupted; the loop does the stopping."""
        self.signals += 1

    def nap(self, seconds):
        end = time.time() + seconds
        while not self.signals and time.time() < end:
            time.sleep(0.1)

    def loop(self, watch):
        running = {step: set() for step in STEPS}
        pending = lambda: [f for fs in running.values() for f in fs if not f.done()]
        with ThreadPoolExecutor(max_workers=sum(WORKERS.values())) as pool:
            while not self.signals:
                started = False
                for step in STEPS:
                    for future in [f for f in running[step] if f.done()]:
                        running[step].discard(future)
                        if future.exception():
                            self.say(step, "-", f"internal error: {future.exception()!r}")
                    for unit in self.claim(step, WORKERS[step] - len(running[step])):
                        running[step].add(pool.submit(self.process, step, unit))
                        started = True
                busy = any(running.values())
                if not (watch or started or busy or self.uploads_waiting()):
                    break
                self.nap(0.5 if started or busy else POLL_SECONDS)
            if self.signals:
                self.stop.set()  # before interrupting, so the steps that exit report "interrupted", not failed
                self.say("stop", "-", "interrupting the running steps, which resume on the next start "
                         "(again to force)")
                self.interrupt()
                deadline = time.time() + STOP_GRACE_SECONDS
                while pending() and time.time() < deadline and self.signals < 2:
                    time.sleep(0.2)
                if pending():
                    self.interrupt(signal.SIGKILL)
                    self.kill_containers()

    # --- status and retry -------------------------------------------------------------------------------

    def status(self):
        print(f"{'step':12s} {'input':>6s} {'work':>6s} {'processed':>10s} {'failed':>7s}")
        for step in STEPS:
            n = [len(visible(self.dir(step, kind))) for kind in KINDS]
            print(f"{step:12s} {n[0]:6d} {n[1]:6d} {n[2]:10d} {n[3]:7d}")
        print(f"output: {len(visible(self.output))} exposure(s); "
              f"models: {', '.join(p.parent.name for p in sorted(self.models.glob('*/combined.pkl'))) or 'none'}")

        names = [p.name for p in visible(self.inbox)]
        images = {upload_kind(n)[1:] for n in names if upload_kind(n)[0] == "image"}
        orphans = [n for n in names if upload_kind(n)[0] == "weight" and upload_kind(n)[1:] not in images]
        if orphans:
            print(f"inbox: weight maps without their image (not processed): {', '.join(orphans)}")

        groups = {}
        for item in visible(self.dir("05_assemble", "input")):
            info = read_json(item / "item.json")
            groups.setdefault(info["exposure"], []).append(info)
        for exposure, infos in sorted(groups.items()):
            others = [f"{item.name} in {step}/{kind}" for step in STEPS[1:4] for kind in ("input", "work", "failed")
                      for item in visible(self.dir(step, kind)) if item.name.startswith(exposure)
                      and (item / "item.json").exists() and read_json(item / "item.json")["exposure"] == exposure]
            print(f"waiting: {exposure} has {len(infos)}/{infos[0]['parts']} images ready"
                  + (f"; {', '.join(others)}" if others else ""))

        for step in STEPS:
            for unit in visible(self.dir(step, "failed")):
                log = unit / "error.log"
                lines = log.read_text().splitlines() if log.exists() else []
                error = next((line.removeprefix("error:").strip() for line in lines if line.startswith("error:")), "?")
                print(f"failed: {step}/{unit.name}: {error}")

    def retry(self, step, names):
        failed = self.dir(step, "failed")
        for unit in [failed / name for name in names] if names else visible(failed):
            if not unit.exists():
                print(f"{step}: no failed item {unit.name}")
                continue
            if step == "01_split":
                clashes = self.unclaim_upload(unit)
                print(f"{step}: {unit.name} left in failed/, the inbox already has {', '.join(clashes)}" if clashes
                      else f"{step}: {unit.name} back in the inbox")
                continue
            dst = self.dir(step, "input") / unit.name
            if dst.exists():
                print(f"{step}: {unit.name} is already in input/")
                continue
            (unit / "error.log").unlink(missing_ok=True)
            os.rename(unit, dst)
            print(f"{step}: {unit.name} back in input/")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("PIPELINE_ROOT", REPO / "pipeline")),
                        help="pipeline folder (default: $PIPELINE_ROOT, else pipeline/ in this repository)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run", help="batch mode: process everything waiting, then exit")
    watch = sub.add_parser("watch", help="watcher mode: keep running and pick up new uploads")
    web = sub.add_parser("web", help="only serve the status page (nothing is processed)")
    for p in (watch, web):
        p.add_argument("--web", default=os.environ.get("PIPELINE_WEB", "127.0.0.1:8023"), metavar="ADDRESS",
                       help="[host:]port of the status page, or off (default: $PIPELINE_WEB, else 127.0.0.1:8023)")
    sub.add_parser("status", help="show what is waiting, running, failed and done")
    retry = sub.add_parser("retry", help="move failed items of a step back to its input")
    retry.add_argument("step", choices=STEPS)
    retry.add_argument("names", nargs="*", help="item names (default: every failed item of the step)")
    args = parser.parse_args()

    root = args.root.resolve()
    if not NO_DOCKER and not root.is_relative_to(REPO):
        sys.exit(f"--root {root} must be inside {REPO}: the containers only see the repository")
    pipeline = Pipeline(root)
    pipeline.setup()
    if args.command == "status":
        pipeline.status()
        return
    if args.command == "retry":
        pipeline.retry(args.step, args.names)
        return
    if args.command == "web":
        if args.web == "off":
            sys.exit("web --web off: nothing to do")
        import pipeline_web
        server = pipeline_web.serve(pipeline, args.web, mode="web")
        if server is None:
            sys.exit(1)
        stop = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):  # also where a shell started it with SIGINT ignored
            signal.signal(sig, lambda *_: stop.set())
        while not stop.wait(1):
            pass
        server.shutdown()
        return

    lock = open(root / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"another pipeline.py run/watch is using {root}")
    pipeline.prepare()
    # We hold the lock, so step containers still running for this folder were orphaned by an earlier run that
    # was killed or crashed: stop them before their items go back to input/ and get redone.
    if pipeline.kill_containers():
        print("stopped step containers left running by an earlier run", flush=True)
    pipeline.recover()
    signal.signal(signal.SIGINT, pipeline.on_signal)
    signal.signal(signal.SIGTERM, pipeline.on_signal)
    server = None
    if args.command == "watch" and args.web != "off":
        import pipeline_web
        server = pipeline_web.serve(pipeline, args.web)  # None if it can't start: the watcher runs anyway
    print(f"{'watching' if args.command == 'watch' else 'processing'} {arg(root)}/inbox", flush=True)
    pipeline.loop(watch=args.command == "watch")
    if server is not None:
        server.shutdown()
    if pipeline.signals:
        sys.exit(130)
    print()
    pipeline.status()


if __name__ == "__main__":
    main()
