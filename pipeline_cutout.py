"""Source images for the status page's source search: one source and what is around it, made when asked for.
Standard library only, like the rest of the page: the FITS images are read with struct and array, the PNG is
written with zlib.

What it reads, all from the files 02_detect wrote in the source's item folder (later steps hardlink them on):
  - image/<name>.fits: the pixels;
  - <name>_seg.fits: SE++'s segmentation map, where each pixel holds the detection_id of the detection it is
    part of (0: sky). Detections smaller than the minimum area keep a label but have no catalog row, so they
    count as sky. The sources one detection was deblended into share its label: a shared pixel goes to the
    source, among those whose bounding box holds it, whose shape ellipse is closest. That split is an
    estimate (on Suprime-Cam it gives the catalog's n_detected_pixels exactly for about two thirds of the
    deblended sources, within 7% for nine in ten); every other footprint is exact;
  - <name>_bkg.fits and <name>_var.fits: the background taken off, and the noise the brightness is scaled to;
  - <name>_cat.fits: the source's centroid and the bounding box of its footprint (pixel_boundaries_*), and the
    same for the sources around it.
The default view is the square around the source's centre that holds its whole footprint, MARGIN times as wide
(at least MIN_DEFAULT pixels); any other size can be asked for, up to the whole image. A view wider than
MAX_OUTPUT pixels is binned: each output pixel is the mean of a block, and belongs to whoever owns the block's
centre. Outlines are SVG paths in output pixels; the page draws them over the PNG.
"""
import array
import base64
import math
import struct
import sys
import threading
import time
import zlib
from collections import OrderedDict

from pipeline import KINDS, STEPS
from pipeline_sources import header, read_table, signature
from pipeline_web import BadRequest, NotFound

MARGIN = 1.5  # the default view: the footprint's half-width times this, around the source's centre
MIN_DEFAULT = 25  # pixels: the smallest default view (sources a few pixels wide)
MIN_SIZE = 7
MAX_OUTPUT = 400  # output pixels per side; wider views are binned
RENDERS = 2  # images made at once (each takes a CPU for a moment)
CATALOGS = 8  # catalogs kept parsed
STRETCHES = ("asinh", "linear", "faint")
NO_DATA, OUTSIDE = -1, -2  # owners of a pixel besides 0 (sky) and source ids: off the image, off the view
COLUMNS = ("source_id", "detection_id", "pixel_centroid_x", "pixel_centroid_y", "pixel_boundaries_min_x",
           "pixel_boundaries_max_x", "pixel_boundaries_min_y", "pixel_boundaries_max_y", "ellipse_cxx",
           "ellipse_cyy", "ellipse_cxy", "ellipse_a", "ellipse_b", "ellipse_theta", "n_detected_pixels")
TYPECODES = {8: "B", 16: "h", 32: "i", 64: "q", -32: "f", -64: "d"}  # BITPIX -> array type


def data_size(h):
    """Bytes of an HDU's data, without the padding to 2880."""
    if not h.get("NAXIS"):
        return 0
    return abs(h["BITPIX"]) // 8 * h.get("GCOUNT", 1) * (
        h.get("PCOUNT", 0) + math.prod(h[f"NAXIS{n}"] for n in range(1, h["NAXIS"] + 1)))


class Image:
    """The first 2-D image HDU of a FITS file, read a piece of a row at a time. Use it in a with block."""

    def __init__(self, path):
        self.path, self.file = path, open(path, "rb")
        try:
            while True:
                h = header(self.file)  # ValueError past the last HDU
                start = self.file.tell()
                if h.get("ZIMAGE"):
                    raise ValueError(f"{path.name}: a tile-compressed image, which can't be read here")
                if h.get("NAXIS") == 2 and h.get("XTENSION", "IMAGE") == "IMAGE":
                    break
                self.file.seek(start + -(-data_size(h) // 2880) * 2880)
            self.header, self.start, self.width, self.height = h, start, h["NAXIS1"], h["NAXIS2"]
            self.code, self.size = TYPECODES[h["BITPIX"]], abs(h["BITPIX"]) // 8
            if array.array(self.code).itemsize != self.size:
                raise ValueError(f"{path.name}: BITPIX {h['BITPIX']} has no matching array type here")
            self.scale, self.zero = h.get("BSCALE", 1), h.get("BZERO", 0)
            self.blank = h.get("BLANK") if h["BITPIX"] > 0 else None
        except BaseException:
            self.file.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.file.close()

    def row(self, y, x0, x1, step=1):
        """Pixels x0, x0 + step, ... (before x1) of row y, 0-based and inside the image; NaN where blank."""
        count = x1 - x0
        self.file.seek(self.start + (y * self.width + x0) * self.size)
        data = self.file.read(count * self.size)
        if len(data) != count * self.size:
            raise ValueError(f"{self.path.name}: the image is cut short")
        values = array.array(self.code, data)
        if sys.byteorder == "little":
            values.byteswap()
        if step > 1:
            values = values[::step]
        if self.blank is not None or (self.scale, self.zero) != (1, 0):
            blank, scale, zero = self.blank, self.scale, self.zero
            return [math.nan if v == blank else v * scale + zero for v in values]
        return values


def shown(size):
    """The width of the view made for a size: whole b x b blocks, at most MAX_OUTPUT of them across."""
    b = -(-size // MAX_OUTPUT)
    return -(-size // b) * b


def blocks(image, x0, n, b):
    """(output column, first, end) of each b-pixel block of the view's columns that has pixels in the image."""
    out = [(i, max(0, x0 + i * b), min(image.width, x0 + (i + 1) * b)) for i in range(n)]
    return [blk for blk in out if blk[1] < blk[2]]


def means(image, x0, y0, n, b):
    """The view as n rows (bottom up) of n means of b x b pixel blocks; None off the image."""
    cols = blocks(image, x0, n, b)
    rows = []
    for j in range(n):
        ys = range(max(0, y0 + j * b), min(image.height, y0 + (j + 1) * b))
        out = [None] * n
        if cols and ys:
            first, xa, xb = cols[0][0], cols[0][1], cols[-1][2]
            if b == 1:
                out[first:first + xb - xa] = image.row(ys[0], xa, xb)
            else:
                sums = [0.0] * len(cols)
                for y in ys:
                    r = image.row(y, xa, xb)
                    for k, (_, lo, hi) in enumerate(cols):
                        sums[k] += sum(r[lo - xa:hi - xa])
                for k, (i, lo, hi) in enumerate(cols):
                    out[i] = sums[k] / (len(ys) * (hi - lo))
        rows.append(out)
    return rows


def samples(image, x0, y0, n, b, fill):
    """The view as n rows (bottom up) of the n pixels at the centres of its blocks; fill off the image."""
    off = b // 2
    cols = [i for i in range(n) if 0 <= x0 + i * b + off < image.width]
    rows = []
    for j in range(n):
        y = y0 + j * b + off
        out = [fill] * n
        if cols and 0 <= y < image.height:
            xa = x0 + cols[0] * b + off
            out[cols[0]:cols[-1] + 1] = image.row(y, xa, x0 + cols[-1] * b + off + 1, b)
        rows.append(out)
    return rows


def pixel(image, x, y):
    """One pixel (0-based), None off the image or blank."""
    if not (0 <= x < image.width and 0 <= y < image.height):
        return None
    v = image.row(y, x, x + 1)[0]
    return v if math.isfinite(v) else None


def owner_of(label, x, y, groups):
    """The source a pixel (0-based x, y) with this segmentation label belongs to; 0 for the sky."""
    sources = groups.get(label)
    if not sources:
        return 0
    if len(sources) == 1:
        return sources[0]["source_id"]
    inside = [s for s in sources if s["pixel_boundaries_min_x"] is not None
              and s["pixel_boundaries_min_x"] <= x <= s["pixel_boundaries_max_x"]
              and s["pixel_boundaries_min_y"] <= y <= s["pixel_boundaries_max_y"]] or sources
    best, closest = inside[0]["source_id"], math.inf
    for s in inside:
        dx, dy = x + 1 - s["pixel_centroid_x"], y + 1 - s["pixel_centroid_y"]
        cxx, cyy, cxy = s["ellipse_cxx"], s["ellipse_cyy"], s["ellipse_cxy"]
        q = (cxx * dx * dx + cyy * dy * dy + cxy * dx * dy if None not in (cxx, cyy, cxy)
             else dx * dx + dy * dy)
        if q < closest:
            best, closest = s["source_id"], q
    return best


def outlines(owners, n, me):
    """SVG paths (output pixels, y down) of the edges around source me, and of those between other sources."""
    mine, others = [], []

    def edge(one, two):  # the owners on its two sides -> the path it goes in, if any
        if one == two:
            return None
        if one == me or two == me:
            return mine  # also where its footprint meets the image's or the view's edge: it stays closed
        return others if (one > 0 or two > 0) and OUTSIDE not in (one, two) else None

    for j in range(n + 1):  # the edge below row j (rows go bottom up; it is at y = n - j)
        below = owners[j - 1] if j else None
        above = owners[j] if j < n else None
        run, start = None, 0
        for i in range(n + 1):
            kind = edge(below[i] if below else OUTSIDE, above[i] if above else OUTSIDE) if i < n else None
            if kind is not run:
                if run is not None:
                    run.append(f"M{start} {n - j}H{i}")
                run, start = kind, i
    for i in range(n + 1):  # the edge left of column i
        run, start = None, 0
        for j in range(n + 1):
            kind = edge(owners[j][i - 1] if i else OUTSIDE, owners[j][i] if i < n else OUTSIDE) if j < n else None
            if kind is not run:
                if run is not None:
                    run.append(f"M{i} {n - start}V{n - j}")
                run, start = kind, j
    return "".join(mine), "".join(others)


def orientation(h):
    """North and East as unit vectors in pixels (x right, y up) and the pixel scale in arcsec, from the linear
    part of the WCS; None without a celestial one."""
    try:
        if not (str(h.get("CTYPE1", "")).startswith("RA") and str(h.get("CTYPE2", "")).startswith("DEC")):
            return None
        if "CD1_1" in h:
            m = [[float(h.get("CD1_1", 0)), float(h.get("CD1_2", 0))], [float(h.get("CD2_1", 0)), float(h.get("CD2_2", 0))]]
        else:
            d1 = float(h["CDELT1"])
            d2 = float(h.get("CDELT2", d1))
            m = [[d1 * float(h.get("PC1_1", 1)), d1 * float(h.get("PC1_2", 0))],
                 [d2 * float(h.get("PC2_1", 0)), d2 * float(h.get("PC2_2", 1))]]
    except (KeyError, TypeError, ValueError):
        return None
    det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    if not det or not math.isfinite(det):
        return None
    # pixel steps -> sky: m; sky directions -> pixels: m inverse. East is +RA (x), North +Dec (y).
    east, north = (m[1][1] / det, -m[1][0] / det), (-m[0][1] / det, m[0][0] / det)
    unit = lambda v: [round(c / math.hypot(*v), 4) for c in v]
    return {"north": unit(north), "east": unit(east), "scale": round(math.sqrt(abs(det)) * 3600, 5)}


def brightness(stretch, peak):
    """t (pixel minus background, in noise sigmas) -> 0..1."""
    if stretch == "asinh":  # the faint wings and the core at once
        lo, soft = -1.5, 3.0
        norm = math.asinh((max(peak, 10.0) - lo) / soft)
        return lambda t: math.asinh((t - lo) / soft) / norm if t > lo else 0.0
    lo, hi = (-1.0, max(peak, 5.0)) if stretch == "linear" else (-2.0, 8.0)  # faint: the noise and the edges
    return lambda t: (t - lo) / (hi - lo)


def png(rows, width):
    """A grey + alpha PNG of rows (bytes of 2 * width, top down)."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = b"".join(b"\0" + r for r in rows)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, len(rows), 8, 4, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def mad_sigma(values):
    values = sorted(values)
    if len(values) < 5:
        return None, None
    median = values[len(values) // 2]
    spread = sorted(abs(v - median) for v in values)[len(values) // 2] * 1.4826
    return median, spread or None


class Cutouts:
    def __init__(self, status):
        self.status, self.pipeline = status, status.pipeline
        self.gate = threading.BoundedSemaphore(RENDERS)
        self.lock = threading.Lock()
        self.catalogs = OrderedDict()  # catalog signature -> (sources by id, sources by detection_id)

    def render(self, query):
        """GET /api/sources/cutout?image=&source=&size=&stretch=: the PNG (base64) and what the page draws on it."""
        one = {k: v[0] for k, v in query.items()}
        name = one.get("image") or ""
        try:
            source_id = int(one.get("source") or "")
            size = int(one["size"]) if one.get("size") else None
        except ValueError:
            raise BadRequest("source and size: whole numbers") from None
        stretch = one.get("stretch") or STRETCHES[0]
        if stretch not in STRETCHES:
            raise BadRequest(f"stretch: {', '.join(STRETCHES)}")
        candidates = self.items(name)
        with self.gate:
            start = time.time()
            for item in candidates:  # it may move on (work/ -> processed/) between the snapshot and now
                try:
                    out = self.make(item, name, source_id, size, stretch)
                    break
                except FileNotFoundError:
                    continue
            else:
                raise NotFound(f"{name}: its catalog and image are not there (any more)")
        out["seconds"] = round(time.time() - start, 3)
        return out

    def items(self, name):
        """The item folders that may hold the image's files: where the status page last saw it, then the other
        folders of that step."""
        rec = next((r for r in self.status.snapshot().records
                    if r["kind"] == "image" and r["latest"] and r["name"] == name), None)
        if rec is None:
            raise NotFound(f"no image {name} in the pipeline")
        if STEPS.index(rec["step"]) - (rec["folder"] != "processed") < STEPS.index("02_detect"):
            raise NotFound(f"{name} hasn't been through 02 Detect yet: no sources")
        return [self.pipeline.dir(rec["step"], folder) / name
                for folder in (rec["folder"], *(k for k in KINDS if k != rec["folder"]))]

    def catalog(self, path):
        key = signature(path)
        if key is None:
            raise FileNotFoundError(path)
        with self.lock:
            if key in self.catalogs:
                self.catalogs.move_to_end(key)
                return self.catalogs[key]
        by_id, groups = {}, {}
        for row in read_table(path, COLUMNS):
            s = dict(zip(COLUMNS, row))
            if None in (s["source_id"], s["pixel_centroid_x"], s["pixel_centroid_y"]):
                continue
            by_id[s["source_id"]] = s
            groups.setdefault(s["detection_id"], []).append(s)
        with self.lock:
            self.catalogs[key] = (by_id, groups)
            while len(self.catalogs) > CATALOGS:
                self.catalogs.popitem(last=False)
        return by_id, groups

    @staticmethod
    def default_size(s, cx, cy, image):
        """The view that holds the whole footprint (its bounding box), with a margin, centred on pixel cx, cy; no
        wider than the image (a saturated star's bleed trail can run through all of it)."""
        box = [s[f"pixel_boundaries_{k}"] for k in ("min_x", "max_x", "min_y", "max_y")]
        if None in box:  # an older catalog: three times the shape ellipse
            half = 3 * (s["ellipse_a"] or 2) + 0.5
        else:
            half = max(cx - box[0], box[1] - cx, cy - box[2], box[3] - cy) + 0.5
        return max(MIN_DEFAULT, min(2 * math.ceil(half * MARGIN) + 1, max(image.width, image.height) | 1))


    def make(self, item, name, source_id, size, stretch):
        try:
            by_id, groups = self.catalog(item / f"{name}_cat.fits")
        except (KeyError, struct.error) as error:
            raise ValueError(f"{name}_cat.fits: can't read it ({type(error).__name__}: {error})") from None
        s = by_id.get(source_id)
        if s is None:
            raise NotFound(f"{name} has no source {source_id}")
        maps = {}
        try:
            with Image(item / "image" / f"{name}.fits") as image:
                for key in ("seg", "bkg", "var"):  # each optional: without it, less is drawn
                    try:
                        m = Image(item / f"{name}_{key}.fits")
                    except (OSError, ValueError, KeyError):
                        continue
                    if (m.width, m.height) == (image.width, image.height):
                        maps[key] = m
                    else:
                        m.file.close()
                out = self.draw(image, maps, s, groups, size, stretch)
        except KeyError as error:  # a header without a keyword it needs
            raise ValueError(f"{name}: can't read its image ({error} missing)") from None
        finally:
            for m in maps.values():
                m.file.close()
        out.update(image=name, folder=item.parent.relative_to(self.pipeline.root).as_posix())
        return out

    @staticmethod
    def owners(seg, groups, x0, y0, n, b):
        """Who each output pixel belongs to: a source id, 0 (sky) or NO_DATA (off the image); n rows bottom up."""
        off, rows = b // 2, []
        for j, labels in enumerate(samples(seg, x0, y0, n, b, None)):
            y, out = y0 + j * b + off, []
            for i, label in enumerate(labels):
                group = groups.get(label) if label else None
                out.append(NO_DATA if label is None else 0 if not group else group[0]["source_id"]
                           if len(group) == 1 else owner_of(label, x0 + i * b + off, y, groups))
            rows.append(out)
        return rows

    @staticmethod
    def noise(maps, values, owners, cx, cy, b):
        """(sky level, noise of one pixel, noise of one output pixel): SE++'s background and variance at the
        source; the median and spread of the view's sky pixels where a map is missing."""
        sky = pixel(maps["bkg"], cx, cy) if "bkg" in maps else None
        variance = pixel(maps["var"], cx, cy) if "var" in maps else None
        sigma = math.sqrt(variance) if variance and variance > 0 else None
        if sky is None or sigma is None:
            finite = [(v, o) for row, own in zip(values, owners) for v, o in zip(row, own)
                      if v is not None and math.isfinite(v)]
            sky_values = [v for v, o in finite if o == 0]
            median, spread = mad_sigma(sky_values if len(sky_values) >= 25 else [v for v, _ in finite])
            sky = sky if sky is not None else median or 0.0
            sigma = sigma or (spread * b if spread else 1.0)  # the spread of b x b means is b times less
        return sky, sigma, sigma / b

    def draw(self, image, maps, s, groups, size, stretch):
        me = s["source_id"]
        cx, cy = math.floor(s["pixel_centroid_x"] - 0.5), math.floor(s["pixel_centroid_y"] - 0.5)  # 0-based
        default = shown(self.default_size(s, cx, cy, image))
        largest = shown(2 * max(image.width, image.height) + 1)  # the whole image, wherever the source is
        span = default if size is None else shown(min(max(size, MIN_SIZE), largest))
        b = -(-span // MAX_OUTPUT)  # binning
        n = span // b  # output pixels per side
        x0, y0 = cx - span // 2, cy - span // 2  # the view's first pixel, 0-based (may be off the image)

        values = means(image, x0, y0, n, b)
        owners = (self.owners(maps["seg"], groups, x0, y0, n, b) if "seg" in maps
                  else [[0 if v is not None else NO_DATA for v in row] for row in values])
        sky, sigma, step = self.noise(maps, values, owners, cx, cy, b)
        background = samples(maps["bkg"], x0, y0, n, b, None) if "bkg" in maps else [[None] * n] * n
        sigmas = []  # pixel minus background, in noise sigmas; None where there is no data
        for row, bg in zip(values, background):
            sigmas.append([None if v is None or not math.isfinite(v) else
                           (v - (g if g is not None and math.isfinite(g) else sky)) / step for v, g in zip(row, bg)])
        own = [t for trow, orow in zip(sigmas, owners) for t, o in zip(trow, orow) if o == me and t is not None]
        if not own:  # its footprint isn't in view (or there is no map): the middle of the view
            mid = slice(max(0, n // 2 - 1), n // 2 + 2)
            own = [t for trow in sigmas[mid] for t in trow[mid] if t is not None]
        peak = max(own, default=10.0)
        scale = brightness(stretch, peak)
        lines = []
        for trow in reversed(sigmas):  # PNG rows go top down
            line = bytearray(2 * n)
            for i, t in enumerate(trow):
                if t is not None:
                    line[2 * i] = min(255, max(0, int(scale(t) * 255 + 0.5)))
                    line[2 * i + 1] = 255
            lines.append(bytes(line))
        mine, others = outlines(owners, n, me) if "seg" in maps else ("", "")

        box = [s[f"pixel_boundaries_{k}"] for k in ("min_x", "max_x", "min_y", "max_y")]
        whole = None not in box and x0 <= box[0] and box[1] < x0 + span and y0 <= box[2] and box[3] < y0 + span
        return {
            "source_id": me, "x": s["pixel_centroid_x"], "y": s["pixel_centroid_y"], "a": s["ellipse_a"],
            "b": s["ellipse_b"], "theta": s["ellipse_theta"], "bbox": None if None in box else box,
            "n_detected_pixels": s["n_detected_pixels"],
            # its pixels as drawn (only at full resolution, all in view): for a deblended source, the estimate
            "footprint_pixels": sum(o == me for row in owners for o in row) if b == 1 and whole and "seg" in maps
            else None,
            "siblings": len(groups.get(s["detection_id"], ())) - 1 if s["detection_id"] is not None else 0,
            "x0": x0, "y0": y0, "size": span, "bin": b, "n": n, "default_size": default, "min_size": MIN_SIZE,
            "max_size": largest, "image_size": [image.width, image.height],
            "off_image": x0 < 0 or y0 < 0 or x0 + span > image.width or y0 + span > image.height,
            "stretch": stretch, "sky": round(sky, 3), "sigma": round(sigma, 4),
            "peak": round(peak * step, 2),  # counts above the background, of its brightest output pixel
            "maps": sorted(maps), "outline": mine, "others": others, **(orientation(image.header) or {}),
            "png": base64.b64encode(png(lines, n)).decode("ascii"),
        }
