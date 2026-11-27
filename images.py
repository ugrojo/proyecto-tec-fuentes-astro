"""The images in samples/ that the pipeline processes, with their per-image calibration.

Two kinds of inputs:
  - <name>.fits: one image in HDU 1 (Rubin coadd cutouts: nJy pixels, so the AB zero point is 31.4),
    with an optional <name>.weight.fits weight map in HDU 1 (e.g. the injected CCDs of inject.py).
  - <base>.fits.fz: multi-extension mosaic exposure (Subaru Suprime-Cam), one image per CCD in HDUs
    1..N, with an optional <base>.weight.fits.fz holding the matching weight maps. Each CCD is
    processed as its own image named <base>_ccd<DET-ID>, extracted to output/inputs/<name>.fits
    (+ <name>.weight.fits) with a header wcslib accepts: the astrometry is a TPV polynomial written
    as RA---TAN + PV terms, and CUNIT 'degree' is not a valid unit.

Zero point, gain and saturation come from the headers. `python images.py` prints one line per image
for the shell scripts: name, path, hdu, weight path ("-" if none), weight hdu, zero point, gain,
saturation level (0 = none) and pixel scale (arcsec).

`python images.py split <upload> <into>` turns one upload into pipeline.py items (see split()).
"""
import json
import os
import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astropy.wcs.utils import proj_plane_pixel_scales

NJY_ZERO_POINT = 31.4
# Suprime-Cam frames are flat-fielded, so the saturation plateau moves with CCD and amplifier
# (~48-66 kADU on SUPA0155974p); flag everything above the lowest plateau.
ADU_SATURATION = {"SuprimeCam": 45000.0}


@dataclass
class Image:
    name: str
    path: Path
    hdu: int
    weight_path: Path | None
    weight_hdu: int
    zero_point: float
    gain: float
    saturation: float
    pixel_scale: float

    def data(self):
        return fits.getdata(self.path, self.hdu).astype(np.float64)

    def header(self):
        return fits.getheader(self.path, self.hdu)

    def weight(self):
        return None if self.weight_path is None else fits.getdata(self.weight_path, self.weight_hdu)


def _calibration(header):
    if header.get("BUNIT", "").strip() == "nJy":
        return NJY_ZERO_POINT, 0.0, 0.0
    zero_point = float(header["PHOTZP"])
    gain = float(header.get("GAIN", 0.0))
    saturation = float(header.get("SATURATE", ADU_SATURATION.get(header.get("INSTRUME", "").strip(), 0.0)))
    return zero_point, gain, saturation


def _pixel_scale(header):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        return float(np.mean(proj_plane_pixel_scales(WCS(header).celestial)) * 3600)


def _standard_header(header):
    header = header.copy()
    if any(k.startswith("PV1_") for k in header) and header.get("CTYPE1", "").endswith("-TAN"):
        header["CTYPE1"], header["CTYPE2"] = "RA---TPV", "DEC--TPV"
    for k in ("CUNIT1", "CUNIT2"):
        if header.get(k, "").strip() == "degree":
            header[k] = "deg"
    if "RADECSYS" in header:
        header["RADESYS"] = header.pop("RADECSYS")
    return header


def _extract(hdul, hdu, weight_hdul, path, weight_path):
    """Write one CCD (and its weight map) as a plain image in HDU 1, like the Rubin cutouts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = _standard_header(hdul[hdu].header)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(hdul[hdu].data, header)]).writeto(path, overwrite=True)
    if weight_hdul is not None:
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(weight_hdul[hdu].data.astype(np.float32), header)]
                     ).writeto(weight_path, overwrite=True)


def find_images(samples: Path = Path("samples"), inputs: Path = Path("output/inputs")):
    images = []
    for path in sorted(samples.glob("*.fits")):
        if path.name.startswith("testResults_") or path.name.endswith(".weight.fits"):
            continue
        header = fits.getheader(path, 1)
        weight = path.with_name(f"{path.stem}.weight.fits")
        images.append(Image(path.stem, path, 1, weight if weight.exists() else None, 1,
                            *_calibration(header), _pixel_scale(header)))
    for path in sorted(samples.glob("*.fits.fz")):
        if path.name.endswith(".weight.fits.fz"):
            continue
        base = path.name.removesuffix(".fits.fz")
        weight = path.with_name(f"{base}.weight.fits.fz")
        with fits.open(path) as hdul, (fits.open(weight) if weight.exists() else _nothing()) as whdul:
            for hdu in range(1, len(hdul)):
                header = _standard_header(hdul[hdu].header)
                name = f"{base}_ccd{header.get('DET-ID', hdu - 1)}"
                image_path, weight_path = inputs / f"{name}.fits", inputs / f"{name}.weight.fits"
                if not image_path.exists() or image_path.stat().st_mtime < path.stat().st_mtime:
                    _extract(hdul, hdu, whdul, image_path, weight_path)
                images.append(Image(name, image_path, 1, weight_path if whdul is not None else None, 1,
                                    *_calibration(header), _pixel_scale(header)))
    return images


class _nothing:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def instrument(header):
    """Name that pipeline.py picks the classification model by: INSTRUME, or Rubin for nJy coadds."""
    name = str(header.get("INSTRUME", "")).strip()
    if name:
        return name
    return "Rubin" if header.get("BUNIT", "").strip() == "nJy" else "unknown"


def _first(header, *keys):
    for key in keys:
        value = header.get(key)
        if value is not None and str(value).strip() != "":
            return value.strip() if isinstance(value, str) else value
    return None


def _number(header, *keys):
    value = _first(header, *keys)
    try:
        return None if value is None else float(value)
    except ValueError:
        return None


def metadata(header):
    """Header facts pipeline.py's status page filters on (None where the header doesn't say): target, band,
    observation start (UTC), exposure time, airmass, the image centre in degrees and the image size."""
    date_obs = _first(header, "DATE-OBS", "DATE_OBS")
    time_obs = _first(header, "UT-STR", "TIME-OBS", "UT")
    if date_obs and "T" not in str(date_obs) and time_obs:
        date_obs = f"{date_obs}T{time_obs}"
    ra = dec = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            wcs = WCS(header).celestial
            if wcs.has_celestial:
                ra, dec = (round(float(v), 6) for v in wcs.wcs_pix2world(
                    [[(header["NAXIS1"] + 1) / 2, (header["NAXIS2"] + 1) / 2]], 1)[0])
    except Exception:  # no or unreadable WCS: no position
        pass
    return {"object": _first(header, "OBJECT"), "telescope": _first(header, "TELESCOP"),
            "band": _first(header, "FILTER01", "FILTER", "BAND", "FILTNAM"), "date_obs": date_obs,
            "mjd": _number(header, "MJD-STR", "MJD-OBS", "MJD"), "exptime": _number(header, "EXPTIME", "EXPOSURE"),
            "airmass": _number(header, "AIRMASS"), "ra": ra, "dec": dec,
            "naxis1": header.get("NAXIS1"), "naxis2": header.get("NAXIS2")}


def _link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def split(upload: Path, into: Path):
    """Write the images of one upload as pipeline items: into/<name>/image/<name>.fits (+ .weight.fits) and
    into/<name>/item.json (with the header facts of metadata() under "fits"). Same naming and calibration as find_images(): a <base>.fits.fz mosaic gives one
    item per CCD (<base>_ccd<DET-ID>), a <name>.fits gives one item. The weight map, if any, is the
    matching .weight.fits(.fz) next to the upload. Returns the item names."""
    if upload.name.endswith(".fits.fz"):
        base = upload.name.removesuffix(".fits.fz")
        weight = upload.with_name(f"{base}.weight.fits.fz")
    elif upload.name.endswith(".fits"):
        base = upload.name.removesuffix(".fits")
        weight = upload.with_name(f"{base}.weight.fits")
    else:
        raise ValueError(f"{upload.name}: not a .fits or .fits.fz image")
    weight = weight if weight.exists() else None
    names = []

    def item(name, header, part, parts, write):
        folder = into / name
        (folder / "image").mkdir(parents=True)
        write(folder / "image" / f"{name}.fits", folder / "image" / f"{name}.weight.fits")
        zero_point, gain, saturation = _calibration(header)
        info = {"name": name, "exposure": base, "part": part, "parts": parts, "upload": upload.name,
                "weight": weight is not None, "instrument": instrument(header), "zero_point": zero_point,
                "gain": gain, "saturation": saturation, "pixel_scale": _pixel_scale(header),
                "fits": metadata(header), "history": []}
        (folder / "item.json").write_text(json.dumps(info, indent=2) + "\n")
        names.append(name)

    if upload.name.endswith(".fits.fz"):
        with fits.open(upload) as hdul, (fits.open(weight) if weight else _nothing()) as whdul:
            for hdu in range(1, len(hdul)):
                header = _standard_header(hdul[hdu].header)
                part = int(header.get("DET-ID", hdu - 1))
                item(f"{base}_ccd{part}", header, part, len(hdul) - 1,
                     lambda path, weight_path: _extract(hdul, hdu, whdul, path, weight_path))
    else:
        with fits.open(upload) as hdul:
            if len(hdul) < 2 or not hdul[1].is_image or hdul[1].header.get("NAXIS") != 2:
                raise ValueError(f"{upload.name}: no 2-D image in HDU 1")
            header = hdul[1].header.copy()

        def write(path, weight_path):
            _link_or_copy(upload, path)
            if weight:
                _link_or_copy(weight, weight_path)

        item(base, header, 0, 1, write)
    return names


def find_image(name, samples: Path = Path("samples")):
    for image in find_images(samples):
        if image.name == name:
            return image
    raise KeyError(name)


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["split"]:
        for name in split(Path(sys.argv[2]), Path(sys.argv[3])):
            print(name)
        sys.exit()
    for im in find_images(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("samples")):
        print(im.name, im.path, im.hdu, im.weight_path or "-", im.weight_hdu,
              f"{im.zero_point:.4f}", f"{im.gain:.3f}", f"{im.saturation:g}", f"{im.pixel_scale:.4f}")
