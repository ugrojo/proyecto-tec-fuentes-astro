"""Star/galaxy classifier combining SPREAD_MODEL, CLASS_STAR and MU_MAX with gradient-boosted trees.

  python combined.py train     fits the two models on the injected sources (cnn_dataset.py injected) of
                               the CCDs other than TEST_IMAGES plus the unsaturated Gaia-confirmed stars
                               of those CCDs (cnn_dataset.py real): output/cnn/combined.pkl
  python combined.py predict   calls for every injected and real source, for cnn.py compare:
                               output/cnn/combined_calls.npz. Real sources are scored leave-one-CCD-out,
                               by models that never saw that CCD's Gaia stars or injected sources
  python combined.py apply     adds combined_class / combined_fast_class (0 point, 1 extended,
                               -1 undefined) and combined_p_star / combined_fast_p_star to every
                               output/<name>_stargal.fits
  python combined.py cascade   production path, per image with an SE++ catalog and a PSF model: CLASS_STAR
                               and MU_MAX for every source, SPREAD_MODEL only where the fast model is
                               unsure, cascade_class / cascade_p_star / cascade_measured and the per-step
                               timing (header keywords T_*): output/<name>_cascade.fits. Also adds
                               object_type (point_source / spread_source / undefined) to the SE++
                               catalog output/<name>_cat.fits

Models: "full" sees spread_model, spread_model / spreaderr_model, class_star, the MU_MAX - MAG_AUTO offset
from the stellar locus and auto_mag; "fast" drops SPREAD_MODEL, which is ~97% of the measuring time.
Each Gaia star weighs GAIA_WEIGHT injected sources (scores are flat between 1 and 100). Saturated
sources take the MU_MAX class: none are injected, and SPREAD_MODEL fails on them. The cascade measures
SPREAD_MODEL for unsaturated sources with fast p(star) within CASCADE_MARGIN of 0.5 (on the Subaru frame
~30% of the sources and ~25% of the SPREAD_MODEL time, for 97.8% accuracy on held-out injections against
96.2% fast and 98.2% full); tune it on the data it will run on.
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
from astropy.table import Table
from sklearn.ensemble import HistGradientBoostingClassifier

from class_star import NeuralNetwork
from images import find_images
from spread_model import DETECT_THRESH, PSFExModel, calls, measure

TEST_IMAGES = ("SUPA0155974p_ccd8", "SUPA0155974p_ccd9")  # must match cnn.TEST_IMAGES
GAIA_WEIGHT = 30.0
CASCADE_MARGIN = 0.4
OBJECT_TYPES = {0: "point_source", 1: "spread_source", -1: "undefined"}
MODELS = ("full", "fast")
KEYS = ("auto_mag", "saturated", "class_star", "spread_model", "spreaderr_model", "mu_class", "mu_locus_offset",
        "label", "image")


def features(d, fast):
    """(n, 3) fast or (n, 5) full features; undefined measurements get out-of-range values."""
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = np.where(d["mu_class"] >= 0, d["mu_locus_offset"], 5.0)
        cols = [np.nan_to_num(d["class_star"], nan=0.5), np.nan_to_num(mu, nan=5.0).clip(-5, 5),
                np.nan_to_num(d["auto_mag"], nan=30.0).clip(10, 30)]
        if not fast:
            snr = d["spread_model"] / d["spreaderr_model"]
            cols += [np.nan_to_num(d["spread_model"], nan=1.0),
                     np.nan_to_num(snr, nan=50.0, posinf=50.0, neginf=-50.0).clip(-50, 50)]
    return np.column_stack(cols)


def load(output: Path):
    parts = [np.load(p) for p in sorted((output / "cnn").glob("injected_r*.npz"))]
    inj = {k: np.concatenate([p[k] for p in parts]) for k in KEYS}
    with np.load(output / "cnn" / "real.npz") as r:
        real = {k: r[k] for k in KEYS + ("gaia", "source_id")}
    return inj, real


def gaia_stars(real):
    return real["gaia"] & ~real["saturated"]


def fit(inj, real, inj_sel, gaia_sel, fast):
    x = np.vstack([features(inj, fast)[inj_sel], features(real, fast)[gaia_sel]])
    y = np.concatenate([inj["label"][inj_sel], np.ones(gaia_sel.sum(), np.int8)])
    w = np.concatenate([np.ones(inj_sel.sum()), np.full(gaia_sel.sum(), GAIA_WEIGHT)])
    return HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(x, y, sample_weight=w)


def classify(model, d, fast):
    """(class: 0 point, 1 extended, -1 undefined; tree p(star)). Saturated sources keep mu_class."""
    p = model.predict_proba(features(d, fast))[:, 1]
    return np.where(d["saturated"], d["mu_class"], np.where(p >= 0.5, 0, 1)), p


def unsure(fast_p_star, saturated):
    """Sources the cascade measures SPREAD_MODEL for: unsaturated, fast p(star) within CASCADE_MARGIN of 0.5."""
    return (np.abs(fast_p_star - 0.5) < CASCADE_MARGIN) & ~saturated


def cascade_calls(fast, full, measured):
    """Cascade (class, p_star) from the fast and full (class, p_star): the full model where measured."""
    return np.where(measured, full[0], fast[0]), np.where(measured, full[1], fast[1])


def train(output: Path):
    inj, real = load(output)
    inj_sel = ~np.isin(inj["image"], TEST_IMAGES)
    gaia_sel = gaia_stars(real) & ~np.isin(real["image"], TEST_IMAGES)
    start = time.perf_counter()
    models = {kind: fit(inj, real, inj_sel, gaia_sel, kind == "fast") for kind in MODELS}
    path = output / "cnn" / "combined.pkl"
    path.write_bytes(pickle.dumps(models))
    print(f"trained on {inj_sel.sum()} injected sources + {gaia_sel.sum()} Gaia stars (weight {GAIA_WEIGHT:g}) "
          f"in {time.perf_counter() - start:.1f} s; wrote {path}")


def predict(output: Path):
    inj, real = load(output)
    models = pickle.loads((output / "cnn" / "combined.pkl").read_bytes())
    out = {"real_image": real["image"], "real_source_id": real["source_id"]}
    for kind, model in models.items():
        fast = kind == "fast"
        out[f"injected_{kind}_class"], out[f"injected_{kind}_p_star"] = classify(model, inj, fast)

        start = time.perf_counter()
        classify(model, real, fast)
        out[f"{kind}_ms_per_source"] = 1e3 * (time.perf_counter() - start) / len(real["label"])

        cls, p = np.empty(len(real["label"]), int), np.empty(len(real["label"]))
        for ccd in np.unique(real["image"]):
            s = real["image"] == ccd
            m = fit(inj, real, ~np.isin(inj["image"], TEST_IMAGES + (ccd,)), gaia_stars(real) & ~s, fast)
            cls[s], p[s] = classify(m, {k: v[s] for k, v in real.items()}, fast)
        out[f"real_{kind}_class"], out[f"real_{kind}_p_star"] = cls, p
        print(f"{kind}: {out[f'{kind}_ms_per_source']:.4f} ms per source; real sources scored leave-one-CCD-out")
    for sample, d in (("injected", inj), ("real", real)):
        measured = unsure(out[f"{sample}_fast_p_star"], d["saturated"])
        out[f"{sample}_cascade_class"], out[f"{sample}_cascade_p_star"] = cascade_calls(
            (out[f"{sample}_fast_class"], out[f"{sample}_fast_p_star"]),
            (out[f"{sample}_full_class"], out[f"{sample}_full_p_star"]), measured)
        out[f"{sample}_cascade_measured"] = measured
    out["cascade_ms_per_source"] = out["fast_ms_per_source"] + out["full_ms_per_source"]
    print(f"cascade: SPREAD_MODEL for {out['real_cascade_measured'].mean():.1%} of the real sources")
    path = output / "cnn" / "combined_calls.npz"
    np.savez(path, **out)
    print(f"wrote {path}")


def apply(output: Path, only):
    models = pickle.loads((output / "cnn" / "combined.pkl").read_bytes())
    for path in sorted(output.glob(f"{only}*_stargal.fits")):
        t = Table.read(path)
        d = calls(t)
        for kind, model in models.items():
            prefix = "combined" if kind == "full" else "combined_fast"
            t[f"{prefix}_class"], t[f"{prefix}_p_star"] = classify(model, d, kind == "fast")
        t.write(path, overwrite=True)
        c, f = np.asarray(t["combined_class"]), np.asarray(t["combined_fast_class"])
        print(f"{path.name}: combined {np.sum(c == 0)} point / {np.sum(c == 1)} extended / {np.sum(c == -1)} "
              f"undefined; fast {np.sum(f == 0)} / {np.sum(f == 1)} / {np.sum(f == -1)}")


def object_types(cls):
    """OBJECT_TYPES names for classes 0 point, 1 extended, -1 undefined."""
    return np.array([OBJECT_TYPES.get(int(c), "undefined") for c in np.asarray(cls)], dtype="U13")


def write_summary(path: Path, cls, measured):
    """Counts of the cascade's calls, for pipeline.py's status page."""
    cls = np.asarray(cls)
    path.write_text(json.dumps({"sources": int(len(cls)), "point_source": int(np.sum(cls == 0)),
                                "spread_source": int(np.sum(cls == 1)), "undefined": int(np.sum(cls == -1)),
                                "spread_model_measured": int(np.sum(measured))}) + "\n")


def cascade(samples: Path, output: Path, only, nnw: NeuralNetwork, jobs, model_path: Path | None = None,
            catalog_suffix: str | None = None, summary=False):
    """catalog_suffix: write the SE++ catalog with object_type to <name><suffix>.fits instead of updating
    <name>_cat.fits in place (pipeline.py never modifies a file it received). summary: also write the counts
    of the calls to <name>_summary.json."""
    model_path = model_path or output / "cnn" / "combined.pkl"
    if not model_path.exists():
        raise SystemExit(f"no {model_path}: run ./run_cnn_comparison.sh (or combined.py train) first")
    models = pickle.loads(model_path.read_bytes())
    for im in find_images(samples):
        name = im.name
        cat_path, psf_path = output / f"{name}_cat.fits", output / "psf" / f"{name}_prepsfex.psf"
        if not name.startswith(only) or not cat_path.exists() or not psf_path.exists():
            continue
        start = time.perf_counter()
        cat = Table.read(cat_path)
        out_path = cat_path if catalog_suffix is None else output / f"{name}{catalog_suffix}.fits"
        if len(cat) == 0:  # nothing detected (e.g. a dead or fully masked CCD); the trees can't take 0 rows
            cat["object_type"] = object_types([])
            t = cat.copy()
            t["cascade_class"], t["cascade_p_star"], t["cascade_measured"] = (np.zeros(0, int), np.zeros(0),
                                                                              np.zeros(0, bool))
            t.write(output / f"{name}_cascade.fits", overwrite=True)
            cat.write(out_path, overwrite=True)
            if summary:
                write_summary(output / f"{name}_summary.json", [], [])
            print(f"{name}: no sources; wrote an empty {out_path.name}")
            continue
        t = cat.copy()
        psf = PSFExModel(psf_path)
        read = time.perf_counter() - start
        selected = {}

        def spread_for(t):
            d = calls(t)
            selected["mask"] = unsure(classify(models["fast"], d, True)[1], d["saturated"])
            return selected["mask"]

        _, seconds = measure(t, im, output, psf, nnw, DETECT_THRESH, jobs, spread_for)
        start = time.perf_counter()
        d = calls(t)
        measured = selected["mask"]
        t["cascade_class"], t["cascade_p_star"] = cascade_calls(classify(models["fast"], d, True),
                                                                classify(models["full"], d, False), measured)
        t["cascade_measured"] = measured
        t["object_type"] = cat["object_type"] = object_types(t["cascade_class"])
        seconds["trees"] = time.perf_counter() - start
        seconds["read"] += read
        start = time.perf_counter()
        t.meta.update({f"T_{k.upper()[:6]}": round(v, 4) for k, v in seconds.items()})
        t.write(output / f"{name}_cascade.fits", overwrite=True)
        cat.write(out_path, overwrite=True)
        seconds["write"] = time.perf_counter() - start
        if summary:
            write_summary(output / f"{name}_summary.json", t["cascade_class"], measured)
        c = np.asarray(t["cascade_class"])
        print(f"{name}: {len(t)} sources, SPREAD_MODEL for {measured.sum()} ({measured.mean():.0%}); "
              f"{np.sum(c == 0)} point_source / {np.sum(c == 1)} spread_source / {np.sum(c == -1)} undefined "
              f"(wrote object_type into {out_path.name}); "
              + ", ".join(f"{k} {v:.2f} s" for k, v in seconds.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["train", "predict", "apply", "cascade"])
    parser.add_argument("--samples", type=Path, default=Path("samples"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--only", default="SUPA", help="apply / cascade: images whose name starts with this")
    parser.add_argument("--jobs", type=int, default=None, help="cascade: SPREAD_MODEL threads (default: physical cores)")
    parser.add_argument("--nnw", type=Path, default=Path("config/default.nnw"), help="CLASS_STAR network weights")
    parser.add_argument("--model", type=Path, default=None,
                        help="cascade: trained models (default: <output>/cnn/combined.pkl)")
    parser.add_argument("--catalog-suffix", default=None,
                        help="cascade: write the catalog with object_type to <name><suffix>.fits instead of "
                             "updating <name>_cat.fits")
    parser.add_argument("--summary", action="store_true",
                        help="cascade: also write the counts of the calls to <output>/<name>_summary.json")
    args = parser.parse_args()
    if args.step == "train":
        train(args.output)
    elif args.step == "predict":
        predict(args.output)
    elif args.step == "apply":
        apply(args.output, args.only)
    else:
        cascade(args.samples, args.output, args.only, NeuralNetwork(args.nnw), args.jobs, args.model,
                args.catalog_suffix, args.summary)


if __name__ == "__main__":
    main()
