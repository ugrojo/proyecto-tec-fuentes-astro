# Star / galaxy separation on SourceXtractor++ catalogs

Pipeline that detects sources with [SourceXtractor++](https://github.com/astrorama/SourceXtractorPlusPlus), builds a PSFEx PSF, then classifies each detection as a **point source** or **spread source** (galaxy / extended). Classical SExtractor quantities (`SPREAD_MODEL`, `CLASS_STAR`, `MU_MAX`) are re-implemented on the SE++ catalogs and combined with gradient-boosted trees. A cascade measures the expensive `SPREAD_MODEL` only where a fast classifier is unsure.

Sample data: a Subaru Suprime-Cam frame (`SUPA0155974p`, CCDs 0–9) and two Rubin coadd cutouts under `samples/`.

## Requirements

- Docker (all entry scripts build and run containers)
- Optional: a local Python 3.11+ env with `numpy`, `astropy`, `matplotlib`, `scikit-learn` (and `torch` for the CNN) if you prefer not to use Docker for the Python steps

Images:

| Dockerfile | Tag | Contents |
|---|---|---|
| `conda_sourcextractor_1_1_0.Dockerfile` | `sourcextractor:1.1.0-conda` | SourceXtractor++ 1.1.0, SExtractor 2.28, PSFEx 3.24 |
| `python_tools.Dockerfile` | `stargal-python` | numpy, astropy, matplotlib, scikit-learn |
| `cnn_tools.Dockerfile` | `stargal-cnn` | CPU PyTorch for `cnn.py` |

## Quick start

From the repository root:

```bash
# 1. Detect sources (SE++ catalogs + background / variance / segmentation maps)
./run_sourcextractor.sh

# 2. Build the PSF and measure SPREAD_MODEL / CLASS_STAR / MU_MAX
./run_stargal.sh

# 3. (Optional) Match Gaia / SDSS labels and plot them
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/work" -w /work stargal-python \
  python compare_truth.py
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/work" -w /work stargal-python \
  python plot_truth.py

# 4. Train the combined classifier, write object_type into the SE++ catalogs, compare with a CNN
./run_cnn_comparison.sh
```

After step 4 (or after `combined.py cascade` once `output/cnn/combined.pkl` exists), each SE++ catalog has an `object_type` column:

| Value | Meaning |
|---|---|
| `point_source` | star / unresolved |
| `spread_source` | galaxy / extended |
| `undefined` | saturated or not classifiable |

```bash
# Restrict any runner to a name prefix (e.g. one CCD)
./run_sourcextractor.sh SUPA0155974p_ccd0
./run_stargal.sh --only SUPA0155974p_ccd0
```

Environment overrides for the shell scripts: `SAMPLES` (default `samples`), `OUTPUT` (default `output`), `JOBS` (parallel PSF builds in `run_stargal.sh`, default 4), `REALIZATIONS` (injected copies in `run_cnn_comparison.sh`, default 6).

## Pipeline overview

```
samples/  ──►  SourceXtractor++  ──►  output/<name>_cat.fits
                     │                 _bkg / _var / _seg.fits
                     ▼
              PSFEx (via classic SExtractor)
                     │
                     ▼
              SPREAD_MODEL + CLASS_STAR + MU_MAX  ──►  output/<name>_stargal.fits
                     │
                     ▼
              combined cascade (fast trees ± SPREAD_MODEL)
                     │
                     ├──►  object_type in output/<name>_cat.fits
                     └──►  output/<name>_cascade.fits  (full cascade columns + timings)
```

Production classification path: `combined.py cascade` — `CLASS_STAR` and `MU_MAX` for every source, `SPREAD_MODEL` only where the fast model’s \(p(\mathrm{star})\) is within `CASCADE_MARGIN` of 0.5 (~30% of sources on the Subaru frame).

## Entry scripts

| Script | What it does |
|---|---|
| `run_sourcextractor.sh` | Builds the SE++ image, lists images via `images.py`, runs `sourcextractor++` (4 threads) per image |
| `run_stargal.sh` | Runs `config/psf_pipeline.sh` in parallel where the PSF/reference catalog is missing, then `spread_model.py`; if a trained model exists, runs `combined.py cascade` |
| `run_cnn_comparison.sh` | Injects synthetic sources, measures them, trains `combined.py` + CNN, applies classes, runs the cascade, writes comparison plots |

## Python modules

| File | Role |
|---|---|
| `images.py` | Discovers inputs under `samples/` (or `SAMPLES`), returns name, path, HDU, weight, zero point, gain, saturation, pixel scale |
| `spread_model.py` | PSFEx reader, SExtractor-style `SPREAD_MODEL` / `SPREADERR_MODEL`, `EXTENDED_CLASS`, plus `CLASS_STAR` and `MU_*` via `measure()` → `output/<name>_stargal.fits` |
| `class_star.py` | SExtractor `CLASS_STAR` neural net on SE++ footprints (`config/default.nnw`) |
| `mu_max.py` | `MU_MAX` / `MU_THRESHOLD` and `mu_class` from the stellar locus |
| `combined.py` | HistGradientBoostingClassifier on classical features; steps: `train`, `predict`, `apply`, `cascade` |
| `inject.py` | Injects labeled stars/galaxies into CCDs for supervised training |
| `cnn_dataset.py` | Cutouts + classical measurements for injected/real sources; classical timing benchmark |
| `cnn.py` | Small CNN on cutouts; `train` / `compare` vs classical methods and the combined trees |
| `compare_truth.py` | Gaia / SDSS (/ Legacy Surveys) labels over each footprint → `output/<prefix>_truth.fits` |
| `compare_rubin.py` | Rubin visit `extendedness` vs classical calls on the coadd cutouts |
| `plot_detections.py` | Detection overlays (flags / classes / class_star / combined) |
| `plot_truth.py` | Side-by-side external labels vs classical calls |

## Config

| Path | Role |
|---|---|
| `config/psf_pipeline.sh` | Decompress → SExtractor (bright) → PSFEx → reference SExtractor catalog with classic `SPREAD_MODEL` / `CLASS_STAR` (validation only) |
| `config/stellar_locus.py` | FWHM range of PSF stars from the pre-PSFEx catalog |
| `config/prepsfex.param` / `reference.param` | SExtractor parameter lists |
| `config/default.nnw` | `CLASS_STAR` network weights |

## Important outputs

Under `output/` (git-ignored):

| Pattern | Contents |
|---|---|
| `<name>_cat.fits` | SE++ catalog; after the cascade, includes `object_type` |
| `<name>_bkg.fits`, `_var.fits`, `_seg.fits` | Background, variance, segmentation |
| `psf/<name>_prepsfex.psf` | PSFEx model |
| `<name>_sex2_cat.fits` | Classic SExtractor reference (validation) |
| `<name>_stargal.fits` | SE++ + `spread_model`, `class_star`, `mu_*`, matched classic columns |
| `<name>_cascade.fits` | Cascade class / \(p(\mathrm{star})\) / measured mask + `T_*` timing keywords |
| `cnn/combined.pkl` | Trained full + fast tree models |
| `cnn/comparison.{json,png}` | Accuracy / timing comparison |

## Reading `object_type`

```python
from astropy.table import Table
t = Table.read("output/SUPA0155974p_ccd0_cat.fits")
print(t["object_type"])  # point_source | spread_source | undefined
```

Re-run only the cascade (needs `output/cnn/combined.pkl`, catalogs, and PSFs):

```bash
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/work" -w /work stargal-python \
  python -W ignore combined.py cascade
# or: python combined.py cascade --only SUPA0155974p_ccd0 --jobs 4
```

## Accuracy and cost (Subaru frame)

On held-out injected sources: full combined model ~98.2%, fast (no `SPREAD_MODEL`) ~96.2%, cascade ~97.8% while computing `SPREAD_MODEL` for ~30% of sources. On this hardware, after the cascade, SourceXtractor++ dominates wall time (~70%); PSF modelling ~23%; cascade `SPREAD_MODEL` ~6%.

## Notebooks

Course / exploratory notebooks live under `notebooks/` and are not required to run the pipeline above.
