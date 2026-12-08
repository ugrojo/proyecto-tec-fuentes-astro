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
| `pipeline.Dockerfile` | `stargal-pipeline` | The whole folder pipeline in one image: SE++, SExtractor, PSFEx and the classification code |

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

## Folder pipeline (classification only)

`pipeline.py` classifies whatever is dropped into one inbox folder, moving each image through one folder per step, and writes one catalog per exposure. It does no training: it needs a model from the training process (`run_cnn_comparison.sh` writes one to `output/cnn/combined.pkl`). It runs on the host with the Python standard library and starts the same Docker images as the scripts above.

```bash
mkdir -p pipeline/models/SuprimeCam                    # one model per instrument (FITS INSTRUME keyword)
cp output/cnn/combined.pkl pipeline/models/SuprimeCam/
./pipeline.py status                                   # creates the folders
cp frame.fits.fz frame.weight.fits.fz pipeline/inbox/
./pipeline.py run                                      # batch: process everything waiting, then exit
./pipeline.py watch                                    # or: keep running and pick up new uploads
                                                       #   (status page: http://127.0.0.1:8023/)
./pipeline.py retry 03_psf                             # move a step's failed items back to its input
./pipeline.py web                                      # only the status page, e.g. after a batch run
```

```
pipeline/
├─ inbox -> 01_split/input  .fits or .fits.fz, plus the matching .weight.fits / .weight.fits.fz if any
├─ 01_split/       one item per image, per CCD for a mosaic (images.py split); fails if models/ has no
│                  model for the image's instrument (Rubin coadds today)
├─ 02_detect/      SourceXtractor++ (run_sourcextractor.sh)
├─ 03_psf/         PSFEx (config/psf_pipeline.sh, without the reference catalog)
├─ 04_classify/    combined.py cascade: object_type
├─ 05_assemble/    waits for every image of an exposure, then merges them (assemble.py)
├─ models/<instrument>/combined.pkl
├─ output/<exposure>/
│  ├─ <exposure>_cat.fits   SE++ catalog of every image + image, ccd and object_type columns
│  └─ run.json              timings per image and step, model checksum, git commit, Docker image IDs
└─ web/                     the status page: saved filters and searches, the source index (sources.sqlite)
```

Each step folder has `input/` (waiting), `work/` (running), `processed/` (done) and `failed/` (with an `error.log`; `./pipeline.py status` lists them). An item is a folder (`item.json`, `image/`, `logs/` and what the steps added) that moves from step to step. Steps only add files, so every hand-over is a hardlink copy and the `processed/` copies cost no extra disk space.

- An exposure with a failed image waits in `05_assemble/input` until that image is retried; `status` shows where the missing ones are.
- Ctrl-C or SIGTERM interrupts the running steps; the next `run` / `watch` resumes them.
- An upload is picked up once it hasn't changed for 5 s: copy the weight map before or together with its image. Names may only use letters, digits and `. _ + -`; anything else (other names, folders, broken symlinks) goes to `01_split/failed/` with the reason, and `retry 01_split` puts it back in the inbox.
- Keep `pipeline/` inside the repository (the containers mount the repository) and on a Linux filesystem, for hardlinks and atomic renames: under WSL, not under `/mnt/c`.

### Status page

`./pipeline.py watch` also serves a status page (`pipeline_web.py` + `pipeline_web.html` + `pipeline_help.html` + `pipeline_guide.html`, standard library only) at http://127.0.0.1:8023/. `--web HOST:PORT` (or `$PIPELINE_WEB`) moves it and `--web off` turns it off; `./pipeline.py web` serves it without processing anything. It reads the pipeline folder on every refresh, so it also shows what a batch run or an earlier watcher did.

- **Overview**: uploads (one per file dropped in the inbox, i.e. one exposure) counted as pending (in the inbox), being processed, failed (the upload or one of its images is in a `failed/` folder) and completed (all its images through `05_assemble`); the images (CCDs) in each state; the sources classified; per step, its counts; the last 10 pending, being processed and completed uploads; and every failed one with its error.
- **Steps**: the same for one step, where `input/` is pending, `work/` being processed, `failed/` failed and `processed/` completed (01_split counts uploads, the other steps images). Failed files show their error and the `retry` command.
- **Details**: any file opens its facts, step history (times and results), `error.log`, step logs and files.
- **Search files**: one row per file and step (by default only each file's latest stage), or one row per exposure. Filters:
  - stage and status; name contains;
  - date/time of the last change (claimed, finished or failed): the last hour / 24 h / 7 / 30 days, or between two dates;
  - FITS data, from the image headers: instrument (`INSTRUME`), band (`FILTER01`/`FILTER`), object (`OBJECT`), observation date (`DATE-OBS` + `UT-STR`), CCD (`DET-ID`), with or without a weight map, and a cone search (RA, Dec, radius) on the image centre (from the WCS);
  - measurements: exposure time, airmass, zero point, pixel scale, seeing (PSFEx FWHM in arcsec), PSF stars, number of sources and the percentage of point sources.

  A filter can be saved under a name (saving under an existing name replaces it; "last 24 hours" stays relative). Search results can be saved too: a saved search keeps the rows as they were and can be reopened, run again or exported as CSV / JSON. Both are kept in `pipeline/web/`.
- **Search sources**: every detected source, 200 per page, sorted by any column (server side), with the counts per type. A source is at the stage of its image: from `02_detect` it has the SE++ measurements (`<name>_cat.fits`), from `04_classify` also the classification (`<name>_cascade.fits`); images before `02_detect` have none. Filters:
  - file: exposure, image (the "Show its sources" button of a file or exposure), name contains, CCD;
  - stage, status of its image, and catalog (classified, or detected only);
  - FITS data, the catalog columns: type (`object_type`: point / extended / undefined), whether the cascade measured SPREAD_MODEL, p(star), CLASS_STAR, SPREAD_MODEL; AUTO magnitude, its error, S/N (AUTO flux / error), isophotal magnitude; ellipticity, elongation, isophotal area, semi-major axis; the SE++ flags saturated / blended / at the image edge and any aperture-photometry flag (only these, or exclude them); a cone (RA, Dec, radius in arcsec) and an X / Y box; and from its image's header instrument, band, object, observation date, exposure time, airmass and seeing;
  - date/time of the last change of its image.

  Source filters and source searches are saved like the file ones (`source_filters.json`, `source_searches.json`). A saved source search keeps up to 500,000 sources as they were (one SQLite file each, `pipeline/web/source_searches/`), can be reopened, paged, sorted, run again or exported as CSV; the current results export as CSV too. Clicking a source shows all its measurements, how the cascade classified it, its image, and its neighbours within 10″.

  **View** (on every source, and in its details) shows the image of the source, made when clicked (`pipeline_cutout.py`, standard library) from the files `02_detect` left in its item folder. SE++'s segmentation map (`<name>_seg.fits`) gives each source's footprint, the pixels it was detected and measured on, and the catalog gives its bounding box (`pixel_boundaries_*`). So the default view is the square around the source's centre that holds its whole footprint, with a 50% margin (at least 25 px, at most the image's size: a bright star's bleed trail can run through the whole CCD). − / + make it smaller or bigger by √2 per step (keys − + 0), from 7 px up to the whole CCD; views wider than 400 px are binned. Drawn over it: its footprint's outline, those of the sources around it, optionally its shape ellipse (3a × 3b), and North / East from the WCS. The brightness is in units of SE++'s sky noise at the source, after its background map: asinh (faint wings and the core at once), linear up to its peak, or "faint" (−2σ to +8σ). Save PNG keeps what is shown. Sources deblended from one detection share its label in the map; their pixels are split by the closest shape ellipse, an estimate the page says it is (on Suprime-Cam it matches the catalog's `n_detected_pixels` exactly for two thirds of them, within 7% for nine in ten). Every other footprint is exact.

  The sources come from an index the page keeps in `pipeline/web/sources.sqlite` (standard library: the FITS tables are read with `struct`, into SQLite). A background thread reads a catalog when it appears or changes and drops the images that left the pipeline; the page shows how far it is. It takes about as much disk as the catalogs themselves (~15 MB per Suprime-Cam exposure, 57,000 sources) and is only a cache: delete it and it is built again.
- **Walkthrough**: the page step by step, from dropping an exposure in the inbox to its catalog and the image of a source, with a screenshot of each step whose numbered markers the text explains, and a button to try each step. Its text is `pipeline_guide.html` and its screenshots `pipeline_guide/*.webp`. After the page or the guide changes, `./pipeline_guide_shots.sh [pipeline folder]` makes the screenshots again (and their sizes in the guide): it serves a throwaway copy of a pipeline folder with a completed exposure on port 8024 with this checkout's page, adds a damaged upload to show a failure, and has `pipeline_guide_shots.mjs` (Playwright) save a filter and a search in it, open each part of the page and draw the markers of each `li[data-target]` of the guide (Docker, Node.js and the `stargal-pipeline` image needed).
- **Help**: how a FITS file goes through the pipeline (a diagram of the steps and of the classification cascade), every option each step gives SourceXtractor++, SExtractor, PSFEx and the classifier with its value and why it was chosen, the SE++ defaults the detection relies on, how to reproduce a result by hand, the catalog columns, and every field and option of the page. A search box finds any entry (keys: `?` on any tab, `/` on the Help tab, ↑ ↓ Enter), and the `?` next to a field opens its entry. Its text is `pipeline_help.html`: keep it in step with the code when an option changes.

The header facts are written to `item.json` by `images.py split` (under `fits`), the PSF size and the source counts by `03_psf` and `04_classify` (in its `history`); images processed before these were recorded have none, so a filter on them leaves them out. The page only answers to `localhost` (other host names: `PIPELINE_WEB_HOSTS=name,...`) and takes changes as JSON only, so other websites can't use it.

### As a single container

`pipeline.Dockerfile` packs the same pipeline into one image. Every tool is installed in it, so the steps run as local processes (`NO_DOCKER=1`) and no Docker socket is needed; the pipeline folder is mounted as `/data` and can live anywhere on the host.

```bash
docker build -f pipeline.Dockerfile --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t stargal-pipeline .
mkdir -p pipeline/models/SuprimeCam && cp output/cnn/combined.pkl pipeline/models/SuprimeCam/
# watcher (the default command), in the background; --stop-timeout lets `docker stop` finish a hand-over:
docker run -d --name stargal-pipeline --stop-timeout 60 --user "$(id -u):$(id -g)" -v "$PWD/pipeline:/data" \
  -p 127.0.0.1:8023:8023 stargal-pipeline    # status page: http://localhost:8023/
# batch run, status, retry:
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/pipeline:/data" stargal-pipeline run
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/pipeline:/data" stargal-pipeline status
docker stop stargal-pipeline    # interrupts the running steps; they resume on the next start
```

Create the host folder before mounting it (otherwise Docker creates it owned by root), and pass `--user` so the files in it stay yours. Inside the container the status page listens on all interfaces (`PIPELINE_WEB=0.0.0.0:8023`), so publish it on the host's loopback (`-p 127.0.0.1:8023:8023`) to keep it to this computer. The image pins scikit-learn to the version `python_tools.Dockerfile` trains with, since a pickled model may not load under another version: change both together.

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
| `pipeline.py` | Folder pipeline (classification only): inbox → split → detect → PSF → classify → assemble → `pipeline/output/`; `watch` also serves the status page |

## Python modules

| File | Role |
|---|---|
| `images.py` | Discovers inputs under `samples/` (or `SAMPLES`), returns name, path, HDU, weight, zero point, gain, saturation, pixel scale; `split` turns one upload into `pipeline.py` items |
| `assemble.py` | `pipeline.py` step 05: merges the classified catalogs of an exposure's images |
| `pipeline_web.py` | `pipeline.py`'s status page: counts, latest and failed files, search, saved filters and searches (page: `pipeline_web.html`, its Help tab: `pipeline_help.html`, its Walkthrough tab: `pipeline_guide.html` and `pipeline_guide/`) |
| `pipeline_guide_shots.sh`, `.mjs` | Make the Walkthrough tab's screenshots again, from a throwaway copy of a pipeline folder |
| `pipeline_sources.py` | The status page's source search: reads the catalogs into a SQLite index, filters, pages, saves and exports sources |
| `pipeline_cutout.py` | The status page's source images: a PNG of one source and its surroundings with its footprint (SE++ segmentation map), made on request |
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
| `config/psf_pipeline.sh` | Decompress → SExtractor (bright) → PSFEx → reference SExtractor catalog with classic `SPREAD_MODEL` / `CLASS_STAR` (validation only; `REFERENCE=0` skips it) |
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
