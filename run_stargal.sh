#!/usr/bin/env bash
# Star/galaxy separation on top of the SourceXtractor++ catalogs (run ./run_sourcextractor.sh first):
#   PSFEx PSF per image + classic SExtractor reference (config/psf_pipeline.sh), then
#   SExtractor-style SPREAD_MODEL, CLASS_STAR and MU_ for every SE++ source (spread_model.py), then
#   once the classifier is trained (run_cnn_comparison.sh), object_type (point_source / spread_source /
#   undefined) in every SE++ catalog output/<name>_cat.fits (combined.py cascade).
set -euo pipefail

cd "$(dirname "$0")"
SE_IMAGE=sourcextractor:1.1.0-conda
PY_IMAGE=stargal-python
JOBS=${JOBS:-4}
# Run as the host user so files written to the bind mount stay owned (and writable) by them on Linux.
AS_USER=(--user "$(id -u):$(id -g)" -e HOME=/tmp)

docker build -q -f python_tools.Dockerfile -t "$PY_IMAGE" . >/dev/null

docker run --rm "${AS_USER[@]}" -v "$PWD:/work" -w /work "$PY_IMAGE" python images.py |
while read -r name _; do
  if [[ ! -f "output/psf/${name}_prepsfex.psf" || ! -f "output/${name}_sex2_cat.fits" ]]; then
    echo "$name"
  fi
done |
xargs -r -P "$JOBS" -I{} docker run --rm --platform linux/amd64 "${AS_USER[@]}" -v "$PWD:/work" -w /work "$SE_IMAGE" \
  bash config/psf_pipeline.sh {}

docker run --rm "${AS_USER[@]}" -v "$PWD:/work" -w /work "$PY_IMAGE" python spread_model.py "$@"

if [[ -f output/cnn/combined.pkl ]]; then
  docker run --rm "${AS_USER[@]}" -v "$PWD:/work" -w /work "$PY_IMAGE" python -W ignore combined.py cascade
else
  echo "no output/cnn/combined.pkl: run ./run_cnn_comparison.sh to train the classifier and add object_type to the catalogs"
fi
