#!/usr/bin/env bash
# Makes the screenshots of the status page's Walkthrough tab again (pipeline_guide/*.webp), after the page or
# pipeline_guide.html changed. It serves a throwaway copy of a pipeline folder with at least one completed
# exposure, with the page of this checkout, adds a damaged upload to its inbox (the "When a file fails" step),
# lets pipeline_guide_shots.mjs save a filter and a search in it and shoot it, then deletes the copy.
#   ./pipeline_guide_shots.sh [pipeline folder, default: pipeline]
# Needs Docker, the stargal-pipeline image (pipeline.Dockerfile), Node.js and python3; Playwright and its
# Chromium are installed in a temporary folder (the browser is cached in ~/.cache/ms-playwright).
set -euo pipefail
cd "$(dirname "$0")"
src=${1:-pipeline}
port=${GUIDE_PORT:-8024}
name=stargal-guide-shots
url="http://localhost:$port/"
[ -d "$src/output" ] || { echo "$src isn't a pipeline folder with results" >&2; exit 1; }

tmp=$(mktemp -d)
cleanup() { docker rm -f "$name" >/dev/null 2>&1 || true; rm -rf "$tmp"; }
trap cleanup EXIT

echo "copying $src ($(du -sh "$src" | cut -f1))..."
cp -a "$src" "$tmp/pipeline"
rm -rf "$tmp/pipeline/web/source_searches" "$tmp/pipeline/web/"*.json  # no saved filters or searches
printf 'SIMPLE  =                    F / not a FITS image\n' > "$tmp/pipeline/inbox/damaged_upload.fits"

docker run -d --name "$name" --user "$(id -u):$(id -g)" -v "$tmp/pipeline:/data" \
  -v "$PWD/pipeline_web.py:/app/pipeline_web.py:ro" -v "$PWD/pipeline_web.html:/app/pipeline_web.html:ro" \
  -v "$PWD/pipeline_help.html:/app/pipeline_help.html:ro" -v "$PWD/pipeline_guide.html:/app/pipeline_guide.html:ro" \
  -p "127.0.0.1:$port:8023" stargal-pipeline >/dev/null

echo "waiting for the damaged upload to fail and the source index to be read..."
ready() {  # quiet until the page answers
  curl -sf "${url}api/status" 2>/dev/null | python3 -c '
import json, sys
d = json.load(sys.stdin)
sys.exit(0 if any(r["name"] == "damaged_upload" for r in d["overall"]["failed"]) else 1)' 2>/dev/null &&
  curl -sf "${url}api/sources/index" 2>/dev/null | python3 -c '
import json, sys
d = json.load(sys.stdin)
sys.exit(0 if d.get("synced") and not d.get("indexing") and d.get("sources") else 1)' 2>/dev/null
}
for _ in $(seq 180); do ready && break; sleep 1; done
ready || { echo "the copy isn't ready after 3 minutes" >&2; docker logs "$name" | tail -20 >&2; exit 1; }

echo "installing Playwright..."
(cd "$tmp" && npm init -y >/dev/null && npm install --silent --no-audit --no-fund playwright >/dev/null \
  && npx playwright install chromium >/dev/null)
cp pipeline_guide_shots.mjs "$tmp/"
node "$tmp/pipeline_guide_shots.mjs" "$url" "$PWD"
