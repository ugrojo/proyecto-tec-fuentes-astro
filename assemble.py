"""Merge the classified catalogs of all the images (CCDs) of one exposure: pipeline.py step 05_assemble.

  python assemble.py <out_dir> <item_dir> [<item_dir> ...]

Each item_dir holds item.json (images.py split) and <name>_classified.fits (combined.py cascade
--catalog-suffix _classified). Writes <out_dir>/<exposure>_cat.fits: the SE++ catalogs with object_type,
stacked in CCD order, with the image name and CCD number of every source as the first two columns
(source_id restarts on every CCD, so (image, source_id) identifies a source).
"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack


def main():
    out_dir, items = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    infos = [json.loads((p / "item.json").read_text()) for p in items]
    exposures = sorted({info["exposure"] for info in infos})
    if len(exposures) != 1:
        raise SystemExit(f"items from more than one exposure: {', '.join(exposures)}")
    exposure = exposures[0]
    parts = sorted(info["part"] for info in infos)
    if len(set(parts)) != len(parts) or len(parts) != infos[0]["parts"]:
        raise SystemExit(f"{exposure}: expected {infos[0]['parts']} distinct images, got parts {parts}")

    tables = []
    for info, item in sorted(zip(infos, items), key=lambda pair: pair[0]["part"]):
        t = Table.read(item / f"{info['name']}_classified.fits")
        t["object_type"] = np.asarray(t["object_type"]).astype(str)  # an empty catalog reads back as bytes
        t.add_column(np.full(len(t), info["part"], np.int16), name="ccd", index=0)
        t.add_column(np.full(len(t), info["name"]), name="image", index=0)
        tables.append(t)
    t = vstack(tables, metadata_conflicts="silent")
    t.meta.update(EXPOSURE=exposure, NIMAGES=len(tables))

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{exposure}_cat.fits"
    t.write(path, overwrite=True)
    types, counts = np.unique(np.asarray(t["object_type"]), return_counts=True)
    print(f"{exposure}: {len(t)} sources from {len(tables)} images -> {path}; "
          + ", ".join(f"{n} {k}" for k, n in zip(types, counts)))


if __name__ == "__main__":
    main()
