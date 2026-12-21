"""Turn masks files downloaded from ROI Draw into NIfTI label images, one folder per rater.

    python tools/import_masks.py masks_JS_2026-12-21.json masks_AB_2026-12-22.json -o manual_masks

Writes, for every rater and scan,
    <out>/<rater>/<scan>_labels.nii.gz      on the scan's original voxel grid (same affine as the exported image)
    <out>/<rater>/<scan>_coverage.json      slices drawn / marked empty per structure, voxel counts, volumes
and <out>/labels.json mapping label values to structures (label k = k-th structure in the file).
Only slices the rater drew or marked empty are filled; slices they never touched stay 0.
"""
import argparse
import json
import os
import re
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roidraw_io as io  # noqa: E402


def safe(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_") or "rater"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("masks", nargs="+", help="masks files downloaded from the app")
    ap.add_argument("-o", "--out", required=True, help="output folder")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    label_map = {}
    for path in a.masks:
        mf = io.load_masks(path)
        structs = mf.get("structures") or io.DEFAULT_STRUCTURES
        value = {s["id"]: k + 1 for k, s in enumerate(structs)}
        for s in structs:
            prev = label_map.get(value[s["id"]])
            if prev and prev["id"] != s["id"]:
                sys.exit(f"{path}: structure order differs from an earlier file ({prev['id']} vs {s['id']}); import them separately")
            label_map[value[s["id"]]] = {"id": s["id"], "name": s["name"]}
        rdir = os.path.join(a.out, safe(mf["rater"]))
        os.makedirs(rdir, exist_ok=True)
        tags = sorted({d["tag"] for d in mf["drawings"].values()})
        for tag in tags:
            if tag not in mf["scans"]:
                print(f"  {mf['rater']} / {tag}: no geometry in the file (scan never opened in the app?), skipped")
                continue
            geom = mf["scans"][tag]
            vols, cov = io.masks_to_volumes(mf, tag)
            lab = np.zeros(tuple(geom["shape"]), np.uint8)
            overlap = np.zeros(lab.shape, np.uint8)
            vox_mm3 = float(np.prod(geom["voxel_mm"]))
            for st, v in vols.items():
                if st not in value:
                    continue
                overlap += v > 0
                lab[v > 0] = value[st]
                cov[st]["n_vox"] = int((v > 0).sum())
                cov[st]["volume_mm3"] = round(cov[st]["n_vox"] * vox_mm3, 4)
            cov["_overlapping_voxels"] = int((overlap > 1).sum())
            nib.save(nib.Nifti1Image(lab, np.asarray(geom["affine"])), os.path.join(rdir, f"{safe(tag)}_labels.nii.gz"))
            with open(os.path.join(rdir, f"{safe(tag)}_coverage.json"), "w") as fh:
                json.dump(cov, fh, indent=1)
            summary = ", ".join(f"{st} {c['n_vox']} vox" for st, c in cov.items() if not st.startswith("_"))
            print(f"  {mf['rater']} / {tag}: {summary}" + (f" ({cov['_overlapping_voxels']} overlapping)" if cov["_overlapping_voxels"] else ""))
    with open(os.path.join(a.out, "labels.json"), "w") as fh:
        json.dump(label_map, fh, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
