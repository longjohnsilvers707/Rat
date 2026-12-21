"""Turn existing label images into a ROI Draw masks file, e.g. to preload someone's earlier segmentation.

    python tools/masks_from_labels.py scans.json --labels rat01=rat01_manual.nii.gz --rater "Jordan S." -o masks_jordan.json
    python tools/masks_from_labels.py scans.json --labels rat01=seg.nii.gz --rater Atlas --structure cc --absent -o m.json

Label values are matched to structures through the "labels" list of each structure in the scans file.
Each label image must be on the same voxel grid as the scan's exported images.
By default only slices containing the structure are written (as drawn); --absent also marks the other
exported slices as "structure absent".
"""
import argparse
import datetime
import json
import os
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roidraw_io as io  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scans", help="scans file the masks belong to")
    ap.add_argument("--labels", action="append", required=True, metavar="TAG=PATH", help="label image for one scan (repeat)")
    ap.add_argument("--rater", required=True, help="name stored in the masks file")
    ap.add_argument("--structure", action="append", help="only these structure ids (default: all)")
    ap.add_argument("--absent", action="store_true", help="mark slices without the structure as absent")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    pack = json.load(open(a.scans, encoding="utf-8"))
    if pack.get("format") != io.SCANS_FORMAT:
        sys.exit(f"{a.scans} is not a ROI Draw scans file")
    scans = {sc["tag"]: sc for sc in pack["scans"]}
    structs = [s for s in pack["structures"] if not a.structure or s["id"] in a.structure]
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    drawings, geoms = {}, {}
    for item in a.labels:
        tag, path = item.split("=", 1)
        if tag not in scans:
            sys.exit(f"{tag} is not in {a.scans} (scans: {', '.join(scans)})")
        sc, g = scans[tag], scans[tag]["geometry"]
        img = nib.load(path)
        if list(img.shape[:3]) != g["shape"]:
            sys.exit(f"{path} is {img.shape[:3]}, but {tag} was exported on a {tuple(g['shape'])} grid")
        lab = io.to_canonical(np.asarray(img.dataobj).astype(np.int32), np.asarray(g["ornt"]))
        r0, r1, c0, c1 = g["crop"]
        geoms[tag] = g
        for s in sc["slices"]:
            d2 = io.to_display(io.get_slice(lab, g["axis"], s["z"]))
            full = int(sum(np.isin(d2, st["labels"]).sum() for st in structs))
            d2 = d2[r0:r1, c0:c1]
            for st in structs:
                m = np.isin(d2, st["labels"]).astype(np.uint8)
                if not m.any() and not a.absent:
                    continue
                drawings[f"{tag}__{st['id']}__z{s['z']}"] = {
                    "tag": tag, "structure": st["id"], "z": s["z"], "w": g["w"], "h": g["h"], "rle": io.rle_encode(m),
                    "n_vox": int(m.sum()), "status": "drawn" if m.any() else "none", "saved_at": stamp}
            if full != int(sum(np.isin(d2, st["labels"]).sum() for st in structs)):
                print(f"  warning: {tag} slice {s['z']}: part of the labels lies outside the exported crop")
        n = sum(1 for d in drawings.values() if d["tag"] == tag and d["status"] == "drawn")
        print(f"  {tag}: {n} drawn slice(s)")
    out = {"format": io.MASKS_FORMAT, "version": io.VERSION, "rater": a.rater, "app": "ROI Draw (from labels)",
           "exported_at": stamp, "structures": pack["structures"], "scans": geoms, "drawings": drawings}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print(f"wrote {a.out} ({os.path.getsize(a.out) // 1024} KB, {len(drawings)} drawings)")


if __name__ == "__main__":
    main()
