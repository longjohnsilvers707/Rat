"""Agreement between raters: Dice per scan and structure, straight from masks files.

    python tools/dice.py masks_JS.json masks_AB.json [masks_CD.json ...] [--csv agreement.csv]

Every pair of files is compared. Only slices both raters covered (drew on, or marked the structure absent)
count, so an unfinished drawing doesn't drag the score down; the number of shared slices is reported.
"""
import argparse
import csv
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roidraw_io as io  # noqa: E402


def compare(a, b):
    rows = []
    tags = sorted({d["tag"] for d in a["drawings"].values()} & {d["tag"] for d in b["drawings"].values()})
    for tag in tags:
        geom = a["scans"].get(tag) or b["scans"].get(tag)
        if not geom:
            continue
        vox_mm3 = geom["voxel_mm"][0] * geom["voxel_mm"][1] * geom["voxel_mm"][2]
        acc = {}
        for k, da in a["drawings"].items():
            db = b["drawings"].get(k)
            if da["tag"] != tag or not db or not io.covered(da) or not io.covered(db):
                continue
            ma, mb = io.drawing_mask(da, geom) > 0, io.drawing_mask(db, geom) > 0
            s = acc.setdefault(da["structure"], [0, 0, 0, 0])
            s[0] += int((ma & mb).sum()); s[1] += int(ma.sum()); s[2] += int(mb.sum()); s[3] += 1
        for st, (inter, na, nb, n) in sorted(acc.items()):
            dice = 2 * inter / (na + nb) if na + nb else float("nan")
            rows.append({"rater_a": a["rater"], "rater_b": b["rater"], "scan": tag, "structure": st, "slices": n,
                         "dice": round(dice, 4), "volume_a_mm3": round(na * vox_mm3, 3), "volume_b_mm3": round(nb * vox_mm3, 3)})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("masks", nargs="+")
    ap.add_argument("--csv", help="also write the table to this CSV file")
    a = ap.parse_args(argv)
    if len(a.masks) < 2:
        ap.error("give at least two masks files")
    files = [io.load_masks(p) for p in a.masks]
    rows = []
    for x, y in itertools.combinations(files, 2):
        rows += compare(x, y)
    if not rows:
        print("No slices covered by both raters of any pair.")
        return rows
    hdr = f"{'rater A':<14}{'rater B':<14}{'scan':<18}{'structure':<11}{'slices':>7}{'Dice':>8}{'vol A mm3':>11}{'vol B mm3':>11}"
    print(hdr)
    for r in rows:
        print(f"{r['rater_a'][:13]:<14}{r['rater_b'][:13]:<14}{r['scan'][:17]:<18}{r['structure'][:10]:<11}"
              f"{r['slices']:>7}{r['dice']:>8.3f}{r['volume_a_mm3']:>11.3f}{r['volume_b_mm3']:>11.3f}")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {a.csv}")
    return rows


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
