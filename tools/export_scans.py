"""Package NIfTI scans into one ROI Draw scans file that raters open in the app.

Quick, one scan:
    python tools/export_scans.py --image rat01_T2.nii.gz -o rat01_scans.json
    python tools/export_scans.py --image t2.nii.gz --image fa.nii.gz --labels atlas.nii.gz --mask brain.nii.gz -o scans.json

Several scans, layers and your own structures: write a config file (see examples/config.json) and run
    python tools/export_scans.py examples/config.json -o scans.json

All images of one scan must share one voxel grid. The first image sets the orientation; masks drawn in
the app are written back on exactly that grid by import_masks.py.
"""
import argparse
import base64
import datetime
import json
import os
import re
import sys
import warnings

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roidraw_io as io  # noqa: E402

MARGIN = 4  # pixels of background kept around the brain


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode()


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "layer"


def to_u8(a, lo, hi):
    return np.clip((a - lo) / (hi - lo if hi > lo else 1.0) * 255.0, 0, 255)


def export_scan(tag, layers, labels=None, mask=None, plane="coronal", label=None, rgb_order=None):
    """layers: list of (display name, path, is_rgb). Returns the scan entry of a scans file."""
    if plane not in io.PLANES:
        raise ValueError(f"plane must be one of {', '.join(io.PLANES)}")
    P = io.PLANES[plane]
    grid = nib.load(layers[0][1])
    aff, shape = grid.affine, grid.shape[:3]
    ornt = io.orientation(aff)

    def load(path, rgb=False):
        img = nib.load(path)
        a = np.asarray(img.dataobj, dtype=np.float32)
        if rgb:
            a = a.reshape(a.shape[:3] + (-1,))
            if a.shape[3] != 3:
                raise ValueError(f"{path}: a colour layer needs 3 values per voxel, found {a.shape[3]}")
            # colour components are taken to follow the voxel axes (as DIPY writes colour FA); reorder them so
            # red = left-right, green = anterior-posterior, blue = superior-inferior. rgb_order overrides.
            a = a[..., list(rgb_order) if rgb_order else [i for k in range(3) for i in range(3) if int(ornt[i][0]) == k]]
        elif a.ndim > 3:
            a = a.reshape(a.shape[:3] + (-1,))[..., 0]
        if a.shape[:3] != shape:
            raise ValueError(f"{path} is {a.shape[:3]}, expected {shape}: all images of '{tag}' must share one voxel grid")
        if not np.allclose(img.affine, aff, atol=1e-3):
            warnings.warn(f"{os.path.basename(path)}: header orientation differs from {os.path.basename(layers[0][1])}; "
                          "using the first image's orientation for all layers")
        return io.to_canonical(np.nan_to_num(a), ornt)

    imgs = [(name, load(p, rgb), rgb) for name, p, rgb in layers]
    lab = io.to_canonical(np.asarray(nib.load(labels).dataobj), ornt) if labels else None
    if lab is not None:
        if lab.shape != imgs[0][1].shape[:3]:
            raise ValueError(f"{labels}: labels must be on the same grid as the images")
        if lab.min() < 0 or lab.max() > 255:
            raise ValueError(f"{labels}: label values must be 0-255")
        lab = lab.astype(np.uint8)
    if mask:
        bm = io.to_canonical(np.asarray(nib.load(mask).dataobj), ornt) > 0
    else:
        ref = imgs[0][1] if imgs[0][1].ndim == 3 else imgs[0][1].max(-1)
        nz = ref[ref > 0]
        bm = ref > (0.1 * np.percentile(nz, 99) if nz.size else 0)
    if not bm.any():
        raise ValueError(f"{tag}: the brain mask is empty")

    ax = P["axis"]
    zs = [i for i in range(bm.shape[ax]) if io.get_slice(bm, ax, i).any()]
    if P["descending"]:
        zs = zs[::-1]
    allbm = np.stack([io.to_display(io.get_slice(bm, ax, i)) for i in zs]).any(0)
    r, c = np.where(allbm)
    r0, r1 = max(int(r.min()) - MARGIN, 0), min(int(r.max()) + MARGIN + 1, allbm.shape[0])
    c0, c1 = max(int(c.min()) - MARGIN, 0), min(int(c.max()) + MARGIN + 1, allbm.shape[1])

    def disp(vol, i):
        return io.to_display(io.get_slice(vol, ax, i))[r0:r1, c0:c1]

    meta = []
    for name, a, rgb in imgs:
        vals = a[bm]
        hi = float(np.percentile(vals, 99.5)) or float(vals.max()) or 1.0
        lo = min(0.0, float(np.percentile(vals, 0.5)))
        meta.append({"id": slug(name), "name": name, "rgb": rgb, "lo": lo, "hi": hi})
    ids = [m["id"] for m in meta]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{tag}: layer names must be distinct: {ids}")

    slices = []
    for i in zs:
        s = {"z": int(i), "layers": {m["id"]: b64(to_u8(disp(a, i), m["lo"], m["hi"])) for m, (_, a, _) in zip(meta, imgs)}}
        if lab is not None:
            s["labels"] = b64(disp(lab, i))
        slices.append(s)

    cz = io.canonical_zooms(grid.header.get_zooms()[:3], ornt)
    ca, cb = io.in_plane_axes(ax)
    voxel_mm = [float(cz[ca]), float(cz[cb]), float(cz[ax])]
    geometry = {"plane": plane, "axis": ax, "crop": [r0, r1, c0, c1], "w": c1 - c0, "h": r1 - r0,
                "canonical_shape": [int(v) for v in bm.shape], "voxel_mm": voxel_mm,
                "affine": np.asarray(aff, float).round(8).tolist(), "shape": [int(v) for v in shape],
                "ornt": np.asarray(ornt).astype(int).tolist()}
    return {"tag": tag, "label": label or tag, "w": c1 - c0, "h": r1 - r0, "voxel_mm": voxel_mm, "plane": plane,
            "orient": {k: P[k] for k in ("top", "left", "right", "order")},
            "layers": [{"id": m["id"], "name": m["name"], "rgb": m["rgb"]} for m in meta],
            "has_labels": lab is not None, "geometry": geometry, "slices": slices}


def build(name, scans, structures=None):
    return {"format": io.SCANS_FORMAT, "version": io.VERSION, "name": name,
            "created": datetime.date.today().isoformat(),
            "structures": structures or io.DEFAULT_STRUCTURES, "scans": scans}


def parse_structure(s):
    """id:Name[:#colour[:label,label]]"""
    p = s.split(":")
    if len(p) < 2:
        raise argparse.ArgumentTypeError("use id:Name[:#colour[:label,label]]")
    d = {"id": p[0], "name": p[1], "color": p[2] if len(p) > 2 and p[2] else "#33d17a", "labels": []}
    if len(p) > 3 and p[3]:
        d["labels"] = [int(v) for v in p[3].split(",")]
    return d


def from_config(path):
    cfg = json.load(open(path, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(path))
    rel = lambda p: p if p is None or os.path.isabs(p) else os.path.join(base, p)  # noqa: E731
    scans = []
    for sc in cfg["scans"]:
        layers = [(n, rel(p), False) for n, p in sc.get("layers", {}).items()]
        layers += [(n, rel(p), True) for n, p in sc.get("rgb", {}).items()]
        if not layers:
            raise ValueError(f"scan {sc['tag']}: give at least one layer")
        scans.append(export_scan(sc["tag"], layers, rel(sc.get("labels")), rel(sc.get("mask")),
                                 sc.get("plane", cfg.get("plane", "coronal")), sc.get("label"),
                                 sc.get("rgb_order", cfg.get("rgb_order"))))
        print(f"  {sc['tag']}: {len(scans[-1]['slices'])} slices, {scans[-1]['w']}x{scans[-1]['h']} px")
    return build(cfg.get("name") or os.path.splitext(os.path.basename(path))[0], scans, cfg.get("structures"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="config JSON describing several scans")
    ap.add_argument("--image", action="append", help="NIfTI image to show (repeat for more layers; first sets the grid)")
    ap.add_argument("--rgb", action="append", default=[], help="colour image with 3 values per voxel, e.g. colour FA")
    ap.add_argument("--labels", help="label image shown as a reference outline (optional)")
    ap.add_argument("--mask", help="brain mask; chooses slices and the crop (default: intensity threshold)")
    ap.add_argument("--plane", default="coronal", choices=list(io.PLANES))
    ap.add_argument("--tag", help="scan id (default: first image's file name)")
    ap.add_argument("--structure", action="append", type=parse_structure,
                    help="structure to draw, id:Name[:#colour[:labels]] (repeat). Default: corpus callosum and L/R hippocampus")
    ap.add_argument("--name", help="name shown in the app for this scans file")
    ap.add_argument("-o", "--out", required=True, help="output scans file (.json)")
    a = ap.parse_args(argv)
    if a.config:
        pack = from_config(a.config)
    elif a.image:
        tag = a.tag or re.sub(r"\.nii(\.gz)?$", "", os.path.basename(a.image[0]))
        layers = [(re.sub(r"\.nii(\.gz)?$", "", os.path.basename(p)), p, False) for p in a.image]
        layers += [(re.sub(r"\.nii(\.gz)?$", "", os.path.basename(p)), p, True) for p in a.rgb]
        pack = build(a.name or tag, [export_scan(tag, layers, a.labels, a.mask, a.plane)], a.structure)
    else:
        ap.error("give a config file or --image")
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(pack, fh, separators=(",", ":"))
    print(f"wrote {a.out} ({os.path.getsize(a.out) // 1024} KB, {len(pack['scans'])} scan(s))")


if __name__ == "__main__":
    main()
