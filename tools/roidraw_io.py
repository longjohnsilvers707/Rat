"""Shared helpers for ROI Draw: orientation handling, the slice display transform and the two file formats.

Scans file  (format "roi-draw-scans", made by export_scans.py, opened in the app)
Masks file  (format "roi-draw-masks", downloaded from the app, read by import_masks.py and dice.py)

Every volume is first put in RAS order (x → right, y → anterior, z → superior). A slice is taken along
the plane's axis and shown as  display = flip_rows(flip_cols(slice.T)),  which gives
  coronal: superior up, subject's right on image left (radiological)
  axial:   anterior up, subject's right on image left
  sagittal: superior up, anterior on image left
The app then crops every slice of a scan to one bounding box (geometry["crop"] = [r0, r1, c0, c1]).
"""
import json

import numpy as np
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform

SCANS_FORMAT = "roi-draw-scans"
MASKS_FORMAT = "roi-draw-masks"
VERSION = 2

RAS = axcodes2ornt(("R", "A", "S"))
PLANES = {
    "coronal": {"axis": 1, "top": "S", "left": "R", "right": "L", "order": "anterior → posterior", "descending": True},
    "axial": {"axis": 2, "top": "A", "left": "R", "right": "L", "order": "superior → inferior", "descending": True},
    "sagittal": {"axis": 0, "top": "S", "left": "A", "right": "P", "order": "left → right", "descending": False},
}
DEFAULT_STRUCTURES = [
    {"id": "cc", "name": "Corpus callosum", "color": "#33d17a", "labels": [3, 4]},
    {"id": "lh", "name": "Left hippocampus", "color": "#2f9bff", "labels": [1]},
    {"id": "rh", "name": "Right hippocampus", "color": "#ff7a1a", "labels": [2]},
]


# ---------- orientation
def orientation(affine):
    return io_orientation(affine)


def to_canonical(arr, ornt):
    """Reorder the first three axes of arr from the image's own order into RAS."""
    return apply_orientation(arr, ornt)


def from_canonical(arr, ornt):
    """Inverse of to_canonical."""
    return apply_orientation(arr, ornt_transform(RAS, np.asarray(ornt)))


def canonical_zooms(zooms, ornt):
    z = np.empty(3)
    for i in range(3):
        z[int(ornt[i][0])] = zooms[i]
    return z


def in_plane_axes(axis):
    """(column axis, row axis) of a slice taken along `axis`."""
    a, b = [k for k in range(3) if k != axis]
    return a, b


# ---------- slices
def get_slice(vol, axis, i):
    return np.take(vol, i, axis=axis)


def set_slice(vol, axis, i, a2):
    idx = [slice(None)] * vol.ndim
    idx[axis] = i
    vol[tuple(idx)] = a2


def to_display(a2):
    return np.swapaxes(a2, 0, 1)[::-1, ::-1]


def from_display(d2):
    return np.swapaxes(d2[::-1, ::-1], 0, 1)


# ---------- run-length encoding (row-major over the cropped display slice, first run counts zeros)
def rle_encode(m):
    flat = np.asarray(m).ravel() > 0
    if flat.size == 0:
        return "0"
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate([[0], change, [flat.size]])).tolist()
    if flat[0]:
        runs = [0] + runs
    return ",".join(map(str, runs))


def rle_decode(s, h, w):
    m = np.zeros(h * w, np.uint8)
    p, v = 0, 0
    for n in map(int, s.split(",")):
        if v:
            m[p:p + n] = 1
        p += n
        v = 1 - v
    if p != h * w:
        raise ValueError(f"mask has {p} pixels, expected {h * w}")
    return m.reshape(h, w)


# ---------- masks files
def load_masks(path):
    with open(path, encoding="utf-8") as fh:
        j = json.load(fh)
    if j.get("format") != MASKS_FORMAT:
        raise ValueError(f"{path}: not a ROI Draw masks file (format = {j.get('format')!r})")
    if j.get("version") != VERSION:
        raise ValueError(f"{path}: masks file version {j.get('version')}, this tool reads version {VERSION}")
    j.setdefault("rater", "unknown")
    return j


def covered(d):
    """A slice counts as covered when the rater drew on it or marked the structure absent."""
    return d.get("status") in ("drawn", "none")


def drawing_mask(d, geom):
    """Cropped display-space mask (h, w) of one drawing."""
    if d["w"] != geom["w"] or d["h"] != geom["h"]:
        raise ValueError(f"{d['tag']} slice {d['z']}: drawing is {d['w']}x{d['h']}, scan is {geom['w']}x{geom['h']}")
    return rle_decode(d["rle"], d["h"], d["w"])


def drawing_to_canonical_slice(m, geom):
    """Cropped display mask → full canonical slice (col axis, row axis)."""
    a, b = in_plane_axes(geom["axis"])
    cs = geom["canonical_shape"]
    full = np.zeros((cs[b], cs[a]), np.uint8)
    r0, r1, c0, c1 = geom["crop"]
    full[r0:r1, c0:c1] = m
    return from_display(full)


def masks_to_volumes(mf, tag):
    """{structure_id: uint8 volume on the scan's original voxel grid}, plus per-structure coverage."""
    geom = mf["scans"][tag]
    cs = tuple(geom["canonical_shape"])
    vols, cov = {}, {}
    for d in mf["drawings"].values():
        if d["tag"] != tag or not covered(d):
            continue
        st = d["structure"]
        v = vols.setdefault(st, np.zeros(cs, np.uint8))
        c = cov.setdefault(st, {"drawn": [], "marked_empty": []})
        m = drawing_mask(d, geom)
        set_slice(v, geom["axis"], d["z"], drawing_to_canonical_slice(m, geom))
        (c["drawn"] if m.any() else c["marked_empty"]).append(d["z"])
    ornt = np.asarray(geom["ornt"])
    out = {st: from_canonical(v, ornt) for st, v in vols.items()}
    for c in cov.values():
        c["drawn"].sort()
        c["marked_empty"].sort()
    return out, cov
