"""Build the synthetic demo shipped with the app: a cartoon rodent brain with a corpus callosum and two hippocampi.

    python tools/make_demo.py            # writes data/demo.json and data/demo_masks_sample.json

The phantom NIfTIs go to demo_build/ (not committed). They are stored in a non-RAS axis order on purpose,
like many scanner exports, so the demo also exercises the orientation handling.
"""
import base64
import datetime
import json
import os
import sys

import nibabel as nib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import export_scans  # noqa: E402
import roidraw_io as io  # noqa: E402

SHAPE = (80, 28, 60)          # RAS order: x (left→right), y (posterior→anterior), z (inferior→superior)
VOX = (0.2, 0.5, 0.2)         # mm


def phantom(seed=7):
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*[(np.arange(n) - (n - 1) / 2) * v for n, v in zip(SHAPE, VOX)], indexing="ij")
    r = np.sqrt((x / 7.0) ** 2 + (y / 6.6) ** 2 + ((z + 0.3) / 4.8) ** 2)
    brain = (r < 1) & (z > -4.2)
    head = (r < 1.06) & (z > -4.5)                                  # brain plus a rim of CSF
    t2 = np.where(head, 0.95, 0.0)
    t2[brain] = 0.42
    fa = np.where(brain, 0.14, 0.0)
    t2[brain & (r > 0.86)] = 0.5                                   # cortex
    lab = np.zeros(SHAPE, np.uint8)

    fis = brain & (np.abs(x) < 0.18) & (z > 1.7)                    # midline fissure
    t2[fis], fa[fis] = 0.8, 0.04
    zc = 1.25 - 0.055 * x ** 2                                      # corpus callosum arch
    cc = brain & (np.abs(z - zc) < 0.32 - 0.02 * np.abs(x)) & (np.abs(x) < 4.6 - 0.25 * np.abs(y)) & (y > -3.6) & (y < 3.1)
    t2[cc], fa[cc], lab[cc] = 0.24, 0.68, 3
    ven = brain & (np.abs(np.abs(x) - 0.85) < 0.32) & (z > 0.25) & (z < zc - 0.3) & (y > -1.6) & (y < 2.2)
    t2[ven], fa[ven] = 0.95, 0.05                                   # lateral ventricles
    th = brain & (((np.abs(x) - 1.3) / 1.25) ** 2 + ((z + 0.9) / 1.0) ** 2 < 1) & (y > -2.4) & (y < 1.6)
    t2[th], fa[th] = 0.36, 0.22                                      # thalamus
    t = np.clip((-0.4 - y) / 5.0, 0, 1)                            # hippocampus sweeps down and out going posterior
    for side, val in ((-1, 1), (1, 2)):                            # x < 0 is the subject's left
        cx, cz = side * (2.1 + 2.2 * t), 0.75 - 2.4 * t
        hip = brain & (((x - cx) / 1.55) ** 2 + ((z - cz) / 0.75) ** 2 < 1) & (y < -0.4) & (y > -5.6)
        t2[hip], fa[hip], lab[hip] = 0.52, 0.2, val

    def blur(a):
        for ax in range(3):
            a = (np.roll(a, 1, ax) + 2 * a + np.roll(a, -1, ax)) / 4
        return a
    bias = 1 + 0.12 * x / 7 - 0.08 * z / 5
    t2 = np.abs(blur(t2) * bias + rng.normal(0, 0.025, SHAPE)).astype(np.float32)
    fa = np.clip(blur(fa) + rng.normal(0, 0.03, SHAPE) * head, 0, 1).astype(np.float32)
    return t2, fa, lab, head.astype(np.uint8)


def save_scanner_order(a, path):
    """Store as axes (L, S, A) instead of RAS, like a typical rodent export."""
    stored = np.ascontiguousarray(a[::-1].transpose(0, 2, 1))
    aff = np.array([[-VOX[0], 0, 0, VOX[0] * (SHAPE[0] - 1) / 2],
                    [0, 0, VOX[1], -VOX[1] * (SHAPE[1] - 1) / 2],
                    [0, VOX[2], 0, -VOX[2] * (SHAPE[2] - 1) / 2],
                    [0, 0, 0, 1]])
    img = nib.Nifti1Image(stored, aff)
    img.header.set_zooms((VOX[0], VOX[2], VOX[1]))
    nib.save(img, path)
    return path


def shift(m, dy, dx):
    out = np.zeros_like(m)
    h, w = m.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = m[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]
    return out


def jitter(m, rng):
    """An imperfect hand drawing: grow or shrink the outline by a pixel and nudge it."""
    if not m.any():
        return m
    nb = [shift(m, *d) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    p = rng.random()
    if p < 0.35:
        m = np.logical_or.reduce(nb + [m])
    elif p < 0.55 and m.sum() > 60:
        m = np.logical_and.reduce(nb + [m])
    return shift(m, int(rng.integers(-1, 2)), 0) if rng.random() < 0.25 else m


def sample_masks(pack, rater="Sample rater", seed=3):
    rng = np.random.default_rng(seed)
    stamp = datetime.datetime(2026, 1, 1).isoformat() + "Z"
    drawings, scans = {}, {}
    for sc in pack["scans"]:
        g = sc["geometry"]
        scans[sc["tag"]] = g
        for s in sc["slices"]:
            lab = np.frombuffer(base64.b64decode(s["labels"]), np.uint8).reshape(sc["h"], sc["w"])
            for st in pack["structures"]:
                m = jitter(np.isin(lab, st["labels"]), rng).astype(np.uint8)
                k = f"{sc['tag']}__{st['id']}__z{s['z']}"
                drawings[k] = {"tag": sc["tag"], "structure": st["id"], "z": s["z"], "w": sc["w"], "h": sc["h"],
                               "rle": io.rle_encode(m), "n_vox": int(m.sum()), "status": "drawn" if m.any() else "none",
                               "saved_at": stamp}
    return {"format": io.MASKS_FORMAT, "version": io.VERSION, "rater": rater, "app": "ROI Draw",
            "exported_at": stamp, "structures": pack["structures"], "scans": scans, "drawings": drawings}


def main():
    build = os.path.join(ROOT, "demo_build")
    os.makedirs(build, exist_ok=True)
    t2, fa, lab, brain = phantom()
    paths = {n: save_scanner_order(a, os.path.join(build, f"phantom_{n}.nii.gz"))
             for n, a in (("T2", t2), ("FA", fa), ("labels", lab), ("brain", brain))}
    scan = export_scans.export_scan("demo_rat", [("T2", paths["T2"], False), ("FA", paths["FA"], False)],
                                    labels=paths["labels"], mask=paths["brain"], label="Demo rat (synthetic)")
    pack = export_scans.build("Demo", [scan])
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    out = os.path.join(ROOT, "data", "demo.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(pack, fh, separators=(",", ":"))
    out2 = os.path.join(ROOT, "data", "demo_masks_sample.json")
    with open(out2, "w", encoding="utf-8") as fh:
        json.dump(sample_masks(pack), fh, separators=(",", ":"))
    print(f"wrote {out} ({os.path.getsize(out) // 1024} KB) and {out2} ({os.path.getsize(out2) // 1024} KB)")


if __name__ == "__main__":
    main()
