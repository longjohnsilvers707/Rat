"""Round trip: NIfTI → scans file → drawings → NIfTI must give back the same voxels, in any orientation and plane.

    python tests/test_roundtrip.py        (or: python -m pytest tests)
"""
import base64
import os
import sys
import tempfile

import nibabel as nib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import dice  # noqa: E402
import export_scans  # noqa: E402
import import_masks  # noqa: E402
import roidraw_io as io  # noqa: E402


def exact_masks(pack, rater):
    drawings, scans = {}, {}
    for sc in pack["scans"]:
        scans[sc["tag"]] = sc["geometry"]
        for s in sc["slices"]:
            lab = np.frombuffer(base64.b64decode(s["labels"]), np.uint8).reshape(sc["h"], sc["w"])
            for st in pack["structures"]:
                m = np.isin(lab, st["labels"]).astype(np.uint8)
                drawings[f"{sc['tag']}__{st['id']}__z{s['z']}"] = {
                    "tag": sc["tag"], "structure": st["id"], "z": s["z"], "w": sc["w"], "h": sc["h"],
                    "rle": io.rle_encode(m), "n_vox": int(m.sum()), "status": "drawn" if m.any() else "none",
                    "saved_at": "2026-01-01T00:00:00Z"}
    return {"format": io.MASKS_FORMAT, "version": io.VERSION, "rater": rater, "structures": pack["structures"],
            "scans": scans, "drawings": drawings}


def test_rle():
    rng = np.random.default_rng(0)
    for _ in range(50):
        m = (rng.random((7, 9)) < rng.random()).astype(np.uint8)
        assert np.array_equal(io.rle_decode(io.rle_encode(m), 7, 9), m)
    assert io.rle_encode(np.zeros((2, 2))) == "4"
    assert io.rle_encode(np.ones((2, 2))) == "0,4"


def test_roundtrip_all_orientations_and_planes():
    rng = np.random.default_rng(1)
    shape = (23, 17, 19)
    lab = np.zeros(shape, np.uint8)
    lab[5:12, 4:9, 6:14] = 1
    lab[13:18, 8:13, 3:9] = 2
    lab[8:15, 10:12, 9:15] = 3
    img_arr = (rng.random(shape) * 100 + 50).astype(np.float32)
    brain = np.zeros(shape, np.uint8)
    brain[2:21, 2:15, 2:17] = 1
    structs = [{"id": "a", "name": "A", "color": "#ff0000", "labels": [1]},
               {"id": "b", "name": "B", "color": "#00ff00", "labels": [2]},
               {"id": "c", "name": "C", "color": "#0000ff", "labels": [3]}]
    with tempfile.TemporaryDirectory() as tmp:
        for trial in range(6):
            perm = rng.permutation(3)
            R = np.eye(3)[:, perm] * rng.choice([-1, 1], 3) * np.array([0.2, 0.3, 0.5])[perm]
            aff = np.eye(4)
            aff[:3, :3] = R
            aff[:3, 3] = rng.normal(0, 5, 3)
            p = {}
            for n, a in (("img", img_arr), ("lab", lab), ("brain", brain)):
                p[n] = os.path.join(tmp, f"{n}{trial}.nii.gz")
                nib.save(nib.Nifti1Image(a, aff), p[n])
            for plane in io.PLANES:
                sc = export_scans.export_scan(f"s{trial}{plane}", [("img", p["img"], False)], p["lab"], p["brain"], plane)
                pack = export_scans.build("t", [sc], structs)
                mf = exact_masks(pack, "r")
                vols, cov = io.masks_to_volumes(mf, sc["tag"])
                for k, st in enumerate(structs, 1):
                    got = vols[st["id"]]
                    assert got.shape == shape
                    assert np.array_equal(got > 0, (lab == k) & (brain_slices(brain, aff, plane))), (trial, plane, st["id"])
                # import_masks writes the same thing on the original grid with the original affine
                import json
                mpath = os.path.join(tmp, "m.json")
                json.dump(mf, open(mpath, "w"))
                out = os.path.join(tmp, f"out{trial}{plane}")
                import_masks.main([mpath, "-o", out])
                res = nib.load(os.path.join(out, "r", f"{sc['tag']}_labels.nii.gz"))
                assert np.allclose(res.affine, aff, atol=1e-6)
                assert np.array_equal(np.asarray(res.dataobj), np.where(brain_slices(brain, aff, plane), lab, 0))
                rows = dice.compare(mf, dict(mf, rater="r2"))
                assert rows and all(r["dice"] == 1.0 for r in rows), rows


def brain_slices(brain, aff, plane):
    """Voxels on slices the exporter keeps (slices along the plane's axis that contain brain)."""
    ornt = io.orientation(aff)
    can = io.to_canonical(brain, ornt) > 0
    ax = io.PLANES[plane]["axis"]
    keep = np.zeros_like(can)
    for i in range(can.shape[ax]):
        if io.get_slice(can, ax, i).any():
            io.set_slice(keep, ax, i, True)
    return io.from_canonical(keep, ornt)


if __name__ == "__main__":
    test_rle()
    test_roundtrip_all_orientations_and_planes()
    print("all tests passed")
