"""The browser's NIfTI reader (nifti.js) must produce the same scans as tools/export_scans.py.

Writes awkward NIfTI cases (odd orientations, int16 with scaling, a qform-only oblique header, big-endian float64,
4D colour, NaNs, automatic brain mask, all three planes, and a pile of named files for the file-role guessing),
exports them with Python, then runs tests/nifti_parity.js under Node and compares geometry and every pixel.

    python tests/test_nifti_parity.py               # needs node on PATH
    python tests/test_nifti_parity.py --generate D  # only write the cases to folder D (run the Node side yourself)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import nibabel as nib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import export_scans  # noqa: E402

SHAPE = (24, 18, 20)


def volumes(rng):
    x, y, z = np.meshgrid(*[np.linspace(-1, 1, n) for n in SHAPE], indexing="ij")
    r = np.sqrt(x ** 2 / 0.8 + y ** 2 / 0.7 + z ** 2 / 0.75)
    brain = (r < 0.9).astype(np.uint8)
    img = (100 + 40 * np.cos(3 * x) * np.sin(2 * z) + rng.normal(0, 8, SHAPE)) * (0.2 + brain)
    lab = np.zeros(SHAPE, np.uint8)
    lab[(np.abs(z - 0.25) < 0.12) & (np.abs(x) < 0.5) & brain.astype(bool)] = 3
    lab[(np.abs(x + 0.4) < 0.15) & (np.abs(z) < 0.15) & brain.astype(bool)] = 1
    lab[(np.abs(x - 0.4) < 0.15) & (np.abs(z) < 0.15) & brain.astype(bool)] = 2
    rgb = np.abs(np.stack([np.cos(2 * x), np.sin(3 * y), x * z], -1) * brain[..., None]).astype(np.float32)
    return img.astype(np.float32), lab, brain, rgb


def random_affine(rng, zooms=(0.2, 0.3, 0.5)):
    perm = rng.permutation(3)
    a = np.eye(4)
    a[:3, :3] = np.eye(3)[:, perm] * rng.choice([-1, 1], 3) * np.array(zooms)[perm]
    a[:3, 3] = rng.normal(0, 5, 3)
    return a


def save(img, path):
    nib.save(img, path)
    return path


def generate(d):
    rng = np.random.default_rng(5)
    img, lab, brain, rgb = volumes(rng)
    cases = []

    def case(name, tag, layers, labels=None, mask=None, plane="coronal", files=None, expect_tag=None):
        exp = export_scans.export_scan(tag, [(n, p, c) for n, p, c in layers], labels, mask, plane)
        ep = os.path.join(d, name + "_expected.json")
        json.dump(exp, open(ep, "w"))
        c = {"name": name, "plane": plane, "expected": os.path.relpath(ep, d)}
        if files:
            c.update(mode="files", files=[os.path.relpath(f, d) for f in files], expect_tag=expect_tag)
        else:
            items = [{"file": os.path.relpath(p, d), "name": n, "role": "rgb" if rgbf else "layer"} for n, p, rgbf in layers]
            if labels:
                items.append({"file": os.path.relpath(labels, d), "name": "labels", "role": "labels"})
            if mask:
                items.append({"file": os.path.relpath(mask, d), "name": "mask", "role": "mask"})
            c.update(mode="items", tag=tag, items=items)
        cases.append(c)

    p = lambda n: os.path.join(d, n)  # noqa: E731
    # A: plain RAS float32, gzipped
    aff = np.diag([0.2, 0.2, 0.5, 1.0])
    case("A_ras_float32_gz", "a", [("img", save(nib.Nifti1Image(img, aff), p("a_img.nii.gz")), False)],
         save(nib.Nifti1Image(lab, aff), p("a_lab.nii.gz")), save(nib.Nifti1Image(brain, aff), p("a_mask.nii.gz")))
    # B: permuted / flipped axes, stored as scaled int16, uncompressed, every plane
    aff = random_affine(rng)
    i16 = nib.Nifti1Image(img * 3.7, aff)
    i16.set_data_dtype(np.int16)
    bi = save(i16, p("b_img.nii"))
    bl, bm = save(nib.Nifti1Image(lab, aff), p("b_lab.nii")), save(nib.Nifti1Image(brain, aff), p("b_mask.nii"))
    for plane in ("coronal", "axial", "sagittal"):
        case("B_perm_int16_scaled_" + plane, "b", [("img", bi, False)], bl, bm, plane)
    # C: qform only, rotated 12 degrees off-axis
    t = np.deg2rad(12)
    R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    aff = np.eye(4)
    aff[:3, :3] = R @ np.diag([0.25, 0.25, 0.6])
    aff[:3, 3] = [3, -2, 1]
    def qonly(a):
        im = nib.Nifti1Image(a, None)
        im.set_qform(aff, code=1)
        im.set_sform(None, code=0)
        return im
    case("C_qform_oblique", "c", [("img", save(qonly(img), p("c_img.nii.gz")), False)],
         save(qonly(lab), p("c_lab.nii.gz")), save(qonly(brain), p("c_mask.nii.gz")))
    # D: big-endian float64
    aff = random_affine(rng)
    hdr = nib.Nifti1Header(endianness=">")
    case("D_bigendian_float64", "d", [("img", save(nib.Nifti1Image(img.astype(">f8"), aff, hdr), p("d_img.nii.gz")), False)],
         save(nib.Nifti1Image(lab, aff), p("d_lab.nii.gz")), save(nib.Nifti1Image(brain, aff), p("d_mask.nii.gz")))
    # E: 4D colour layer on a permuted grid
    aff = random_affine(rng)
    case("E_rgb_4d", "e", [("img", save(nib.Nifti1Image(img, aff), p("e_img.nii.gz")), False),
                           ("colour", save(nib.Nifti1Image(rgb, aff), p("e_rgb.nii.gz")), True)],
         save(nib.Nifti1Image(lab, aff), p("e_lab.nii.gz")), save(nib.Nifti1Image(brain, aff), p("e_mask.nii.gz")))
    # F: NaNs, no mask (automatic threshold), plus a uint8 layer
    aff = random_affine(rng)
    nan = img.copy()
    nan[2:5, 3:6, 4:7] = np.nan
    case("F_nan_automask", "f", [("img", save(nib.Nifti1Image(nan, aff), p("f_img.nii.gz")), False),
                                 ("u8", save(nib.Nifti1Image(np.clip(img, 0, 255).astype(np.uint8), aff), p("f_u8.nii.gz")), False)])
    # G: a pile of named files; the app has to work out tag, layer order, colour, labels and mask by itself
    aff = random_affine(rng)
    g = {n: p(f"rat7_{n}.nii.gz") for n in ("b0", "FA", "colorFA", "labels", "brainmask")}
    save(nib.Nifti1Image(img, aff), g["b0"])
    save(nib.Nifti1Image(np.clip(img / 300, 0, 1).astype(np.float32), aff), g["FA"])
    save(nib.Nifti1Image(rgb, aff), g["colorFA"])
    save(nib.Nifti1Image(lab, aff), g["labels"])
    save(nib.Nifti1Image(brain, aff), g["brainmask"])
    case("G_named_files", "rat7", [("b0", g["b0"], False), ("colorFA", g["colorFA"], True), ("FA", g["FA"], False)],
         g["labels"], g["brainmask"], files=list(g.values()), expect_tag="rat7")
    json.dump(cases, open(os.path.join(d, "cases.json"), "w"), indent=1)
    return os.path.join(d, "cases.json")


def test_nifti_parity():
    node = shutil.which("node")
    if not node:
        print("node not found; skipping the browser-reader parity test")
        return
    with tempfile.TemporaryDirectory() as d:
        cases = generate(d)
        out = subprocess.run([node, os.path.join(ROOT, "tests", "nifti_parity.js"), cases], capture_output=True, text=True, check=True)
        results = json.loads(out.stdout)
    for r in results:
        print(f"  {r['name']:<34} {'ok' if r['ok'] else 'FAIL'}  pixels {r.get('pixels')}, differing {r.get('pixel_diffs')}"
              + ("" if r["ok"] else "  " + "; ".join(r["problems"])))
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--generate":
        os.makedirs(sys.argv[2], exist_ok=True)
        print(generate(sys.argv[2]))
    else:
        test_nifti_parity()
        print("all tests passed")
