# ROI Draw

**Hand-draw regions of interest on MRI slices in the browser, then send your masks back as one small file.**
No install, no account, no server: everything stays in the rater's browser until they download it.

**[Open the app →](https://longjohnsilvers707.github.io/Rat/)**

![ROI Draw: drawing the left hippocampus with a second rater's outline and live Dice](docs/screenshot.png)

Built for manual segmentation of small structures (corpus callosum, hippocampus) on rodent diffusion MRI,
but it works with any NIfTI image and any set of structures.

## What it does

- **Paint, erase and fill** structures slice by slice, with undo, brush sizes and keyboard shortcuts.
- **Several image layers per scan** (b0, FA, colour FA, T2, …), switchable with keys 1–9.
- **Reference outline** from an atlas or earlier segmentation, which you can show, hide or start from.
- **One file to share.** *Download my masks* saves a small `.json` file (tens of KB) with every drawing,
  tagged with the rater's name. Email it, Slack it, done.
- **Compare raters.** Open someone else's masks file to see their outline in yellow, with Dice agreement
  for the slice and the whole scan.
- **Exact round trip.** Masks go back to NIfTI on the scan's original voxel grid and affine, whatever the
  orientation (tested on random axis orders and flips in all three planes).

## How a study runs

**1. Package the scans** (whoever owns the data). This needs Python with `numpy` and `nibabel`.

```bash
pip install -r tools/requirements.txt
# one scan
python tools/export_scans.py --image rat01_T2.nii.gz --labels rat01_atlas.nii.gz -o rat01_scans.json
# several scans, layers and your own structures
python tools/export_scans.py examples/config.json -o study_scans.json
```

**2. Send raters the link and the scans file.** They open the app, enter their name, choose
**Open file…** (or drop files on the page; scans and masks files can be opened together), draw, and press **Download my masks**.
The scans file never leaves their computer.

**3. Collect the masks.**

```bash
# NIfTI label images per rater, on each scan's original grid
python tools/import_masks.py masks_JS_2026-12-21.json masks_AB_2026-12-22.json -o manual_masks
# inter-rater agreement (Dice per scan and structure, over slices both raters covered)
python tools/dice.py masks_JS_2026-12-21.json masks_AB_2026-12-22.json --csv agreement.csv
```

To preload an existing segmentation (yours, or an atlas) as a rater that others can compare with or start from:

```bash
python tools/masks_from_labels.py study_scans.json --labels rat01=rat01_manual.nii.gz --rater "J. Smith" -o masks_jsmith.json
```

## Links you can send

| URL | Opens |
|---|---|
| `…/Rat/` | the default scans in [`data/defaults.json`](data/defaults.json) |
| `…/Rat/?rater=JS` | skips the name prompt |
| `…/Rat/?scans=URL&masks=URL` | scans and masks files hosted elsewhere (the host must allow cross-origin requests) |
| `…/Rat/?scan=rat01&structure=cc&slice=14` | a particular scan, structure and slice |

## Structures and labels

Structures come from the scans file. The default set matches the original project:

| id | structure | reference label values |
|---|---|---|
| `cc` | Corpus callosum | 3, 4 |
| `lh` | Left hippocampus | 1 |
| `rh` | Right hippocampus | 2 |

Define your own in the config (`"structures": [{"id": "str", "name": "Striatum", "color": "#c678dd", "labels": [7]}]`)
or with `--structure id:Name:#colour:labels` on the command line. `import_masks.py` writes label *k* for the
*k*-th structure and saves the mapping in `labels.json`.

## Orientation

Slices are shown in radiological convention (the subject's right on the image left), superior up for coronal
and sagittal views and anterior up for axial views. That relies on the NIfTI header. If your scanner writes
headers in a human convention for an animal lying prone, check the orientation letters on screen against the
anatomy before you draw.

## Files

```
index.html                   the whole app: one static page, no build step
data/defaults.json           which scans and masks files load by default
data/demo.json               a synthetic demo scan (cartoon rodent brain)
tools/export_scans.py        NIfTI → scans file
tools/import_masks.py        masks files → NIfTI label images
tools/dice.py                inter-rater Dice
tools/masks_from_labels.py   label image → masks file
tools/make_demo.py           rebuilds the demo data
tests/test_roundtrip.py      NIfTI → app → NIfTI round trip in every orientation and plane
```

## Hosting your own copy

Fork the repo, then **Settings → Pages → Deploy from a branch → `main` / root**. To ship your own default
scans, put the scans file in `data/` and list it in `data/defaults.json`. Anything in a public repository is
public, so only do that with data you're allowed to share.

To run it locally: `python -m http.server` in the repo folder, then open http://localhost:8000.

## Privacy

The page makes no network requests except to load its own files and Google Fonts. Drawings are kept in the
browser's local storage and opened scans in IndexedDB; *Close* (×) on a scans file removes it.

## License

MIT, see [LICENSE](LICENSE).
