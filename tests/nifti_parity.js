// Node side of tests/test_nifti_parity.py: build each case with nifti.js and compare with the Python exporter's output.
// usage: node tests/nifti_parity.js <cases.json>
const fs = require("fs"), path = require("path");
const N = require(path.join(__dirname, "..", "nifti.js"));
const dec = s => Buffer.from(s, "base64");

(async () => {
  const cases = JSON.parse(fs.readFileSync(process.argv[2], "utf8")), results = [], base = path.dirname(path.resolve(process.argv[2])), P = f => path.resolve(base, f);
  for (const c of cases) {
    const r = { name: c.name, ok: true, problems: [] };
    const bad = m => { r.ok = false; r.problems.push(m); };
    try {
      let got;
      if (c.mode === "files") {
        const files = c.files.map(f => ({ name: path.basename(f), bytes: new Uint8Array(fs.readFileSync(P(f))) }));
        const { pack, notes } = await N.filesToPack(files, { plane: c.plane });
        r.notes = notes;
        if (!pack) { bad("no scans built: " + notes.join(" | ")); results.push(r); continue; }
        r.tags = pack.scans.map(s => s.tag);
        r.layer_names = pack.scans.map(s => s.layers.map(l => l.name));
        got = pack.scans[0];
      } else {
        const items = [];
        for (const it of c.items) {
          const u8 = await N.gunzip(new Uint8Array(fs.readFileSync(P(it.file))));
          items.push({ name: it.name, role: it.role, u8, h: N.parseHeader(u8) });
        }
        got = N.buildScan(c.tag, items, { plane: c.plane });
      }
      const exp = JSON.parse(fs.readFileSync(P(c.expected), "utf8"));
      for (const k of ["w", "h", "plane", "has_labels"]) if (JSON.stringify(got[k]) !== JSON.stringify(exp[k])) bad(k + ": " + JSON.stringify(got[k]) + " vs " + JSON.stringify(exp[k]));
      const g = got.geometry, e = exp.geometry;
      for (const k of ["axis", "crop", "w", "h", "canonical_shape", "shape", "ornt"]) if (JSON.stringify(g[k]) !== JSON.stringify(e[k])) bad("geometry." + k + ": " + JSON.stringify(g[k]) + " vs " + JSON.stringify(e[k]));
      if (g.voxel_mm.some((v, i) => Math.abs(v - e.voxel_mm[i]) > 1e-6)) bad("voxel_mm " + g.voxel_mm + " vs " + e.voxel_mm);
      if (g.affine.flat().some((v, i) => Math.abs(v - e.affine.flat()[i]) > 1e-5)) bad("affine differs");
      if (JSON.stringify(got.layers.map(l => [l.id, l.rgb])) !== JSON.stringify(exp.layers.map(l => [l.id, l.rgb]))) bad("layers " + JSON.stringify(got.layers) + " vs " + JSON.stringify(exp.layers));
      const zg = got.slices.map(s => s.z), ze = exp.slices.map(s => s.z);
      if (JSON.stringify(zg) !== JSON.stringify(ze)) bad("slices " + zg + " vs " + ze);
      let px = 0, diff = 0, maxd = 0, labdiff = 0;
      got.slices.forEach((s, i) => {
        const es = exp.slices[i]; if (!es) return;
        for (const id in es.layers) {
          if (!s.layers[id]) { bad("missing layer " + id); continue; }
          const a = dec(s.layers[id]), b = dec(es.layers[id]);
          if (a.length !== b.length) { bad("layer " + id + " size"); continue; }
          for (let j = 0; j < a.length; j++) { px++; const d = Math.abs(a[j] - b[j]); if (d) { diff++; if (d > maxd) maxd = d; } }
        }
        if (es.labels) { const a = dec(s.labels || ""), b = dec(es.labels); for (let j = 0; j < b.length; j++) if (a[j] !== b[j]) labdiff++; }
      });
      r.pixels = px; r.pixel_diffs = diff; r.max_diff = maxd; r.label_diffs = labdiff;
      if (maxd > 1) bad("pixel values differ by up to " + maxd);
      if (diff > px * 1e-3) bad(diff + " of " + px + " pixels differ");
      if (labdiff) bad(labdiff + " label pixels differ");
      if (c.expect_tag && got.tag !== c.expect_tag) bad("tag " + got.tag + " vs " + c.expect_tag);
    } catch (e) { bad("error: " + (e.stack || e)); }
    results.push(r);
  }
  process.stdout.write(JSON.stringify(results));
})();
