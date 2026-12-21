/* ROI Draw: open NIfTI-1 files (.nii / .nii.gz) in the browser.
   Turns a set of files into the same scans-file structure that tools/export_scans.py writes, so masks drawn
   on dropped NIfTIs import back with tools/import_masks.py exactly like masks drawn on an exported scans file.
   Mirrors nibabel: best affine (sform, then qform, then pixdim), io_orientation, scl_slope/inter, and the
   exporter's float32 arithmetic for contrast scaling. Works in browsers and in Node 18+ (for the tests). */
(function (root) {
"use strict";
const MARGIN = 4;
const PLANES = {
  coronal: { axis: 1, top: "S", left: "R", right: "L", order: "anterior → posterior", descending: true },
  axial: { axis: 2, top: "A", left: "R", right: "L", order: "superior → inferior", descending: true },
  sagittal: { axis: 0, top: "S", left: "A", right: "P", order: "left → right", descending: false },
};
const DEFAULT_STRUCTURES = [
  { id: "cc", name: "Corpus callosum", color: "#33d17a", labels: [3, 4] },
  { id: "lh", name: "Left hippocampus", color: "#2f9bff", labels: [1] },
  { id: "rh", name: "Right hippocampus", color: "#ff7a1a", labels: [2] },
];
const F32MAX = 3.4028234663852886e38;
const fr = Math.fround;
const TYPES = { 2: ["Uint8", 1], 4: ["Int16", 2], 8: ["Int32", 4], 16: ["Float32", 4], 64: ["Float64", 8], 256: ["Int8", 1],
  512: ["Uint16", 2], 768: ["Uint32", 4], 1024: ["BigInt64", 8], 1280: ["BigUint64", 8] };

const isNifti = name => /\.nii(\.gz)?$/i.test(name);
const stem = name => name.replace(/\.nii(\.gz)?$/i, "");

async function gunzip(u8) {
  if (u8[0] !== 0x1f || u8[1] !== 0x8b) return u8;
  const s = new Blob([u8]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(s).arrayBuffer());
}

// ---------- header
function parseHeader(u8) {
  if (u8.length < 348) throw new Error("too short to be a NIfTI file");
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let le = true;
  if (dv.getInt32(0, true) !== 348) {
    if (dv.getInt32(0, false) === 348) le = false;
    else if (dv.getInt32(0, true) === 540 || dv.getInt32(0, false) === 540) throw new Error("NIfTI-2 isn't supported; save it as NIfTI-1");
    else throw new Error("not a NIfTI-1 file");
  }
  const magic = String.fromCharCode(u8[344], u8[345], u8[346]);
  if (magic === "ni1") throw new Error("split .hdr/.img files aren't supported; save as a single .nii");
  if (magic !== "n+1") throw new Error("not a NIfTI-1 file (bad magic)");
  const i16 = o => dv.getInt16(o, le), f32 = o => dv.getFloat32(o, le);
  const dim = [...Array(8)].map((_, i) => i16(40 + 2 * i)), pixdim = [...Array(8)].map((_, i) => f32(76 + 4 * i));
  if (dim[0] < 3 || dim[0] > 7) throw new Error("needs a 3D image (found " + dim[0] + " dimensions)");
  const h = { le, dim, pixdim, datatype: i16(70), voxOffset: f32(108), slope: f32(112), inter: f32(116),
    qformCode: i16(252), sformCode: i16(254), quat: [f32(256), f32(260), f32(264)], qoff: [f32(268), f32(272), f32(276)],
    srow: [0, 1, 2].map(r => [0, 1, 2, 3].map(c => f32(280 + 16 * r + 4 * c))) };
  h.shape = [dim[1], dim[2], dim[3]];
  h.extra = 1; for (let i = 4; i <= dim[0]; i++) h.extra *= Math.max(1, dim[i]);
  h.affine = bestAffine(h);
  return h;
}
function bestAffine(h) {
  if (h.sformCode !== 0) return [...h.srow.map(r => r.slice()), [0, 0, 0, 1]];
  if (h.qformCode !== 0) {
    const [b, c, d] = h.quat, a = Math.sqrt(Math.max(0, 1 - (b * b + c * c + d * d)));
    const N = a * a + b * b + c * c + d * d, s = N < 1e-15 ? 0 : 2 / N;
    const X = b * s, Y = c * s, Z = d * s, wX = a * X, wY = a * Y, wZ = a * Z, xX = b * X, xY = b * Y, xZ = b * Z, yY = c * Y, yZ = c * Z, zZ = d * Z;
    const R = s ? [[1 - (yY + zZ), xY - wZ, xZ + wY], [xY + wZ, 1 - (xX + zZ), yZ - wX], [xZ - wY, yZ + wX, 1 - (xX + yY)]] : [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const qfac = h.pixdim[0] === -1 ? -1 : 1, vox = [h.pixdim[1], h.pixdim[2], h.pixdim[3] * qfac];
    return [0, 1, 2].map(r => [R[r][0] * vox[0], R[r][1] * vox[1], R[r][2] * vox[2], h.qoff[r]]).concat([[0, 0, 0, 1]]);
  }
  const z = [-h.pixdim[1], h.pixdim[2], h.pixdim[3]];
  return [0, 1, 2].map(r => [0, 1, 2].map(c => (r === c ? z[r] : 0)).concat(-((h.shape[r] - 1) / 2) * z[r])).concat([[0, 0, 0, 1]]);
}

// ---------- orientation (nibabel.orientations.io_orientation)
const inv3 = m => {
  const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2], A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g, det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;
  return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det], [B / det, (a * i - c * g) / det, -(a * f - c * d) / det], [C / det, -(a * h - b * g) / det, (a * e - b * d) / det]];
};
function ioOrientation(aff) {
  const RZS = [0, 1, 2].map(r => aff[r].slice(0, 3));
  const zooms = [0, 1, 2].map(c => Math.hypot(RZS[0][c], RZS[1][c], RZS[2][c]) || 1);
  let R = RZS.map(row => row.map((v, c) => v / zooms[c]));
  for (let it = 0; it < 100; it++) { // polar decomposition: the orthogonal matrix closest to RS (nibabel uses the SVD)
    const iv = inv3(R); if (!iv) break;
    const nx = R.map((row, r) => row.map((v, c) => 0.5 * (v + iv[c][r])));
    const ch = Math.max(...nx.flat().map((v, k) => Math.abs(v - R.flat()[k]))); R = nx; if (ch < 1e-14) break;
  }
  const ornt = [];
  for (let i = 0; i < 3; i++) {
    const col = [R[0][i], R[1][i], R[2][i]];
    if (col.every(v => Math.abs(v) <= 1e-8)) throw new Error("the header's orientation matrix is degenerate");
    let o = 0; for (let k = 1; k < 3; k++) if (Math.abs(col[k]) > Math.abs(col[o])) o = k;
    ornt.push([o, col[o] < 0 ? -1 : 1]);
    R[o] = [0, 0, 0];
  }
  return ornt;
}

// ---------- data
function readData(u8, h, nvol) {
  const t = TYPES[h.datatype];
  if (!t) throw new Error(h.datatype === 128 ? "RGB24 images aren't supported; save colour images as 4D float" : "unsupported data type " + h.datatype);
  const [kind, size] = t, n3 = h.shape[0] * h.shape[1] * h.shape[2], n = n3 * nvol, off = Math.round(h.voxOffset) || 352;
  if (u8.length < off + n * size) throw new Error("file is shorter than its header says (truncated?)");
  const dv = new DataView(u8.buffer, u8.byteOffset + off, n * size), get = dv["get" + kind].bind(dv), out = new Float32Array(n);
  const scale = Number.isFinite(h.slope) && h.slope !== 0 && !(h.slope === 1 && h.inter === 0), sl = h.slope, ic = Number.isFinite(h.inter) ? h.inter : 0;
  for (let i = 0; i < n; i++) {
    let v = Number(get(i * size, h.le));
    if (scale) v = v * sl + ic;
    out[i] = Number.isNaN(v) ? 0 : v === Infinity ? F32MAX : v === -Infinity ? -F32MAX : v;
  }
  return out;
}
// numpy.percentile (linear) on float32 data, returning float32 as numpy 2 does
function percentile(sorted, p) {
  const n = sorted.length; if (!n) return NaN;
  const idx = (n - 1) * p / 100, lo = Math.floor(idx), hi = Math.min(lo + 1, n - 1), g = idx - lo, a = sorted[lo], b = sorted[hi];
  const d = fr(b - a);
  return g >= 0.5 ? fr(b - fr(d * fr(1 - g))) : fr(a + fr(d * fr(g)));
}
function b64(u8) {
  let s = ""; for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return btoa(s);
}
const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "layer";

/* Build one scan, mirroring export_scans.export_scan.
   items: [{name, h, u8, role: "layer"|"rgb"|"labels"|"mask"}], all with the same shape and affine. */
function buildScan(tag, items, opts = {}) {
  const plane = opts.plane || "coronal", P = PLANES[plane]; if (!P) throw new Error("unknown plane " + plane);
  const layers = items.filter(x => x.role === "layer" || x.role === "rgb");
  if (!layers.length) throw new Error(tag + ": no image to draw on (only labels or masks)");
  const g0 = layers[0].h, shape = g0.shape, aff = g0.affine, ornt = ioOrientation(aff), n3 = shape[0] * shape[1] * shape[2];
  // source strides and, for each canonical axis k, which source axis feeds it and whether it is flipped
  const stride = [1, shape[0], shape[0] * shape[1]], src = [];
  for (let i = 0; i < 3; i++) src[ornt[i][0]] = { i, flip: ornt[i][1] < 0 };
  const cshape = [0, 1, 2].map(k => shape[src[k].i]);
  const ax = P.axis, [ca, cb] = [0, 1, 2].filter(k => k !== ax), A = cshape[ca], B = cshape[cb];
  const index = (c0, c1, c2) => { const c = [c0, c1, c2]; let s = 0; for (let k = 0; k < 3; k++) { const q = src[k]; s += (q.flip ? shape[q.i] - 1 - c[k] : c[k]) * stride[q.i]; } return s; };
  const canonOf = (si, k) => { const q = src[k], v = Math.floor(si / stride[q.i]) % shape[q.i]; return q.flip ? shape[q.i] - 1 - v : v; };

  const imgs = layers.map(x => {
    const rgb = x.role === "rgb", data = readData(x.u8, x.h, rgb ? 3 : 1);
    let perm = [0, 1, 2];
    if (rgb) perm = opts.rgbOrder || [0, 1, 2].map(k => src[k].i); // colour components follow the voxel axes: reorder to R, A, S
    return { name: x.name, rgb, data, perm };
  });
  const labItem = items.find(x => x.role === "labels"), maskItem = items.find(x => x.role === "mask");
  let lab = null;
  if (labItem) {
    lab = readData(labItem.u8, labItem.h, 1);
    let mn = Infinity, mx = -Infinity; for (const v of lab) { if (v < mn) mn = v; if (v > mx) mx = v; }
    if (mn < 0 || mx > 255) throw new Error(labItem.name + ": label values must be 0-255");
  }
  let bm;
  if (maskItem) { const m = readData(maskItem.u8, maskItem.h, 1); bm = new Uint8Array(n3); for (let i = 0; i < n3; i++) bm[i] = m[i] > 0 ? 1 : 0; }
  else {
    const f = imgs[0], ref = new Float32Array(n3);
    for (let i = 0; i < n3; i++) ref[i] = f.rgb ? Math.max(f.data[i], f.data[i + n3], f.data[i + 2 * n3]) : f.data[i];
    const nz = ref.filter(v => v > 0).sort(), thr = nz.length ? fr(0.1 * percentile(nz, 99)) : 0;
    bm = new Uint8Array(n3); for (let i = 0; i < n3; i++) bm[i] = ref[i] > thr ? 1 : 0;
  }
  // slices with brain, and the crop box (display rows = B-1-cb, cols = A-1-ca)
  const has = new Uint8Array(cshape[ax]); let r0 = Infinity, r1 = -Infinity, c0 = Infinity, c1 = -Infinity, any = false;
  for (let si = 0; si < n3; si++) {
    if (!bm[si]) continue; any = true; has[canonOf(si, ax)] = 1;
    const r = B - 1 - canonOf(si, cb), c = A - 1 - canonOf(si, ca);
    if (r < r0) r0 = r; if (r > r1) r1 = r; if (c < c0) c0 = c; if (c > c1) c1 = c;
  }
  if (!any) throw new Error(tag + ": the brain mask is empty");
  r0 = Math.max(r0 - MARGIN, 0); r1 = Math.min(r1 + MARGIN + 1, B); c0 = Math.max(c0 - MARGIN, 0); c1 = Math.min(c1 + MARGIN + 1, A);
  const W = c1 - c0, H = r1 - r0;
  let zs = []; for (let z = 0; z < cshape[ax]; z++) if (has[z]) zs.push(z); if (P.descending) zs.reverse();

  const meta = imgs.map(im => {
    const nch = im.rgb ? 3 : 1, vals = new Float32Array(countOnes(bm) * nch); let p = 0;
    for (let si = 0; si < n3; si++) if (bm[si]) for (let ch = 0; ch < nch; ch++) vals[p++] = im.data[si + ch * n3];
    vals.sort();
    const hi = percentile(vals, 99.5) || vals[vals.length - 1] || 1, lo = Math.min(0, percentile(vals, 0.5));
    return { id: slug(im.name), name: im.name, rgb: im.rgb, lo, hi };
  });
  const ids = meta.map(m => m.id); if (new Set(ids).size !== ids.length) throw new Error(tag + ": layer names must be distinct");

  const slices = zs.map(z => {
    const coords = new Int32Array(W * H);
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
      const cc = [0, 0, 0]; cc[ax] = z; cc[ca] = A - 1 - (c + c0); cc[cb] = B - 1 - (r + r0); coords[r * W + c] = index(cc[0], cc[1], cc[2]);
    }
    const out = { z, layers: {} };
    imgs.forEach((im, li) => {
      const m = meta[li], flo = fr(m.lo), fd = fr(m.hi > m.lo ? m.hi - m.lo : 1), nch = im.rgb ? 3 : 1, u = new Uint8Array(W * H * nch);
      for (let p = 0; p < W * H; p++) for (let ch = 0; ch < nch; ch++) {
        let v = fr(fr(fr(im.data[coords[p] + im.perm[ch] * n3] - flo) / fd) * 255);
        u[p * nch + ch] = v <= 0 ? 0 : v >= 255 ? 255 : Math.trunc(v);
      }
      out.layers[m.id] = b64(u);
    });
    if (lab) { const u = new Uint8Array(W * H); for (let p = 0; p < W * H; p++) u[p] = Math.trunc(lab[coords[p]]); out.labels = b64(u); }
    return out;
  });
  let fp = 0x811c9dc5; for (const s of slices) { const t = s.layers[meta[0].id]; for (let i = 0; i < t.length; i++) { fp ^= t.charCodeAt(i); fp = Math.imul(fp, 16777619); } }
  const zooms = [g0.pixdim[1], g0.pixdim[2], g0.pixdim[3]], cz = [];
  for (let i = 0; i < 3; i++) cz[ornt[i][0]] = zooms[i];
  const voxel_mm = [cz[ca], cz[cb], cz[ax]];
  const geometry = { plane, axis: ax, crop: [r0, r1, c0, c1], w: W, h: H, canonical_shape: cshape, voxel_mm,
    affine: aff.map(r => r.map(v => Math.round(v * 1e8) / 1e8)), shape: shape.slice(), ornt, fingerprint: (fp >>> 0).toString(16) };
  return { tag, label: opts.label || tag, w: W, h: H, voxel_mm, plane, orient: { top: P.top, left: P.left, right: P.right, order: P.order },
    layers: meta.map(m => ({ id: m.id, name: m.name, rgb: m.rgb })), has_labels: !!lab, geometry, slices };
}
function sameScan(a, b) {
  if (!a || !b || JSON.stringify([a.shape, a.crop, a.axis]) !== JSON.stringify([b.shape, b.crop, b.axis])) return false;
  if (!a.affine || a.affine.flat().some((v, i) => Math.abs(v - b.affine.flat()[i]) > 1e-4)) return false;
  return !a.fingerprint || !b.fingerprint || a.fingerprint === b.fingerprint;
}
function countOnes(a) { let n = 0; for (let i = 0; i < a.length; i++) n += a[i]; return n; }

// ---------- turning a pile of dropped files into scans
function roleFor(name, h) {
  const n = stem(name).toLowerCase();
  if (/(^|[^a-z])(brain_?)?mask([^a-z]|$)|brainmask/.test(n)) return "mask";
  if (/label|seg|atlas|parc/.test(n)) return "labels";
  const vols = h.extra;
  if (vols === 3 && /colou?r|rgb|dec|cfa|v1/.test(n)) return "rgb";
  return "layer";
}
function commonPrefix(a) {
  if (!a.length) return ""; let p = a[0];
  for (const s of a) while (!s.startsWith(p)) p = p.slice(0, -1);
  return p;
}
/* files: [{name, bytes: Uint8Array}] → {pack, notes}. Files on the same voxel grid (size and header) become
   one scan; a different grid starts another scan. */
async function filesToPack(files, opts = {}) {
  const notes = [], groups = new Map();
  for (const f of files) {
    try {
      const u8 = await gunzip(f.bytes), h = parseHeader(u8), keyStr = h.shape.join("x") + "|" + h.affine.flat().map(v => v.toFixed(4)).join(",");
      if (!groups.has(keyStr)) groups.set(keyStr, []);
      groups.get(keyStr).push({ name: stem(f.name), h, u8, role: roleFor(f.name, h) });
    } catch (e) { notes.push(f.name + ": " + e.message); }
  }
  const sizes = {};
  for (const [k, g] of groups) { const s = k.split("|")[0]; (sizes[s] = sizes[s] || []).push(g); }
  for (const s in sizes) if (sizes[s].length > 1) notes.push("Some files are the same size but have different header orientations (" + sizes[s].map(g => g[0].name).join(" vs ") + "), so they open as separate scans.");
  const scans = [], used = new Set(opts.existingTags || []);
  for (const g of groups.values()) {
    g.sort((a, b) => a.name.localeCompare(b.name));
    const pre = commonPrefix(g.map(x => x.name)).replace(/[_\-. ]+$/, "");
    let tag = pre.length >= 2 ? pre : g.find(x => x.role === "layer" || x.role === "rgb")?.name || g[0].name;
    for (const role of ["labels", "mask"]) { const xs = g.filter(x => x.role === role); if (xs.length > 1) { notes.push(tag + ": more than one " + role + " file; using " + xs[0].name + ", showing the others as images."); xs.slice(1).forEach(x => x.role = "layer"); } }
    for (const x of g) { if (x.role === "layer" || x.role === "rgb") { const nm = x.name.length > pre.length && pre.length >= 2 ? x.name.slice(pre.length).replace(/^[_\-. ]+/, "") : x.name; x.name = nm || x.name; } }
    try {
      const sc = buildScan(tag, g, opts), known = opts.known || {};
      let t = tag, k = 2; while (used.has(t) || (known[t] && !sameScan(known[t], sc.geometry))) t = tag + "_" + k++;
      if (t !== tag) notes.push("A different scan called " + tag + " was opened before, so this one is called " + t + ".");
      used.add(t); sc.tag = t; if (sc.label === tag) sc.label = t; tag = t;
      const lab = g.find(x => x.role === "labels"), msk = g.find(x => x.role === "mask");
      notes.push(tag + ": " + sc.layers.map(l => l.name).join(", ") + (lab ? "; outline from " + lab.name : "") + (msk ? "; brain mask " + msk.name : "") + ".");
      scans.push(sc);
    } catch (e) { notes.push(e.message.startsWith(tag) ? e.message : tag + ": " + e.message); }
  }
  if (!scans.length) return { pack: null, notes };
  const pack = { format: "roi-draw-scans", version: 2, name: opts.name || scans.map(s => s.tag).join(", "),
    created: new Date().toISOString().slice(0, 10), structures: opts.structures || DEFAULT_STRUCTURES, scans };
  return { pack, notes };
}

const api = { sameScan, isNifti, gunzip, parseHeader, ioOrientation, readData, percentile, buildScan, filesToPack, roleFor, PLANES, DEFAULT_STRUCTURES };
root.RoiNifti = api;
if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
