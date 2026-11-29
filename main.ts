// png-squeeze-01 entry: rewrite each screenshot as the smallest PNG that decodes exactly.
// Node built-ins only, deterministic, no clock reads.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync } from 'node:zlib';
import { decodePng, ihdrOf, pngOf } from './png.mjs';
import { filterFixed } from './filters.mjs';
import { zlibDeflate } from './deflate.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const BPP = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function wordsOf(rgba) {
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(at.buffer, at.byteOffset, at.length >>> 2);
}

function analyse(rgba) {
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  let opaque = true, grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) { if (counts.size === 256) many = true; else counts.set(c, 1); }
      else counts.set(c, k + 1);
    }
  }
  const colours = many ? null : [...counts.keys()].map((c) => {
    const b = new Uint8Array(Uint32Array.of(c).buffer);
    return { rgba: [b[0], b[1], b[2], b[3]], word: c, count: counts.get(c) };
  });
  return { opaque, grey, colours };
}

function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v; else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = BPP[ct];
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
  }
  return out;
}

const lum = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];

function paletteForm(rgba, colours, order) {
  const sorted = [...colours].sort((x, y) => {
    const ta = x.rgba[3] === 255 ? 1 : 0, tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'count') return y.count - x.count;
    return lum(x) - lum(y);
  });
  const index = new Map(), plte = new Uint8Array(sorted.length * 3);
  let trnsLen = 0;
  sorted.forEach((c, k) => {
    index.set(c.word, k);
    plte[k * 3] = c.rgba[0]; plte[k * 3 + 1] = c.rgba[1]; plte[k * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) trnsLen = k + 1;
  });
  const trns = trnsLen === 0 ? null : Uint8Array.from(sorted.slice(0, trnsLen), (c) => c.rgba[3]);
  const u32 = wordsOf(rgba), indices = new Uint8Array(u32.length);
  for (let i = 0; i < u32.length; i++) indices[i] = index.get(u32[i]);
  return { colourType: 3, bpp: 1, samples: indices, plte, trns };
}

function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    forms.push({ name: 'pal-count', ...paletteForm(rgba, colours, 'count') });
    forms.push({ name: 'pal-lum', ...paletteForm(rgba, colours, 'lum') });
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct, trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  forms.push({ name: 'ct' + ct, colourType: ct, bpp: BPP[ct], samples: samplesOf(rgba, ct), plte: null, trns });
  return forms;
}

function chunkBytes(form) {
  return (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
}

function pngOfForm(width, height, form, idat) {
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

/** zlib settings to try per candidate. */
const ZLIB_OPTS = [
  { level: 9, memLevel: 8, strategy: 0 },
  { level: 9, memLevel: 8, strategy: 1 },
  { level: 9, memLevel: 9, strategy: 0 },
];

function squeeze(rgba, width, height) {
  const cands = [];
  for (const form of formsOf(rgba)) {
    const extra = chunkBytes(form);
    const choices = form.colourType === 3 ? [0, 1] : [0, 1, 2, 4, 'minsum', 'entropy'];
    for (const choice of choices) {
      const raw = filterFixed(form.samples, width, height, form.bpp, choice);
      let bestZ = null;
      for (const o of ZLIB_OPTS) {
        const z = deflateSync(raw, o);
        if (bestZ === null || z.length < bestZ.length) bestZ = z;
      }
      cands.push({ form, extra, raw, z: bestZ, bytes: bestZ.length + extra });
    }
  }
  cands.sort((a, b) => a.bytes - b.bytes);
  let best = cands[0];
  // Spend the optimal parser (1 iteration is its sweet spot) on the single most promising
  // candidate whose filtered stream is small enough to parse cheaply, and keep it only if it
  // is actually smaller. The bound keeps total wall time well inside the set budget.
  const target = cands.find((c) => c.raw.length <= 1400000);
  if (target) {
    const opt = zlibDeflate(target.raw, { iterations: 1 });
    const total = opt.length + target.extra;
    if (total < best.bytes) best = { ...target, bytes: total, z: opt };
  }
  return pngOfForm(width, height, best.form, new Uint8Array(best.z));
}

try {
  for (const id of readdirSync(I).sort()) {
    const image = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
    if (!image.ok) throw new Error(`${id}/image.png: ${image.why}`);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'image.png'), squeeze(image.rgba, image.width, image.height));
  }
} catch (e) {
  console.error(String(e && e.stack ? e.stack : e));
}
process.exit(0);
