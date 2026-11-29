// Optimal-parsing deflate (zopfli-like) in plain JS, Node built-ins only.
// - LZ77 longest-match search with hash chains
// - dynamic-programming parse over a sampled set of match lengths per position
// - length-limited Huffman via package-merge
// - dynamic blocks, optional fixed boundaries
// Deterministic: no clock, no randomness.

const MAX_MATCH = 258;
const MIN_MATCH = 3;
const WINDOW = 32768;
const WINDOW_MASK = WINDOW - 1;
const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const MAX_CHAIN = 2048;
const NICE_LENGTH = 258;

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

const LEN_CODE = new Uint8Array(259);
for (let c = 0; c < 29; c++) {
  const end = c === 28 ? 259 : LEN_BASE[c + 1];
  for (let l = LEN_BASE[c]; l < end && l <= 258; l++) LEN_CODE[l] = c;
}
const DIST_CODE = new Uint8Array(WINDOW + 1);
for (let c = 0; c < 30; c++) {
  const end = c === 29 ? WINDOW + 1 : DIST_BASE[c + 1];
  for (let d = DIST_BASE[c]; d < end && d <= WINDOW; d++) DIST_CODE[d] = c;
}

// ---------- Huffman ----------
export function huffmanLengths(freqs, maxBits) {
  const n = freqs.length;
  const lengths = new Uint8Array(n);
  let used = 0;
  for (let i = 0; i < n; i++) if (freqs[i] > 0) used++;
  if (used === 0) return lengths;
  if (used === 1) {
    for (let i = 0; i < n; i++) if (freqs[i] > 0) { lengths[i] = 1; break; }
    return lengths;
  }
  const leaves = [];
  for (let i = 0; i < n; i++) if (freqs[i] > 0) leaves.push([freqs[i], i]);
  leaves.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const m = leaves.length;
  let cur = leaves.map(([w, s]) => ({ w, sym: s, left: null, right: null }));
  let lists = [cur];
  for (let level = 1; level < maxBits; level++) {
    const prev = lists[lists.length - 1];
    const packaged = [];
    for (let i = 0; i + 1 < prev.length; i += 2) {
      packaged.push({ w: prev[i].w + prev[i + 1].w, sym: -1, left: prev[i], right: prev[i + 1] });
    }
    const merged = [];
    let a = 0, b = 0;
    while (a < leaves.length || b < packaged.length) {
      if (b >= packaged.length || (a < leaves.length && leaves[a][0] <= packaged[b].w)) {
        merged.push({ w: leaves[a][0], sym: leaves[a][1], left: null, right: null });
        a++;
      } else { merged.push(packaged[b]); b++; }
    }
    lists.push(merged);
  }
  const last = lists[maxBits - 1];
  const take = 2 * used - 2;
  const stack = [];
  for (let i = 0; i < take && i < last.length; i++) stack.push(last[i]);
  while (stack.length) {
    const node = stack.pop();
    if (node.sym >= 0) lengths[node.sym]++;
    else { if (node.left) stack.push(node.left); if (node.right) stack.push(node.right); }
  }
  for (let i = 0; i < n; i++) if (freqs[i] > 0 && lengths[i] === 0) lengths[i] = 1;
  return lengths;
}

/** Canonical codes, bit-reversed for LSB-first writing. */
export function huffmanCodes(lengths) {
  const maxBits = 15;
  const blCount = new Uint16Array(maxBits + 1);
  for (let i = 0; i < lengths.length; i++) if (lengths[i]) blCount[lengths[i]]++;
  const nextCode = new Uint16Array(maxBits + 1);
  let code = 0;
  for (let bits = 1; bits <= maxBits; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Uint16Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) {
    const len = lengths[i];
    if (len) {
      let c = nextCode[len]++;
      let r = 0;
      for (let k = 0; k < len; k++) { r = (r << 1) | (c & 1); c >>>= 1; }
      codes[i] = r;
    }
  }
  return codes;
}

class BitWriter {
  constructor(capacity) {
    this.buf = new Uint8Array(capacity || 1 << 16);
    this.pos = 0;
    this.bitBuf = 0;
    this.bitCnt = 0;
  }
  ensure(n) {
    if (this.pos + n <= this.buf.length) return;
    let cap = this.buf.length * 2;
    while (cap < this.pos + n) cap *= 2;
    const nb = new Uint8Array(cap);
    nb.set(this.buf.subarray(0, this.pos));
    this.buf = nb;
  }
  writeBits(value, n) {
    this.bitBuf |= (value & ((1 << n) - 1)) << this.bitCnt;
    this.bitCnt += n;
    while (this.bitCnt >= 8) {
      this.ensure(1);
      this.buf[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf >>>= 8;
      this.bitCnt -= 8;
    }
  }
  writeHuff(code, len) { if (len) this.writeBits(code, len); }
  align() { if (this.bitCnt > 0) { this.ensure(1); this.buf[this.pos++] = this.bitBuf & 0xff; this.bitBuf = 0; this.bitCnt = 0; } }
  bytes() { return this.buf.subarray(0, this.pos); }
}

const HASH = (data, p) => (((data[p] << 16) | (data[p + 1] << 8) | data[p + 2]) * 2654435761) >>> (32 - HASH_BITS);

/** Longest match at p (>=3). Returns {len, dist} of the longest, smallest distance. */
function longestMatch(data, p, end, head, prev) {
  const maxLen = Math.min(MAX_MATCH, end - p);
  if (maxLen < MIN_MATCH) return { len: 0, dist: 0 };
  const h = HASH(data, p);
  let cand = head[h];
  let bestLen = 0, bestDist = 0;
  let chain = MAX_CHAIN;
  const limit = p - WINDOW;
  while (cand >= 0 && cand > limit && chain-- > 0) {
    if (data[cand + bestLen] === data[p + bestLen]) {
      let l = 0;
      while (l < maxLen && data[cand + l] === data[p + l]) l++;
      if (l > bestLen) { bestLen = l; bestDist = p - cand; if (l >= NICE_LENGTH || l === maxLen) break; }
    }
    cand = prev[cand & WINDOW_MASK];
  }
  return bestLen >= MIN_MATCH ? { len: bestLen, dist: bestDist } : { len: 0, dist: 0 };
}

function insertHash(data, p, end, head, prev) {
  if (p + 2 >= end) return;
  const h = HASH(data, p);
  prev[p & WINDOW_MASK] = head[h];
  head[h] = p;
}

/** All match lengths worth trying at p: 3..L capped to a sampled ladder. */
function matchLadder(len) {
  const out = [];
  if (len < MIN_MATCH) return out;
  // every length for short matches, then progressively coarser
  const step = len <= 32 ? 1 : len <= 64 ? 2 : len <= 128 ? 4 : 8;
  for (let l = MIN_MATCH; l <= len; l += step) out.push(l);
  if (out[out.length - 1] !== len) out.push(len);
  return out;
}

/**
 * Per position: the longest match found at each distance-code tier (30 tiers), so the parser can
 * trade a longer match for a cheaper distance. Flat Uint16Array, n * 30 entries.
 */
const TIERS = 10;
// distance code -> tier (coarse, by distance magnitude)
const TIER_OF = new Uint8Array(30);
for (let c = 0; c < 30; c++) TIER_OF[c] = c < 4 ? c : c < 8 ? 4 : c < 12 ? 5 : c < 16 ? 6 : c < 20 ? 7 : c < 24 ? 8 : 9;
const TIER_COST_DIST = [1, 2, 3, 4, 5, 9, 17, 65, 257, 4097];
function matchTable(data, start, end, head, prev) {
  const n = end - start;
  const bestLen = new Uint16Array(n * TIERS);
  const bestDst = new Uint16Array(n * TIERS);
  const seedFrom = Math.max(0, start - WINDOW);
  for (let i = seedFrom; i < start; i++) insertHash(data, i, end, head, prev);
  for (let p = start; p < end; p++) {
    const i = p - start;
    const maxLen = Math.min(MAX_MATCH, end - p);
    if (maxLen >= MIN_MATCH) {
      const h = HASH(data, p);
      let cand = head[h];
      let chain = MAX_CHAIN;
      const limit = p - WINDOW;
      let best = 0;
      const base = i * TIERS;
      while (cand >= 0 && cand > limit && chain-- > 0) {
        if (data[cand + best] === data[p + best]) {
          let l = 0;
          while (l < maxLen && data[cand + l] === data[p + l]) l++;
          if (l > best) {
            const d = p - cand;
            const t = TIER_OF[DIST_CODE[d]];
            if (l > bestLen[base + t]) { bestLen[base + t] = l; bestDst[base + t] = d; }
            best = l;
            if (l >= NICE_LENGTH || l === maxLen) break;
          }
        }
        cand = prev[cand & WINDOW_MASK];
      }
    }
    insertHash(data, p, end, head, prev);
  }
  return { bestLen, bestDst };
}

function optimalParse(data, start, end, mt, litCost, distCost, lenExtra) {
  const n = end - start;
  const cost = new Float64Array(n + 1).fill(Infinity);
  const fromLen = new Uint16Array(n + 1);
  const fromDist = new Uint16Array(n + 1);
  const fromType = new Uint8Array(n + 1);
  cost[0] = 0;
  const { bestLen, bestDst } = mt;
  for (let i = 0; i < n; i++) {
    const c = cost[i];
    if (c === Infinity) continue;
    const p = start + i;
    const litC = c + litCost[data[p]];
    if (litC < cost[i + 1]) { cost[i + 1] = litC; fromType[i + 1] = 0; }
    const base = i * TIERS;
    const maxL = Math.min(MAX_MATCH, n - i);
    for (let t = 0; t < TIERS; t++) {
      const L = bestLen[base + t];
      if (L === 0) continue;
      const d = bestDst[base + t];
      const dc = c + distCost[DIST_CODE[bestDst[base + t]]];
      const top = Math.min(L, maxL);
      const step = top <= 64 ? 1 : top <= 160 ? 2 : 4;
      for (let l = MIN_MATCH; l <= top; l += step) {
        const lc = LEN_CODE[l];
        const mc = dc + lenExtra[lc];
        const j = i + l;
        if (mc < cost[j]) { cost[j] = mc; fromType[j] = 1; fromLen[j] = l; fromDist[j] = d; }
      }
      if (top >= MIN_MATCH && (top - MIN_MATCH) % step !== 0) {
        const lc = LEN_CODE[top];
        const mc = dc + lenExtra[lc];
        const j = i + top;
        if (mc < cost[j]) { cost[j] = mc; fromType[j] = 1; fromLen[j] = top; fromDist[j] = d; }
      }
    }
  }
  const toks = [];
  let i = n;
  while (i > 0) {
    if (fromType[i] === 0) { toks.push({ lit: data[start + i - 1] }); i -= 1; }
    else { toks.push({ len: fromLen[i], dist: fromDist[i] }); i -= fromLen[i]; }
  }
  toks.reverse();
  return toks;
}

function tokenFreqs(toks) {
  const ll = new Uint32Array(286);
  const dd = new Uint32Array(30);
  for (const t of toks) {
    if (t.len === undefined) ll[t.lit]++;
    else { ll[257 + LEN_CODE[t.len]]++; dd[DIST_CODE[t.dist]]++; }
  }
  ll[256] = 1;
  return { ll, dd };
}

function costsOf(lengths, fallback) {
  const c = new Float64Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) c[i] = lengths[i] > 0 ? lengths[i] : fallback;
  return c;
}

function fixedCosts() {
  const litCost = new Float64Array(286);
  for (let i = 0; i < 144; i++) litCost[i] = 8;
  for (let i = 144; i < 256; i++) litCost[i] = 9;
  for (let i = 256; i < 280; i++) litCost[i] = 7;
  for (let i = 280; i < 286; i++) litCost[i] = 8;
  const distCost = new Float64Array(30).fill(5);
  const lenCostExtra = new Float64Array(29);
  for (let i = 0; i < 29; i++) lenCostExtra[i] = LEN_EXTRA[i];
  return { litCost, distCost, lenCostExtra };
}

function writeDynamicBlock(bw, toks, llLen, ddLen, final) {
  bw.writeBits(final ? 1 : 0, 1);
  bw.writeBits(2, 2);
  const hlit = 286, hdist = 30;
  bw.writeBits(hlit - 257, 5);
  bw.writeBits(hdist - 1, 5);
  const all = new Uint8Array(316);
  all.set(llLen, 0);
  all.set(ddLen, 286);
  const rle = [];
  let i = 0;
  while (i < all.length) {
    const v = all[i];
    let run = 1;
    while (i + run < all.length && all[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const k = Math.min(r, 138); rle.push([18, k - 11, 7]); r -= k; }
      if (r >= 3) { rle.push([17, r - 3, 3]); r = 0; }
      while (r-- > 0) rle.push([0, 0, 0]);
    } else {
      rle.push([v, 0, 0]);
      let r = run - 1;
      while (r >= 3) { const k = Math.min(r, 6); rle.push([16, k - 3, 2]); r -= k; }
      while (r-- > 0) rle.push([v, 0, 0]);
    }
    i += run;
  }
  const clFreq = new Uint32Array(19);
  for (const [sym] of rle) clFreq[sym]++;
  const clLen = huffmanLengths(clFreq, 7);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  bw.writeBits(hclen - 4, 4);
  for (let k = 0; k < hclen; k++) bw.writeBits(clLen[CL_ORDER[k]], 3);
  const clCode = huffmanCodes(clLen);
  for (const [sym, extra, nbits] of rle) {
    bw.writeHuff(clCode[sym], clLen[sym]);
    if (nbits) bw.writeBits(extra, nbits);
  }
  const llCode = huffmanCodes(llLen);
  const ddCode = huffmanCodes(ddLen);
  for (const t of toks) {
    if (t.len === undefined) bw.writeHuff(llCode[t.lit], llLen[t.lit]);
    else {
      const lc = LEN_CODE[t.len];
      bw.writeHuff(llCode[257 + lc], llLen[257 + lc]);
      if (LEN_EXTRA[lc]) bw.writeBits(t.len - LEN_BASE[lc], LEN_EXTRA[lc]);
      const dc = DIST_CODE[t.dist];
      bw.writeHuff(ddCode[dc], ddLen[dc]);
      if (DIST_EXTRA[dc]) bw.writeBits(t.dist - DIST_BASE[dc], DIST_EXTRA[dc]);
    }
  }
  bw.writeHuff(llCode[256], llLen[256]);
}

/**
 * Deflate `data` with optimal parsing. opts: { iterations, boundaries }.
 */
export function deflate(data, opts = {}) {
  const iterations = opts.iterations ?? 3;
  const boundaries = opts.boundaries ?? [0, data.length];
  const nBlocks = boundaries.length - 1;
  const blocks = [];
  for (let b = 0; b < nBlocks; b++) {
    blocks.push({ start: boundaries[b], end: boundaries[b + 1], toks: null, llLen: null, ddLen: null });
  }
  const fixed = fixedCosts();
  for (let b = 0; b < nBlocks; b++) {
    const blk = blocks[b];
    const head = new Int32Array(HASH_SIZE).fill(-1);
    const prev = new Int32Array(WINDOW).fill(-1);
    blk.mt = matchTable(data, blk.start, blk.end, head, prev);
  }
  for (let it = 0; it < iterations; it++) {
    for (let b = 0; b < nBlocks; b++) {
      const blk = blocks[b];
      let litCost, distCost;
      if (it === 0) { litCost = fixed.litCost; distCost = fixed.distCost; }
      else { litCost = costsOf(blk.llLen, 15); distCost = costsOf(blk.ddLen, 15); }
      blk.toks = optimalParse(data, blk.start, blk.end, blk.mt, litCost, distCost, fixed.lenCostExtra);
      const f = tokenFreqs(blk.toks);
      blk.llLen = huffmanLengths(f.ll, 15);
      blk.ddLen = huffmanLengths(f.dd, 15);
    }
  }
  const bw = new BitWriter(Math.max(1024, Math.floor(data.length / 2)));
  for (let b = 0; b < nBlocks; b++) {
    const blk = blocks[b];
    writeDynamicBlock(bw, blk.toks, blk.llLen, blk.ddLen, b === nBlocks - 1);
  }
  bw.align();
  return bw.bytes().slice();
}

export function zlibDeflate(data, opts) {
  const body = deflate(data, opts);
  const out = new Uint8Array(body.length + 6);
  out[0] = 0x78; out[1] = 0xda;
  out.set(body, 2);
  let a = 1, b = 0;
  for (let i = 0; i < data.length;) {
    const end = Math.min(data.length, i + 5552);
    for (; i < end; i++) { a += data[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  const ad = ((b << 16) | a) >>> 0;
  out[out.length - 4] = (ad >>> 24) & 0xff;
  out[out.length - 3] = (ad >>> 16) & 0xff;
  out[out.length - 2] = (ad >>> 8) & 0xff;
  out[out.length - 1] = ad & 0xff;
  return out;
}
