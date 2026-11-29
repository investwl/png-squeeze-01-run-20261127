// Per-row filter selection measured with the real compressor, using a bounded dictionary context.
import { filterRow } from './png.mjs';
import { deflateSync } from 'node:zlib';

export function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) { const v = row[i]; s += v < 128 ? v : v - 256; }
  return s;
}

/** Shannon entropy of a filtered row's byte histogram, in bits (lower = more compressible). */
export function rowEntropy(row) {
  const freq = new Uint32Array(256);
  for (let i = 0; i < row.length; i++) freq[row[i]]++;
  let e = 0;
  const n = row.length;
  for (let i = 0; i < 256; i++) {
    if (freq[i] === 0) continue;
    const p = freq[i] / n;
    e -= p * Math.log2(p);
  }
  return e;
}

export function filterFixed(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = new Uint8Array(stride);
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    let type;
    if (typeof choice === 'number') type = choice;
    else {
      let best = Infinity;
      type = 0;
      const useEntropy = choice === 'entropy';
      for (let t = 0; t < 5; t++) {
        filterRow(t, cur, prev, bpp, trial);
        const c = useEntropy ? rowEntropy(trial) : signedSum(trial);
        if (c < best) { best = c; type = t; }
      }
    }
    raw[at] = type;
    filterRow(type, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
  }
  return raw;
}

/**
 * Per-row greedy filter choice measured by zlib on [dictionary | filter byte | row].
 * `dictRows` rows of already-chosen output are the dictionary. Deterministic.
 */
export function filterGreedy(samples, width, height, bpp, dictRows = 4, level = 6) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const dictLen = dictRows * (stride + 1);
  let dict = new Uint8Array(0);
  const trial = new Uint8Array(stride + 1);
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    let bestT = 0, bestSize = Infinity;
    for (let t = 0; t < 5; t++) {
      trial[0] = t;
      filterRow(t, cur, prev, bpp, trial.subarray(1));
      const size = deflateSync(trial, { level, dictionary: dict }).length;
      if (size < bestSize) { bestSize = size; bestT = t; }
    }
    const at = y * (stride + 1);
    raw[at] = bestT;
    filterRow(bestT, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
    // slide dictionary
    if (dict.length < dictLen) {
      const nd = new Uint8Array(Math.min(dictLen, dict.length + stride + 1));
      nd.set(dict, 0);
      nd.set(raw.subarray(at, at + stride + 1), dict.length);
      dict = nd;
    } else {
      dict.copyWithin(0, stride + 1);
      dict.set(raw.subarray(at, at + stride + 1), dictLen - (stride + 1));
    }
  }
  return raw;
}
