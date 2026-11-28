// PNG squeezer: re-encodes each 1280x720 RGBA screenshot as the smallest lossless
// PNG I can manage, inside the checker's format (bit depth 8, no interlace, only
// IHDR / PLTE / tRNS / IDAT / IEND, one zlib stream).
//
// How it works, per image:
//   1. Decode the input PNG to raw RGBA (own decoder below).
//   2. Pick the cheapest exact representation: a palette when the picture uses at
//      most 256 distinct colours (several palette orderings are tried, since the
//      order decides how well the index stream filters), grey / grey+alpha when
//      every pixel is grey, RGB / RGBA otherwise, and a tRNS key instead of an
//      alpha channel when the only non-opaque pixels are one fully transparent
//      colour that no opaque pixel uses.
//   3. Pick filters per row: every fixed filter, the minimum-absolute-sum rule,
//      a fewest-distinct-byte-pairs rule, and a brute-force pass that compresses
//      each row under all five filters against the previous 32 KiB and keeps the
//      smallest. Candidates are weighed with zlib level 6; the best two forms
//      get the brute-force pass.
//   4. Compress the winning filtered stream several ways and keep the smallest:
//      zlib level 9 (a few memLevel / strategy settings), plus the same stream
//      split into blocks with a sync flush every 90 and every 45 rows, which lets
//      each block pick fresh Huffman tables for the region it covers.
// Everything is a fixed function of the input bytes: no clock, no environment,
// no randomness, so two runs write identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, createDeflate, deflateSync, inflateSync } from 'node:zlib';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];
const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

// ---- CRC-32 (PNG's polynomial) ----
const CRC_TABLE = (() => {
  const table = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c;
  }
  return table;
})();
function crc32(bytes, start = 0, end = bytes.length) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

// ---- Decoding: PNG (types 0/2/3/4/6, depth 8) -> RGBA ----
function decodePng(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8, width = 0, height = 0, colourType = 0, palette = null, trns = null;
  const idat = [];
  while (at < bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const d = new DataView(data.buffer, data.byteOffset, 13);
      width = d.getUint32(0); height = d.getUint32(4); colourType = data[9];
    } else if (type === 'PLTE') palette = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
  }
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat));
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride, p = o - stride;
    if (ft === 0) {
      samples.set(raw.subarray(src, src + stride), o);
      continue;
    }
    for (let i = 0; i < stride; i++) {
      const a = i >= bpp ? samples[o + i - bpp] : 0;
      const b = y > 0 ? samples[p + i] : 0;
      const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
      const pred = ft === 1 ? a : ft === 2 ? b : ft === 3 ? (a + b) >> 1 : paethPredictor(a, b, c);
      samples[o + i] = raw[src + i] + pred;
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s]; rgba[d + 1] = samples[s + 1]; rgba[d + 2] = samples[s + 2]; rgba[d + 3] = 255;
    }
  } else if (colourType === 0) {
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g; rgba[d + 3] = 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s]; rgba[d + 3] = samples[s + 1];
    }
  } else {
    const lut = new Uint8Array((palette.length / 3) * 4);
    for (let e = 0; e < palette.length / 3; e++) {
      lut[e * 4] = palette[e * 3];
      lut[e * 4 + 1] = palette[e * 3 + 1];
      lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      rgba[d] = lut[e * 4]; rgba[d + 1] = lut[e * 4 + 1]; rgba[d + 2] = lut[e * 4 + 2]; rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { width, height, rgba };
}

// ---- The five PNG row filters ----
function filterRowInto(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) { out.set(cur); return; }
  if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
    return;
  }
  if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev ? prev[i] : 0);
    return;
  }
  if (type === 3) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev ? prev[i] : 0)) >> 1);
    return;
  }
  for (let i = 0; i < n; i++) {
    const a = i >= bpp ? cur[i - bpp] : 0;
    const b = prev ? prev[i] : 0;
    const c = prev && i >= bpp ? prev[i - bpp] : 0;
    out[i] = cur[i] - paethPredictor(a, b, c);
  }
}

// Cost of a filtered row read as signed bytes, summed by magnitude.
function absSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) { const v = row[i]; s += v < 128 ? v : 256 - v; }
  return s;
}

// Cost of a filtered row as the count of distinct neighbouring byte pairs.
const pairSeen = new Uint32Array(65536);
let pairStamp = 0;
function pairsCost(row) {
  pairStamp++;
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const p = (row[i - 1] << 8) | row[i];
    if (pairSeen[p] !== pairStamp) { pairSeen[p] = pairStamp; n++; }
  }
  return n;
}

// ---- What the picture holds ----
function analyse(rgba) {
  const n = rgba.length >>> 2;
  let opaque = true, grey = true;
  const counts = new Map();
  let tooMany = false;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!tooMany) {
      const c = words[i], k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) tooMany = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  // On a little-endian machine a word's bytes are [r, g, b, a].
  const colours = tooMany ? null : [...counts.keys()].map((c) => {
    const b = new Uint8Array(Uint32Array.of(c).buffer);
    return { r: b[0], g: b[1], b: b[2], a: b[3], word: c, count: counts.get(c) };
  });
  return { opaque, grey, colours };
}

// The one fully transparent colour the picture may key by tRNS: every pixel is
// opaque or exactly that colour at alpha 0, and no opaque pixel shares it.
function transparentKey(rgba, grey) {
  const valueAt = (d) => (grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2]);
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = valueAt(d);
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] === 255 && valueAt(d) === key) return null;
  }
  return key;
}

const luminance = (c) => 299 * c.r + 587 * c.g + 114 * c.b;
function colourDistance2(x, y) {
  const dr = x.r - y.r, dg = x.g - y.g, db = x.b - y.b;
  return dr * dr * 3 + dg * dg * 4 + db * db * 2;
}

// Palette orderings. Transparent entries always come first (so tRNS stays
// short); the rest are ordered by count, by luminance, by a greedy walk that
// keeps neighbouring palette entries close in colour, by first appearance, or
// by a greedy walk that follows the colours most often sitting side by side.
function orderPalette(colours, mode) {
  const transparentFirst = (x, y) => {
    const ta = x.a === 255 ? 1 : 0, tb = y.a === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.a !== y.a) return x.a - y.a;
    return 0;
  };
  if (mode === 'greedy') {
    const trans = colours.filter((c) => c.a !== 255).sort((x, y) => x.a - y.a || luminance(x) - luminance(y));
    const op = colours.filter((c) => c.a === 255).sort((x, y) => y.count - x.count);
    const out = [...trans];
    const used = new Set(trans.map((c) => c.word));
    let cur = op[0];
    out.push(cur);
    used.add(cur.word);
    while (out.length < colours.length) {
      let best = null, bestD = Infinity;
      for (const c of op) {
        if (used.has(c.word)) continue;
        const d = colourDistance2(c, cur);
        if (d < bestD) { bestD = d; best = c; }
      }
      if (!best) break;
      out.push(best); used.add(best.word); cur = best;
    }
    return out;
  }
  return [...colours].sort((x, y) => {
    const t = transparentFirst(x, y);
    if (t !== 0) return t;
    if (mode === 'luminance') return luminance(x) - luminance(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
}

function adjacencyOrder(rgba, width, colours) {
  const pos = new Map(colours.map((c, i) => [c.word, i]));
  const n = colours.length;
  const adj = new Int32Array(n * n);
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, rgba.length >>> 2);
  const height = (rgba.length >>> 2) / width;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x + 1 < width; x++) {
      const a = pos.get(words[y * width + x]), b = pos.get(words[y * width + x + 1]);
      if (a !== b) { adj[a * n + b]++; adj[b * n + a]++; }
    }
  }
  const trans = colours.filter((c) => c.a !== 255).sort((x, y) => x.a - y.a || luminance(x) - luminance(y));
  const op = colours.filter((c) => c.a === 255);
  const out = [...trans];
  const used = new Uint8Array(n);
  for (const c of trans) used[pos.get(c.word)] = 1;
  let cur = op.slice().sort((x, y) => y.count - x.count)[0];
  out.push(cur);
  used[pos.get(cur.word)] = 1;
  while (out.length < n) {
    const ci = pos.get(cur.word);
    let best = null, bestAdj = -1, bestD = Infinity;
    for (const c of op) {
      const j = pos.get(c.word);
      if (used[j]) continue;
      const a = adj[ci * n + j], d = colourDistance2(c, cur);
      if (a > bestAdj || (a === bestAdj && d < bestD)) { bestAdj = a; bestD = d; best = c; }
    }
    if (!best) break;
    out.push(best); used[pos.get(best.word)] = 1; cur = best;
  }
  return out;
}

function paletteForm(rgba, colours, mode, width) {
  const entries = mode === 'first'
    ? [...colours]
    : mode === 'adjacency'
      ? adjacencyOrder(rgba, width, colours)
      : orderPalette(colours, mode);
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r; plte[i * 3 + 1] = c.g; plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(words[i]);
  return { colourType: 3, bpp: 1, samples: indices, plte, trns };
}

function channelForm(rgba, grey, opaque) {
  const key = opaque ? null : transparentKey(rgba, grey);
  let colourType, trns = null;
  if (grey) {
    colourType = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    colourType = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const ch = CHANNELS[colourType];
  const n = rgba.length >>> 2;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (colourType === 0) out[s] = rgba[d];
    else if (colourType === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else if (colourType === 2) { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
    else out.set(rgba.subarray(d, d + 4), s);
  }
  return { colourType, bpp: ch, samples: out, plte: null, trns };
}

// ---- Filtering a whole image under one rule ----
function filterData(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = [0, 1, 2, 3, 4].map(() => new Uint8Array(stride));
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRowInto(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    if (choice === 'brute') {
      // Each filter is weighed by really compressing the row after the 32 KiB
      // already written, and the smallest is kept for that row.
      const before = raw.subarray(Math.max(0, at - 32768), at);
      let type = 0, best = Infinity;
      for (let t = 0; t < 5; t++) {
        filterRowInto(t, cur, prev, bpp, trial[t]);
        const oneRow = new Uint8Array(stride + 1);
        oneRow[0] = t;
        oneRow.set(trial[t], 1);
        const opts = before.length === 0
          ? { level: 4, memLevel: 9 }
          : { level: 4, memLevel: 9, dictionary: before };
        const len = deflateSync(oneRow, opts).length;
        if (len < best) { best = len; type = t; }
      }
      raw[at] = type;
      raw.set(trial[type], at + 1);
      continue;
    }
    let type = 0, best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRowInto(t, cur, prev, bpp, trial[t]);
      const cost = choice === 'minsum' ? absSum(trial[t]) : pairsCost(trial[t]);
      if (cost < best) { best = cost; type = t; }
    }
    raw[at] = type;
    raw.set(trial[type], at + 1);
  }
  return raw;
}

// ---- Writing a PNG file ----
function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}
function pngOfForm(width, height, form, idat) {
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  let size = 8;
  for (const [, d] of chunks) size += 12 + d.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = 8;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    for (let i = 0; i < 4; i++) out[at + 4 + i] = type.charCodeAt(i);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

// ---- Compression: one zlib stream, or the same stream cut into blocks ----
// A sync flush ends the current deflate block, so the next block may pick fresh
// Huffman tables for the region it covers; the dictionary carries across.
function segmentedDeflate(raw, totalRows, blockRows, rowLen, opts) {
  return new Promise((resolve, reject) => {
    const stream = createDeflate(opts);
    const parts = [];
    stream.on('data', (c) => parts.push(c));
    stream.on('error', reject);
    stream.on('end', () => resolve(Buffer.concat(parts)));
    let i = 0;
    const step = () => {
      if (i >= totalRows) { stream.end(); return; }
      const end = Math.min(totalRows, i + blockRows);
      stream.write(raw.subarray(i * rowLen, end * rowLen), () => {
        if (end >= totalRows) { i = end; step(); return; }
        stream.flush(constants.Z_SYNC_FLUSH, () => { i = end; step(); });
      });
    };
    step();
  });
}

const SCREEN = { level: 6, memLevel: 8 };
function extraBytes(form) {
  return (form.plte !== null ? 12 + form.plte.length : 0) + (form.trns !== null ? 12 + form.trns.length : 0);
}

async function encodeImage(rgba, width, height) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    for (const mode of ['count', 'luminance', 'greedy', 'first', 'adjacency']) {
      forms.push(paletteForm(rgba, colours, mode, width));
    }
  }
  const channel = channelForm(rgba, grey, opaque);
  if (colours === null || grey) forms.push(channel);

  // Screen every form under every cheap filter rule at level 6.
  const perForm = [];
  for (const form of forms) {
    let best = null;
    for (const rule of [0, 1, 2, 3, 4, 'minsum', 'pairs']) {
      const raw = filterData(form.samples, width, height, form.bpp, rule);
      const bytes = deflateSync(raw, SCREEN).length + extraBytes(form);
      if (best === null || bytes < best.bytes) best = { raw, bytes, form };
    }
    perForm.push(best);
  }
  perForm.sort((a, b) => a.bytes - b.bytes);
  let best = perForm[0];
  // Brute-force filters on the two most promising forms.
  for (const candidate of perForm.slice(0, 2)) {
    const raw = filterData(candidate.form.samples, width, height, candidate.form.bpp, 'brute');
    const bytes = deflateSync(raw, SCREEN).length + extraBytes(candidate.form);
    if (bytes < best.bytes) best = { raw, bytes, form: candidate.form };
  }

  // Final compression: several single-shot settings, plus segmented streams.
  const rowLen = width * best.form.bpp + 1;
  const tries = [];
  for (const opts of [
    { level: 9, memLevel: 9 },
    { level: 9, memLevel: 9, strategy: constants.Z_FILTERED },
    { level: 9, memLevel: 8 },
  ]) tries.push(deflateSync(best.raw, opts));
  const segOpts = { level: 9, memLevel: 8, strategy: constants.Z_FILTERED };
  tries.push(await segmentedDeflate(best.raw, height, 90, rowLen, segOpts));
  tries.push(await segmentedDeflate(best.raw, height, 45, rowLen, segOpts));
  let stream = tries[0];
  for (const t of tries) if (t.length < stream.length) stream = t;
  return pngOfForm(width, height, best.form, stream);
}

async function main() {
  for (const id of readdirSync(INPUT).sort()) {
    const image = decodePng(new Uint8Array(readFileSync(join(INPUT, id, 'image.png'))));
    const png = await encodeImage(image.rgba, image.width, image.height);
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'image.png'), png);
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
