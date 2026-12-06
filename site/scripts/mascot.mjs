// Build the site's illustration assets from the generated mascot.
//
//   bun run assets            (or: node scripts/mascot.mjs)
//
// The image model renders on a studio-white background, because that is what the
// prompt asks for and because a flat white ground keeps the character itself
// clean. The site is dark, so the ground has to go. Three steps, in order:
//
//   1. flood-fill the background from the border. A brightness threshold alone
//      also punches holes in the eye highlights, which are white and sealed
//      inside the artwork, so the fill has to be connectivity-based.
//   2. feather the cut edge by luminance. Whiskers anti-alias into the ground;
//      left alone they keep a bright rim against a dark page.
//   3. pad to a square. Starlight's hero box is 400x400, so a portrait crop
//      would cut the ears off.
//
// Requires `sharp`, which is already a dev dependency of this package.
import sharp from 'sharp';

const SRC = 'src/assets/mascot-source.png';
const OUT = 'src/assets/mascot.png';
const SQUARE = 'src/assets/mascot-square.png';

// Brightness above which a grey pixel may be ground. 150 rather than 230,
// because the model paints a soft grey shadow (measured 196-200) under the
// character: at 200 the shadow survived as a grey slab that showed once the
// white around it became transparent. The cream belly is warm (#ebc87a, a
// channel spread of 113) so it fails the neutrality test below and is kept
// regardless of brightness.
const BACKGROUND_LUMINANCE = 150;
// How far from grey a pixel may be and still count as ground. 62 is chosen
// against measurements: the character's cream belly is #f5cc79 (spread 124) and
// its muzzle #ebc87a (spread 113), both far above this; the drop shadow the
// model paints is around #cebe9f (spread 47), below it. Anything between those
// two bands is fur edge, and belongs to the drawing.
const GROUND_SPREAD = 62;

const { data, info } = await sharp(SRC).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
const { width: W, height: H } = info;

const isGround = (offset) => {
  const r = data[offset], g = data[offset + 1], b = data[offset + 2];
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  return max >= BACKGROUND_LUMINANCE && max - min <= GROUND_SPREAD;
};

// 4-connected flood fill, seeded from every border pixel that is ground. Any
// white sealed inside the character (an eye highlight, a chip label) is
// unreachable and therefore kept.
const ground = new Uint8Array(W * H);
const pending = [];
const seed = (x, y) => {
  const p = y * W + x;
  if (ground[p] || !isGround(p * 4)) return;
  ground[p] = 1;
  pending.push(p);
};
for (let x = 0; x < W; x++) { seed(x, 0); seed(x, H - 1); }
for (let y = 0; y < H; y++) { seed(0, y); seed(W - 1, y); }
while (pending.length) {
  const p = pending.pop();
  const x = p % W;
  const y = (p - x) / W;
  if (x > 0) seed(x - 1, y);
  if (x < W - 1) seed(x + 1, y);
  if (y > 0) seed(x, y - 1);
  if (y < H - 1) seed(x, y + 1);
}

let cleared = 0;
for (let p = 0; p < W * H; p++) {
  if (!ground[p]) continue;
  data[p * 4 + 3] = 0;
  cleared++;
}

// Feather: a kept pixel adjacent to ground loses alpha in proportion to how
// bright it is, so thin strokes fade out instead of keeping a hard white rim.
for (let y = 0; y < H; y++) {
  for (let x = 0; x < W; x++) {
    const p = y * W + x;
    if (ground[p]) continue;
    const touchesGround =
      (x > 0 && ground[p - 1]) ||
      (x < W - 1 && ground[p + 1]) ||
      (y > 0 && ground[p - W]) ||
      (y < H - 1 && ground[p + W]);
    if (!touchesGround) continue;
    const i = p * 4;
    const max = Math.max(data[i], data[i + 1], data[i + 2]);
    const min = Math.min(data[i], data[i + 1], data[i + 2]);
    if (max - min > 40) continue; // a coloured edge belongs to the character
    data[i + 3] = Math.round(data[i + 3] * Math.max(0, Math.min(1, (230 - max) / 80)));
  }
}

// Palette-quantised PNG: the illustration is flat colour, so a 256-colour
// palette is visually identical and roughly a third of the bytes of full RGBA
// (measured: 664 KB -> 209 KB at the same pixel dimensions).
const cut = await sharp(data, { raw: { width: W, height: H, channels: 4 } })
  .trim({ threshold: 1 })
  .png({ compressionLevel: 9, palette: true, quality: 92, effort: 10 })
  .toBuffer();

await sharp(cut).toFile(OUT);

const meta = await sharp(cut).metadata();
const side = Math.max(meta.width, meta.height);
await sharp(cut)
  .extend({
    top: Math.round((side - meta.height) / 2),
    bottom: Math.round((side - meta.height) / 2),
    left: Math.round((side - meta.width) / 2),
    right: Math.round((side - meta.width) / 2),
    background: { r: 0, g: 0, b: 0, alpha: 0 },
  })
  .png({ compressionLevel: 9, palette: true, quality: 92, effort: 10 })
  .toFile(SQUARE);

console.log(`cleared ${(100 * cleared / (W * H)).toFixed(1)}% of the frame`);
console.log(`${OUT} ${meta.width}x${meta.height}, ${SQUARE} ${side}x${side}`);
