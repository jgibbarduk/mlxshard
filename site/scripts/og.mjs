// Render public/og.png — the 1200x630 social card.
//
//   bun run assets:og
//
// Composed here rather than in the page because a crawler fetches it directly,
// and because sharp (already a dev dependency) can take the cut-out mascot and
// put it beside the same type the landing page uses.
import sharp from 'sharp';

const WIDTH = 1200;
const HEIGHT = 630;

const mascot = await sharp('src/assets/mascot.png').resize({ height: 468 }).toBuffer();
const mascotMeta = await sharp(mascot).metadata();

// The palette is src/styles/tokens.css, repeated here because sharp cannot read
// CSS custom properties and this file must stay dependency-free.
const layout = Buffer.from(`
<svg xmlns="http://www.w3.org/2000/svg" width="${WIDTH}" height="${HEIGHT}">
  <defs>
    <radialGradient id="warm" cx="0.15" cy="0.05" r="0.95">
      <stop offset="0" stop-color="#3a2a12"/>
      <stop offset="1" stop-color="#0e1116"/>
    </radialGradient>
    <radialGradient id="cool" cx="0.98" cy="0.9" r="0.55">
      <stop offset="0" stop-color="#0d2b45"/>
      <stop offset="1" stop-color="#0e1116" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="${WIDTH}" height="${HEIGHT}" fill="url(#warm)"/>
  <rect width="${WIDTH}" height="${HEIGHT}" fill="url(#cool)"/>
  <g font-family="Inter, -apple-system, sans-serif">
    <text x="80" y="148" font-size="76" font-weight="680" fill="#f5e9d6" letter-spacing="-3">shardly</text>
    <text x="82" y="216" font-size="31" font-weight="520" fill="#f5b544">One MLX model on your Mac,</text>
    <text x="82" y="259" font-size="31" font-weight="520" fill="#f5b544">or across two.</text>
    <text x="82" y="331" font-size="21" fill="#9aa7b5">Pull it. Prove it serves. Point your agent at it.</text>
    <g font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="19">
      <text x="82" y="420" fill="#71808f">$</text>
      <text x="104" y="420" fill="#cfd8e2">uv tool install mlxshard</text>
      <text x="82" y="458" fill="#71808f">$</text>
      <text x="104" y="458" fill="#cfd8e2">shardly use Qwen3-Coder-30B</text>
      <text x="82" y="500" fill="#f5b544"># gates passed · 24k context · OpenAI-compatible</text>
    </g>
    <text x="82" y="576" font-size="18" fill="#71808f">Apple Silicon · MLX · MIT</text>
  </g>
</svg>`);

await sharp(layout)
  .composite([
    {
      input: mascot,
      left: WIDTH - mascotMeta.width - 60,
      top: HEIGHT - mascotMeta.height - 34,
    },
  ])
  .png({ compressionLevel: 9 })
  .toFile('public/og.png');

const meta = await sharp('public/og.png').metadata();
console.log(`public/og.png ${meta.width}x${meta.height}`);
