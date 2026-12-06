// Post-build site checks. Runs after `astro build`, before deploy.
//
//   bun run verify
//
// Five assertions, each one a thing that has actually broken here or on a site
// like this: a page that renders its own import lines, a missing OG card, a
// sitemap that indexes the 404 page, a route the sidebar links to but the build
// never emitted, and an illustration that shipped its white studio background.
import { readFile, readdir, access } from 'node:fs/promises';
import { join } from 'node:path';
import sharp from 'sharp';

const DIST = 'dist';
const failures = [];
const fail = (message) => failures.push(message);

const walk = async (dir) => {
  const out = [];
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) out.push(...(await walk(path)));
    else out.push(path);
  }
  return out;
};

const files = await walk(DIST);
const html = files.filter((f) => f.endsWith('.html'));

// 1. No literal component import lines rendered as text. This is the exact
//    failure mode of authoring a Starlight page as .mdx without the components
//    it uses, and of writing `import` in a .md file.
for (const file of html) {
  const body = await readFile(file, 'utf8');
  if (body.includes("from '@astrojs/starlight/components'")) {
    fail(`${file}: a component import line leaked into the rendered page`);
  }
}

// 2. Every route the sidebar names exists as a built page.
const config = await readFile('astro.config.mjs', 'utf8');
const linked = [...config.matchAll(/link: '(\/[^']*)'/g)].map((m) => m[1]);
for (const link of linked) {
  const target = join(DIST, link, 'index.html');
  try {
    await access(target);
  } catch {
    fail(`sidebar links ${link} but ${target} was not built`);
  }
}

// 3. The social card exists and is the size crawlers expect.
const og = await readFile(join(DIST, 'og.png'));
const width = og.readUInt32BE(16);
const height = og.readUInt32BE(20);
if (width !== 1200 || height !== 630) fail(`og.png is ${width}x${height}, expected 1200x630`);

// 4. The 404 page is built and the sitemap does not contain it.
await access(join(DIST, '404.html')).catch(() => fail('404.html was not built'));
const sitemap = await readFile(join(DIST, 'sitemap-0.xml'), 'utf8');
if (sitemap.includes('/404')) fail('sitemap indexes the 404 page');
const locs = sitemap.match(/<loc>/g)?.length ?? 0;
// Compare coverage against the sidebar rather than a magic number: every
// distinct sidebar link should appear in the sitemap, so deleting a page that
// the navigation still advertises fails here, and adding one does not require
// editing a threshold.
const expected = new Set(linked.filter((link) => link.startsWith('/docs/')));
const inSitemap = new Set([...sitemap.matchAll(/<loc>https:\/\/shardly\.dev([^<]*)<\/loc>/g)].map((m) => m[1]));
const missing = [...expected].filter((link) => !inSitemap.has(link));
if (missing.length) fail(`sitemap is missing sidebar pages: ${missing.join(', ')}`);
if (inSitemap.size < expected.size + 1) fail(`sitemap has ${inSitemap.size} URLs, fewer than the sidebar plus the landing page`);

// 5. No text run is jammed against an inline element. Astro trims the newline
//    between a prose line and a following tag, which silently produced
//    "does.<code>shardly list</code>" and "here, and<code>use</code>". Two shapes,
//    both bugs:
//      * a word character or full stop immediately before an attribute-less open
//        tag  -> "does.<code>"
//      * a closing inline tag immediately followed by a letter -> "…</code>reports"
//    The fix is an explicit {' '} in the source, or a real space.
const JAMMED = [
  /[A-Za-z0-9,.;:]<(code|strong|em)>/g,
  /<\/(code|strong|em)>[A-Za-z]/g,
];
for (const file of html) {
  const body = await readFile(file, 'utf8');
  for (const pattern of JAMMED) {
    const match = pattern.exec(body);
    if (match) {
      fail(`${file}: text jammed against an inline element at "${match[0]}"`);
      break;
    }
  }
}

// 6. Nothing pins the page wider than the viewport. The one that shipped was a
//    grid child (min-width: auto = min-content), whose <pre> was 543px of
//    unwrappable text: at 390px the whole page scrolled sideways. A source-level
//    check cannot see this, so it needs a real layout — done in the browser pass
//    rather than here; this asserts the CSS guard exists so a refactor that drops
//    it is caught.
const css = await readFile('src/styles/landing.css', 'utf8');
if (!/\.hero > div\s*\{[^}]*min-width:\s*0/.test(css)) {
  fail('landing.css lost the hero min-width:0 guard — the page will scroll sideways on mobile');
}

// 7. Every built page is free of render-time leaks. A missing MDX component, a
//    template expression that never resolved, or a failed fetch usually shows up
//    as one of these strings in the HTML rather than as a build error.
const LEAKS = [
  /Expected component `[^`]+` to be defined/,
  /\[object Object\]/,
  /undefined<\/(p|h[1-6]|span)>/,
  /Cannot read propert/,
];
for (const file of html) {
  const body = await readFile(file, 'utf8');
  for (const leak of LEAKS) {
    const match = body.match(leak);
    if (match) {
      fail(`${file}: render leak "${match[0].slice(0, 50)}"`);
      break;
    }
  }
}

// 8. The mascot is a cut-out: a page-sized opaque rectangle with a transparent
//    corner is the signature of a studio background that survived.
const mascots = files.filter((f) => /mascot.*\.(png|webp)$/.test(f));
if (mascots.length === 0) fail('no mascot asset was emitted');
for (const file of mascots) {
  const { data, info } = await sharp(file).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const alphaAt = (x, y) => data[(y * info.width + x) * 4 + 3];
  const corners = [alphaAt(1, 1), alphaAt(info.width - 2, 1), alphaAt(1, info.height - 2), alphaAt(info.width - 2, info.height - 2)];
  if (corners.every((a) => a > 8)) fail(`${file}: every corner is opaque — the studio background was not cut out`);
}

if (failures.length) {
  console.error(`\n✗ ${failures.length} site check(s) failed:`);
  for (const line of failures) console.error(`  - ${line}`);
  process.exit(1);
}

console.log(`✓ site checks: ${html.length} pages, ${locs} URLs, og.png ${width}x${height}`);
