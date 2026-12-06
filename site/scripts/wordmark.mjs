// Render the share card's wordmark is done in og.mjs; this file exists to keep
// the mark and the mascot visually consistent when the palette moves.
//
//   node scripts/wordmark.mjs   → prints the resolved token values used by the
//                                 SVG mark, so a palette change can be checked
//                                 against the artwork in one command.
import { readFile } from 'node:fs/promises';

const tokens = await readFile('src/styles/tokens.css', 'utf8');
const value = (name) => tokens.match(new RegExp(`--${name}:\\s*([^;]+);`))?.[1].trim();
const mark = await readFile('src/assets/logo-mark.svg', 'utf8');
const referenced = [...new Set(mark.match(/#[0-9a-fA-F]{6}/g) ?? [])].sort();

console.log('token          value');
const PALETTE = ['accent', 'accent-deep', 'bg-raised', 'bg', 'fg'];
for (const name of PALETTE) {
  console.log(`${name.padEnd(14)} ${value(name)}`);
}
console.log('\nmark uses      ', referenced.join(' '));
for (const colour of referenced) {
  const token = PALETTE.find((n) => value(n) === colour);
  if (!token) console.log(`!! ${colour} is not a token — the mark has drifted from tokens.css`);
}
