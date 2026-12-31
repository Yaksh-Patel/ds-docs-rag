// The "Docs only" / "Docs + ML Atlas" choice
import { ask, check, finish, launch, open, sideways } from './common.mjs';
const [dir, url] = process.argv.slice(2), b = await launch();
for (const [w, h, dark, where] of [[1200, 900, false, 'docs'], [390, 844, true, 'atlas']]) {
  const p = await open(b, url, { w, h, dark });
  check('starts on docs and ML Atlas', await p.$eval('#where', (e) => e.value) === 'atlas');
  if (where === 'docs') await p.select('#where', where);
  check('the list of sources agrees', await p.$eval('#cover-atlas', (e) => e.textContent.includes('not searched')) === (where === 'docs'));
  await ask(p, 'Why did my decision tree change completely after I removed a few rows?');
  const n = await p.$$eval('.src summary', (e) => e.filter((x) => x.textContent.includes('ml-atlas')).length);
  check(where === 'atlas' ? 'finds ML Atlas passages by default' : 'leaves ML Atlas out when asked to', where === 'atlas' ? n > 0 : n === 0, n);
  check(`fits ${w} wide`, await sideways(p) <= 0, await sideways(p));
  await p.screenshot({ path: `${dir}/search-${where}.png` });
}
await finish(b);
