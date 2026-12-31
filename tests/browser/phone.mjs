// The link printed by --phone, with touch, through the Wi-Fi address
import { answered, check, count, finish, launch, open, sideways, wait } from './common.mjs';
const [dir, link] = process.argv.slice(2), b = await launch(), at = link.split('?')[0];
for (const bad of ['', '?key=wrong', 'status']) check(`refuses /${bad}`, (await fetch(at + bad)).status === 403);
const p = await open(b, link, { w: 390, h: 844, phone: true });
check('is ready', await p.$eval('#setup', (e) => e.hidden));
await p.tap('.tries button'); await wait(500); await answered(p);
check('answers with a cited source', await count(p, '.src.used') > 0);
check('fits the phone width', await sideways(p) <= 0, await sideways(p));
await p.tap('.cite'); await wait(300);
check('a citation opens its source', await count(p, '.src[open]') === 1);
check('still fits with a source open', await sideways(p) <= 0, await sideways(p));
await p.screenshot({ path: dir + '/phone.png' });
await finish(b);
