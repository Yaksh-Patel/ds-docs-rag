// The chat page: answer, citation, refusal, Stop, phone size, no Ollama
import { answered, ask, check, count, finish, launch, open, sideways, wait } from './common.mjs';
const [dir, url, offUrl] = process.argv.slice(2), b = await launch();

const off = await open(b, offUrl, { w: 390, h: 800, dark: true });
const help = await off.$eval('#setup', (e) => e.innerText);
check('says how to start Ollama', help.includes('ollama serve'), help);
check('offers to check again', await off.$eval('#setup button', (e) => e.textContent) === 'Check again');
check('fits the phone width without Ollama', await sideways(off) <= 0, await sideways(off));
await off.type('#q', 'What is stacking?'); await off.keyboard.press('Enter'); await wait(600);
check('asks nothing until Ollama runs', await count(off, '.a') === 0 && await off.$eval('#q', (e) => e.value) !== '');
await off.screenshot({ path: dir + '/no-ollama.png' });

const p = await open(b, url);
check('lists a model', (await p.$eval('#model', (e) => e.value)).startsWith('qwen'));
await p.click('.tries button'); await wait(300); await answered(p);
check('answers with a cited source', await count(p, '.src.used') > 0);
check('fits the desktop width', await sideways(p) <= 0, await sideways(p));
await p.screenshot({ path: dir + '/answer.png' });
await p.click('.cite'); await wait(200);
check('a citation opens its source', await count(p, '.src[open]') === 1);
check('and moves the keyboard to it', await p.evaluate(() => document.activeElement.matches('.src[open] summary')));
check('shows how long it took', /seconds/.test(await p.$eval('.a [role=status]', (e) => e.textContent)));
await ask(p, 'How do I resume a crashed Optuna study?');
const last = await p.$$eval('.a', (e) => e.at(-1).innerText);
check('says when the docs have no answer', /can.t find|do(es)? not contain/i.test(last), last.slice(0, 120));
const before = await count(p, '.a'); // a long answer, stopped once its first words show
await p.type('#q', 'How do I stop LightGBM from overfitting on a small dataset?'); await p.keyboard.press('Enter');
await p.waitForFunction((n) => { const a = document.querySelectorAll('.a'); return a.length > n && a[a.length - 1].firstChild.textContent.length > 20; }, { timeout: 60000 }, before);
check('shows its progress while it works', await count(p, '.steps .on') === 1);
await p.click('#send'); await wait(400);
const note = await p.$$eval('.a .note', (e) => e.at(-1)?.textContent);
check('Stop works', note === 'Stopped.', note);
check('and clears the progress', await count(p, '.steps') === 0 && await p.$eval('#send', (e) => e.textContent) === 'Ask');
await p.$$eval('.a .again', (e) => e.at(-1).click()); await wait(500); await answered(p);
check('Ask again asks the same question', await count(p, '.a') === before + 2 && await p.$$eval('.q', (e) => e.at(-1).textContent === e.at(-2).textContent));

const m = await open(b, url, { w: 390, h: 844, dark: true });
if (await count(m, '#model option[value="qwen3.5:4b"]')) await m.select('#model', 'qwen3.5:4b');
await ask(m, '<img src=x onerror=alert(1)> My model file won\'t load on the server after I upgraded scikit-learn.');
check('fits the phone width', await sideways(m) <= 0, await sideways(m));
check('typed HTML stays text', await count(m, '.q img') === 0);
const small = await m.$$eval('#send, #where, #model, .src summary, .btn', (e) => e.filter((x) => x.offsetHeight && x.offsetHeight < 38).map((x) => x.className || x.id));
check('buttons are big enough to tap', small.length === 0, small);
await m.screenshot({ path: dir + '/answer-phone.png' });
await finish(b);
