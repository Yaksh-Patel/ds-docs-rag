import puppeteer from 'puppeteer-core';
export const wait = (ms) => new Promise((k) => setTimeout(k, ms));
export const launch = () => puppeteer.launch({
  executablePath: process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true });
let failed = 0;
export const check = (name, ok, seen = '') => { if (!ok) failed++; console.log(ok ? 'ok  ' : 'FAIL', name, ok ? '' : `(${seen})`); };
export const finish = async (browser) => { await browser.close(); process.exit(failed ? 1 : 0); };
export async function open(browser, url, { w = 1200, h = 900, dark = false, phone = false } = {}) {
  const p = await browser.newPage();
  p.on('pageerror', (e) => check('no script error', false, e.message));
  await p.emulateMediaFeatures([{ name: 'prefers-color-scheme', value: dark ? 'dark' : 'light' }]);
  await p.setViewport({ width: w, height: h, isMobile: phone, hasTouch: phone, deviceScaleFactor: phone ? 2 : 1 });
  await p.goto(url, { waitUntil: 'networkidle0' });
  return p;
}
export const answered = (p) => p.waitForFunction(() => document.getElementById('send').textContent === 'Ask'
  && document.querySelectorAll('.a').length, { timeout: 90000 });
export async function ask(p, q) { await p.type('#q', q); await p.keyboard.press('Enter'); await wait(500); await answered(p); }
export const sideways = (p) => p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
export const count = (p, sel) => p.$$eval(sel, (e) => e.length);
