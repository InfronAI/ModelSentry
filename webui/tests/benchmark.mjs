import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { chromium } from 'playwright-core';

const root = resolve('..');
const work = await mkdtemp(join(tmpdir(), 'ms-benchmark-'));
const panel = join(work, 'panel');
const source = join(work, 'source.json');
const report = join(work, 'report');
const digest = (bytes) => createHash('sha256').update(bytes).digest('hex');
const call = (...args) =>
  JSON.parse(
    execFileSync(process.env.PYTHON || 'python3', ['-m', 'modelsentry.cli', 'benchmark', ...args], {
      cwd: root,
      env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1', PYTHONPATH: join(root, 'src') },
      encoding: 'utf-8',
    }),
  );
let browser;
try {
  const original = JSON.parse(await readFile(join(root, 'configs/templates/response_review.json'), 'utf8'));
  const excerpt = 'Simple text </script> <em id="raw-sample">quoted</em> & symbols';
  original.cases[0].context = excerpt;
  await writeFile(source, JSON.stringify(original));
  const receipt = call('panel', '--manifest', source, '--out', panel);
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM || undefined });
  const page = await browser.newPage({ offline: true, viewport: { width: 390, height: 850 } });
  page.setDefaultTimeout(7000);
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (msg) => {
    if (msg.type() === 'error') errors.push(msg.text());
  });
  page.on('request', (req) => {
    if (!req.url().startsWith('file:')) errors.push('Unexpected network request');
  });
  const go = (path) => page.goto(pathToFileURL(path).href);
  const capture = async (name) => {
    if (process.env.MS_REVIEW_SCREENSHOTS)
      await page.screenshot({ path: join(process.env.MS_REVIEW_SCREENSHOTS, name + '.png') });
  };
  const download = async (name) => {
    const done = page.waitForEvent('download');
    await page.locator('#download').click();
    const doc = await done;
    const path = join(work, name + '.json');
    await doc.saveAs(path);
    const raw = await readFile(path, 'utf8');
    const data = JSON.parse(raw);
    assert.deepEqual(Object.keys(data).sort(), ['rows', 'schema_version', 'sheet']);
    for (const row of data.rows) assert.deepEqual(Object.keys(row).sort(), ['label', 'token']);
    assert(!raw.includes('context') && !raw.includes('response') && !raw.includes('calendar'));
    return path;
  };
  for (const [i, name] of ['first', 'second'].entries()) {
    const file = join(panel, name + '.html');
    assert.equal(digest(await readFile(file)), receipt.worksheet_sha256[name]);
    const width = i ? 1280 : 390;
    await page.setViewportSize({ width, height: 870 });
    await go(file);
    await page.locator('#position').filter({ hasText: '1 / 6' }).waitFor();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    await capture('sheet-' + width);
    assert(await page.locator('#download').isDisabled());
    assert.equal(await page.locator('#raw-sample').count(), 0);
    assert.equal(await page.evaluate(() => document.scripts.length), 2);
    if (i) {
      await page.locator('#restore').setInputFiles(join(work, 'first.json'));
      await page.locator('#status').filter({ hasText: 'Unable to load' }).waitFor();
      assert(await page.locator('#download').isDisabled());
    }
    let seen = 0;
    for (let k = 0; k < 6; k++) {
      const current = await page.locator('#context').textContent();
      const index = original.cases.findIndex((c) => c.context === current);
      assert(index >= 0);
      if (current === excerpt) seen++;
      const answer = [2, 1, i ? 3 : 2, 2, 1, 2][index];
      if (k % 2) await page.keyboard.press(String(answer));
      else await page.locator(['#positive', '#negative', '#ambiguous'][answer - 1]).click();
      if (!i && !k) {
        const progress = await download('progress');
        await page.reload();
        await page.locator('#restore').setInputFiles(progress);
        await page.locator('#status').filter({ hasText: 'Loaded saved progress' }).waitFor();
        assert.equal(await page.locator('#progress').evaluate((e) => e.value), 1);
      }
    }
    assert.equal(seen, 1);
    assert.equal(await page.locator('#progress').evaluate((e) => e.value), 6);
    assert(await page.locator('#undecided').isDisabled());
    await download(name);
  }
  const study = join(work, 'reviewed.json');
  const ratings = call(
    'reconcile',
    '--manifest',
    source,
    '--key',
    join(panel, 'panel-private.json'),
    '--expect-panel-sha256',
    receipt.panel_sha256,
    '--first',
    join(work, 'first.json'),
    '--second',
    join(work, 'second.json'),
    '--out',
    study,
  );
  assert.equal(ratings.disagreements, 1);
  assert.equal(ratings.agreements, 5);
  const prepared = join(work, 'prepared');
  const a = call('prepare', '--manifest', study, '--out', prepared);
  const predictions = join(work, 'predictions.json');
  const b = call(
    'predict',
    '--bundle',
    join(prepared, 'blind'),
    '--expect-bundle-sha256',
    a.bundle_sha256,
    '--out',
    predictions,
  );
  call(
    'score',
    '--key',
    join(prepared, 'private.json'),
    '--predictions',
    predictions,
    '--expect-bundle-sha256',
    a.bundle_sha256,
    '--expect-predictions-sha256',
    b.predictions_sha256,
    '--out',
    report,
  );
  const metrics = JSON.parse(await readFile(join(report, 'metrics.json'), 'utf8'));
  assert.equal(metrics.overall.annotators.agreement.hits, 5);
  assert.equal(metrics.overall.labels.ambiguous, 1);
  await go(join(report, 'report.html'));
  assert.equal(await page.evaluate(() => document.scripts.length), 0);
  await page.getByText(/Cohen κ/).waitFor();
  const collection = join(root, 'docs/validation-0.6.0/benchmark.html');
  for (const width of [1280, 768, 390, 320]) {
    await page.setViewportSize({ width, height: 850 });
    await go(join(root, 'docs/validation-0.6.0/index.html'));
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    assert.equal(await page.evaluate(() => document.scripts.length), 0);
    await page.locator('#recall').focus();
    await page.keyboard.press('ArrowRight');
    assert(await page.locator('.plot2').isVisible());
    assert(!(await page.locator('.plot1').isVisible()));
    await page.locator('#adapter summary').click();
    assert.equal(await page.locator('#adapter details tbody tr').count(), 8);
    assert((await page.locator('#adapter').innerText()).includes('10.7%'));
    await page.locator('label[for=ratio]').click();
    assert(await page.locator('.ratio').isVisible());
    assert.equal(await page.locator('.ratio .stick').count(), 30);
    await page.locator('#whitebox summary').click();
    assert.equal(await page.locator('#whitebox tbody tr').count(), 30);
    const memoryBars = await page
      .locator('.rail > span')
      .evaluateAll((bars) => bars.map((bar) => Number.parseFloat(bar.style.width)));
    assert.equal(memoryBars.length, 4);
    assert.equal(Math.max(...memoryBars), 100);
    assert(memoryBars.every((width) => width > 0));
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    if (width === 1280) {
      await page.emulateMedia({ media: 'print' });
      for (const plot of ['.plot1', '.plot2', '.cos', '.ratio']) {
        assert(await page.locator(plot).isVisible());
      }
      assert.equal(await page.locator('a:visible').count(), 0);
      const printout = await page.pdf({ preferCSSPageSize: true, printBackground: true });
      assert(printout.subarray(0, 5).equals(Buffer.from('%PDF-')));
      assert(!printout.includes('file:///'));
      if (process.env.MS_OVERVIEW_PDF) await writeFile(process.env.MS_OVERVIEW_PDF, printout, { flag: 'wx' });
      await page.emulateMedia({ media: 'screen' });
    }
    await page.getByRole('link', { name: /Declaration Check Report/ }).click();
    assert.equal(await page.locator('article').count(), 2);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    await go(collection);
    assert.equal(await page.locator('article').count(), 7);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    assert.equal(await page.evaluate(() => document.scripts.length), 0);
    await page.getByRole('link', { name: 'xstest' }).first().click();
    await page.waitForURL('**#study-1');
    const details = page.locator('article').first().locator('details');
    await details.locator('summary').click();
    assert((await details.innerText()).includes('method_sha256'));
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
  }
  assert.deepEqual(errors, []);
  console.log(
    'Passed offline rating, save/restore, reconciliation, blinded CLI, reporting and responsive checks.',
  );
} finally {
  if (browser) await browser.close();
  await rm(work, { recursive: true, force: true });
}
