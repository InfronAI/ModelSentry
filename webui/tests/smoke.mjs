import assert from 'node:assert/strict';
import { createHash, randomBytes } from 'node:crypto';
import { spawn } from 'node:child_process';
import { mkdir, mkdtemp, readFile, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { once } from 'node:events';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';
import { chromium } from 'playwright-core';

const work = await mkdtemp(join(tmpdir(), 'ms-web-'));
const approvedRoot = join(work, 'models');
await mkdir(join(approvedRoot, 'target'), { recursive: true });
await mkdir(join(approvedRoot, 'base'));
const credentials = {
  TEST_OPERATOR: randomBytes(24).toString('hex'),
  TEST_READER: randomBytes(24).toString('hex'),
};
const server = spawn(process.env.PYTHON || 'python3', ['../tests/support/serve_webui.py'], {
  stdio: ['ignore', 'pipe', 'inherit'],
  env: {
    ...process.env,
    ...credentials,
    TEST_MODEL_ROOT: approvedRoot,
    PYTHONPATH: '../src',
    PYTHONDONTWRITEBYTECODE: '1',
  },
});
let browser;
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
try {
  const lines = createInterface({ input: server.stdout });
  const [url] = await Promise.race([
    once(lines, 'line'),
    once(server, 'exit').then(() => {
      throw new Error('UI fixture failed');
    }),
  ]);
  for (let n = 0; n < 50; n++) {
    if (
      await fetch(url + '/api/health')
        .then((r) => r.ok)
        .catch(() => false)
    )
      break;
    await delay(100);
  }
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM || undefined });
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  page.setDefaultTimeout(8000);
  const errors = [];
  let writes = 0;
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('request', (req) => {
    if (req.method() === 'PATCH') writes++;
  });
  const button = (name) => page.getByRole('button', { name, exact: true });
  const field = (name) => page.getByLabel(name, { exact: true });
  const report = await browser.newPage({ viewport: { width: 390, height: 844 }, offline: true });
  report.setDefaultTimeout(5000);
  report.on('pageerror', (e) => errors.push(e.message));
  report.on('request', (req) => {
    if (/^https?:/.test(req.url())) errors.push('Unexpected request from offline HTML');
  });
  const openReport = async (download, file) => {
    const path = join(work, file);
    await download.saveAs(path);
    await report.goto(pathToFileURL(path).toString());
    assert.equal(await report.evaluate(() => document.documentElement.scrollWidth), 390);
    return path;
  };

  const snapshot = async (name) => {
    await page.evaluate(() => window.scrollTo(0, 0));
    for (const [width, height] of [
      [1280, 900],
      [390, 844],
    ]) {
      await page.setViewportSize({ width, height });
      await page.evaluate(
        () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))),
      );
      const scroll = await page.evaluate(() => document.documentElement.scrollWidth);
      assert.ok(scroll <= width, name + ' overflows ' + width + ' with ' + scroll);
      if (process.env.SCREENSHOT_DIR)
        await page.screenshot({ path: process.env.SCREENSHOT_DIR + '/' + name + '-' + width + '.png' });
    }
    await page.setViewportSize({ width: 1280, height: 900 });
  };
  const login = async (token) => {
    await field('Service token').fill(token);
    await button('Sign in').click();
  };
  await page.goto(url);
  await login('wrong');
  await page.getByText(/Access denied/).waitFor();
  await login(credentials.TEST_OPERATOR);
  await page.getByRole('heading', { name: 'Security audit dashboard' }).waitFor();
  await page.getByText('Page 1 of 5').waitFor();
  const missing = page.locator('article').filter({ hasText: 'Missing model directory' });
  await missing.getByText('failed', { exact: true }).waitFor();
  assert.equal(await missing.getByText('N/A', { exact: true }).count(), 1);
  assert.equal(await missing.getByText('INCONCLUSIVE', { exact: true }).count(), 1);
  const activeRequest = page.waitForResponse((res) => res.url().includes('run_missing_demo/export/html?'));
  const activeDownload = page.waitForEvent('download');
  await button('Download report for Missing model directory').click();
  assert.equal(new URL((await activeRequest).url()).searchParams.get('expected_revision'), '0');
  assert.equal((await activeDownload).suggestedFilename(), 'modelsentry-run_missing_demo-r0-active.html');
  await openReport(await activeDownload, 'failed.html');
  assert.equal(await report.locator('#riskBadge').textContent(), 'INCONCLUSIVE');
  assert.equal(await report.locator('.kpi').first().textContent(), 'N/A');
  assert.match(await report.locator('#coverageWarning').innerText(), /directory could not be opened/);
  await report.getByRole('link', { name: 'View execution details' }).click();
  assert.ok(report.url().endsWith('#executionCard'));
  const demoDownload = page.waitForEvent('download');
  await button('Download report for Demo model').click();
  await openReport(await demoDownload, 'demo.html');
  assert.ok(await report.locator('#coverageWarning').isHidden());
  assert.deepEqual(await report.locator('.kpi').allTextContents(), ['32.3', '10', '16', '0']);
  const scoreLines = await report.locator('.bar-label strong:last-child').evaluateAll((items) =>
    items.map((item) => {
      const range = document.createRange();
      range.selectNodeContents(item);
      return range.getClientRects().length;
    }),
  );
  assert.deepEqual(scoreLines, [1, 1, 1, 1, 1, 1]);
  assert.equal(await report.locator('.finding').count(), 16);
  const critical = report.getByRole('button', { name: 'CRITICAL', exact: true });
  await critical.focus();
  await critical.press('Enter');
  assert.equal(await critical.getAttribute('aria-pressed'), 'true');
  assert.equal(await critical.evaluate((el) => el === document.activeElement), true);
  assert.equal(await report.locator('.finding').count(), 2);
  assert.match(await report.getByRole('status').innerText(), /2 of 16 observations/);
  await report.locator('.finding-head').first().click();
  assert.ok(await report.locator('.finding-body').first().isVisible());
  assert.equal(await report.evaluate(() => document.documentElement.scrollWidth), 390);
  await missing.getByText('Missing model directory', { exact: true }).click();
  await page.getByText(/overall score is unavailable/).waitFor();
  await page.getByText(/0\/1 valid file checks/).waitFor();
  await page.getByText(/model directory could not be opened/).waitFor();
  assert.equal(await page.getByRole('img', { name: /Domain scores/ }).count(), 0);
  await snapshot('missing-overview');
  await button('Modules').click();
  await page.getByText(/Original observation · INCONCLUSIVE/).waitFor();
  await snapshot('missing-modules');
  await button('Compare').click();
  await page.getByText(/Score changes are hidden/).waitFor();
  assert.equal(await field('A · Reference run').inputValue(), 'run_local_demo');
  assert.equal(await field('B · Comparison run').inputValue(), 'run_missing_demo');
  assert.ok((await page.getByText('Not tested in B', { exact: true }).count()) > 0);
  assert.equal(await page.getByText('Not reproduced in B', { exact: true }).count(), 0);
  await snapshot('missing-comparison');
  if (process.env.SCREENSHOT_DIR)
    await page.screenshot({
      path: join(process.env.SCREENSHOT_DIR, 'missing-comparison-full.png'),
      fullPage: true,
    });
  // Browser-only fixture for six measured domains. Do not write synthetic scores to the database.
  await page.route(
    '**/api/runs/run_local_demo',
    async (route) => {
      const response = await route.fetch();
      const data = await response.json();
      const weights = data.modules.find((m) => m.domain === 'weight_whitebox');
      // Recorded layer statistics from public checkpoints, plus synthetic partial coverage.
      weights.metrics.activation_comparison = JSON.parse(
        await readFile('../docs/validation-0.6.0/activation-profile.json', 'utf-8'),
      );
      weights.metrics.declaration_review = {
        status: 'consistent',
        declared_names: 7,
        inventory_complete: true,
      };
      weights.metrics.local_byte_diff = {
        compared_tensors: 10,
        total_tensors: 10,
        byte_coverage: 1,
        modified_tensors_count: 7,
        identical_tensors: 3,
        moved_tensors: 2,
        numeric_tensors: 5,
        consistency_read_bytes: 780,
        unpinned_shards: 2,
      };
      weights.metrics.local_svd_shards = [
        { streamed_tensors: 1, skipped_numeric_count: 2, quantized_raw_diff_count: 0 },
      ];
      const scores = [0, 100, 52.5, 80, 40, 96];
      data.scorecard.domain_scores = data.scorecard.domain_scores
        .map((d, index) => ({ ...d, score: scores[index], status: 'evaluated' }))
        .reverse();
      await route.fulfill({ response, json: data });
    },
    { times: 1 },
  );
  await page.locator('a[href="#run/run_local_demo"]').click();
  const chart = page.getByRole('img', { name: /Domain scores out of 100/ });
  await chart.waitFor();
  assert.equal(await chart.locator('g[data-domain]').count(), 6);
  assert.equal(await chart.locator('g[data-domain="agent_backdoor"] tspan').textContent(), '52.5');
  assert.equal(await chart.locator('g[data-domain="supply_chain"] tspan').textContent(), '0');
  assert.equal(await chart.locator('g[data-domain="weight_whitebox"] tspan').textContent(), '100');
  await snapshot('chart-fixture');
  await page.getByText('5 / 7', { exact: true }).waitFor();
  await page.getByText(/2 numeric comparisons skipped/).waitFor();
  await page.getByText(/File consistency checks read 780 extra bytes/).waitFor();
  await page.getByText(/reopened 2 shards for verification/).waitFor();
  await page.getByText(/All observed byte changes were listed/).waitFor();
  await page.getByText(/13 of 30 layers flagged/).waitFor();
  const details = field('Layer details');
  assert.match(await details.innerText(), /Layer 0 · Flagged/);
  const slider = field('Inspect layer');
  await slider.focus();
  await page.keyboard.press('End');
  assert.match(await details.innerText(), /Layer 29 · Within thresholds/);
  await button('Norm ratio').click();
  assert.equal(await button('Norm ratio').getAttribute('aria-pressed'), 'true');
  await button('Next flagged layer').click();
  assert.match(await details.innerText(), /Ratio 4.5911/);
  await slider.fill('12');
  await button('Next flagged layer').click();
  assert.equal(await slider.inputValue(), '19');
  const activation = field('Activation comparison');
  const center = () => activation.evaluate((element) => element.scrollIntoView({ block: 'center' }));
  for (const width of [320, 390, 768, 1280]) {
    await page.setViewportSize({ width, height: 900 });
    await center();
    assert.ok((await page.evaluate(() => document.documentElement.scrollWidth)) <= width);
    if (process.env.SCREENSHOT_DIR)
      await activation.screenshot({ path: join(process.env.SCREENSHOT_DIR, 'activation-' + width + '.png') });
  }
  await button('Direction cosine').click();
  await center();
  if (process.env.SCREENSHOT_DIR)
    await activation.screenshot({ path: join(process.env.SCREENSHOT_DIR, 'cosine-1280.png') });
  await page.getByText(/Refusal rules disagreed/).waitFor();
  await button('Dashboard').click();
  await page.getByText('Page 1 of 5').waitFor();
  await button('Next').click();
  await page.getByText('Page 2 of 5').waitFor();
  await page.getByText('Past model 075', { exact: true }).waitFor();
  await field('Search scans').fill('run_archive_000');
  await page.getByText('Past model 000', { exact: true }).waitFor();
  assert.equal(await page.locator('article').count(), 1);
  await button('New Scan').click();
  await field('Model display name').fill('Sample "A" <em>report</em>');
  await field('Profile').selectOption('quick');
  await button('YAML').click();
  const editor = page.locator('textarea');
  const text = (await editor.inputValue()) + '\n# keep my edits\n';
  await editor.fill(text);
  await button('Form').click();
  await page.getByRole('button', { name: /^YAML/ }).click();
  assert.equal(await editor.inputValue(), text);
  await button('Form').click();
  await field('Profile').selectOption('static-only');
  await page.getByText(/No target checks/).waitFor();
  assert.ok(await button('Start scan').isDisabled());
  await field('Artifact source').selectOption('local');
  await field('Approved model directory').fill(join(approvedRoot, 'target'));
  await field('Reference directory (optional)').fill(join(approvedRoot, 'base'));
  await page.getByLabel(/Use block QR/).check();
  await page.getByText(/Block QR enabled/).waitFor();
  await field('Reference directory (optional)').clear();
  await page.getByText(/Block QR enabled/).waitFor({ state: 'hidden' });
  await field('Artifact source').selectOption('none');
  await field('Profile').selectOption('quick');
  await page.getByText('6 samples', { exact: true }).waitFor();
  if (process.env.TEST_WORKER_MODE === 'process') await page.getByText(/separate local process/).waitFor();
  await snapshot('new');
  // Exercise a terminal failure without testing against any real inference service.
  await page.route(
    '**/api/runs/start',
    (route) => route.fulfill({ json: { run_id: 'run_fault', status: 'running' } }),
    { times: 1 },
  );
  await page.route(
    '**/api/runs/run_fault/events',
    (route) =>
      route.fulfill({
        contentType: 'text/event-stream',
        body: 'id: 1\ndata: {"id":1,"type":"scan_failed","message":"failed"}\n\n',
      }),
    { times: 1 },
  );
  await button('Start scan').click();
  await page.getByText(/Scan failed\./).waitFor();
  assert.equal(await button('Start scan').isEnabled(), true);
  assert.equal(await field('Model display name').isEnabled(), true);
  await button('Start scan').click();
  await page.getByRole('heading', { name: 'Sample "A" <em>report</em>' }).waitFor();
  await page.getByText('Coverage by domain').waitFor();
  assert.equal(await page.locator('h1 em').count(), 0);
  await snapshot('detail');
  await page.getByRole('button', { name: /^Findings/ }).click();
  await page.locator('article button[aria-expanded]').first().click();
  page.once('dialog', (dialog) => dialog.dismiss());
  await button('False positive').click();
  await delay(150);
  assert.equal(writes, 0);
  page.once('dialog', (dialog) => dialog.accept('Verified in disposable fixture'));
  await button('False positive').click();
  await page
    .getByText(/Active observations · r1/)
    .first()
    .waitFor({ state: 'attached' });
  assert.equal(writes, 1);
  await button('History').click();
  await page.getByText('Verified in disposable fixture').waitFor();
  await button('Modules').click();
  await snapshot('modules');
  await page.route(
    '**/export/html?*',
    (route) => route.fulfill({ status: 409, json: { detail: 'Revision changed' } }),
    { times: 1 },
  );
  await button('Download').click();
  await page.getByText(/Refresh before reviewing or downloading/).waitFor();
  await page.getByRole('alert').getByRole('button', { name: 'Refresh' }).click();
  await page.getByRole('alert').waitFor({ state: 'hidden' });
  const file = page.waitForEvent('download');
  const currentExport = page.waitForResponse((res) => res.url().includes('/export/html?'));
  await button('Download').click();
  const downloaded = await file;
  const response = await currentExport;
  assert.equal(new URL(response.url()).searchParams.get('expected_revision'), '1');
  assert.ok(downloaded.suggestedFilename().endsWith('-r1-active.html'));
  const filePath = await openReport(downloaded, 'report.html');
  assert.equal(
    response.headers()['x-report-sha256'],
    createHash('sha256')
      .update(await readFile(filePath))
      .digest('hex'),
  );
  assert.equal(await report.locator('.owasp-cell').count(), 10);
  assert.equal(await report.locator('h1 em').count(), 0);
  assert.match(await report.locator('#guardrailStatus').innerText(), /pending/);
  await report.getByRole('button', { name: 'CRITICAL' }).click();
  assert.equal(await report.evaluate(() => document.documentElement.scrollWidth), 390);
  await button('Guardrails').click();
  page.once('dialog', (dialog) => dialog.accept('Human decision on test proposal'));
  await button('Approve proposal').click();
  await page.getByText('Human decision on test proposal', { exact: true }).waitFor();
  await page
    .getByText(/Active observations · r2/)
    .first()
    .waitFor({ state: 'attached' });
  await snapshot('guardrails');
  const approved = page.waitForEvent('download');
  await button('Download').click();
  await openReport(await approved, 'approved.html');
  assert.match(await report.locator('#guardrailStatus').innerText(), /approved.*host operator/);
  page.once('dialog', (dialog) => dialog.accept('Second decision on test proposal'));
  await button('Reject proposal').click();
  await page.getByText('Second decision on test proposal', { exact: true }).waitFor();
  const rejected = page.waitForEvent('download');
  await button('Download').click();
  await openReport(await rejected, 'rejected.html');
  assert.match(await report.locator('#guardrailStatus').innerText(), /rejected.*Do not deploy/);
  await report.close();
  await field('Export view').selectOption('original');
  await field('Export format').selectOption('json');
  const original = page.waitForEvent('download');
  const originalResponse = page.waitForResponse((res) => res.url().includes('/export/json?'));
  await button('Download').click();
  const snapshotFile = await original;
  assert.equal(new URL((await originalResponse).url()).searchParams.get('expected_revision'), '0');
  assert.ok(snapshotFile.suggestedFilename().endsWith('-r0-original.json'));
  const snapshotData = JSON.parse(await readFile(await snapshotFile.path(), 'utf8'));
  assert.equal(snapshotData.view, 'original');
  assert.equal(snapshotData.revision, 0);
  await button('New Scan').click();
  await field('Model display name').fill('Clean synthetic reference');
  await field('Model ID').selectOption('sim-clean');
  let disconnected = false,
    polled = false;
  await page.route(
    '**/api/runs/*/events',
    (route) => {
      disconnected = true;
      return route.abort('connectionreset');
    },
    { times: 1 },
  );
  page.on('request', (req) => {
    if (disconnected && /\/api\/runs\/run_\w+$/.test(req.url())) polled = true;
  });
  await button('Start scan').click();
  await page.getByText('Coverage by domain').waitFor();
  assert.equal(disconnected && polled, true);
  await button('Dashboard').click();
  await page.getByText('Clean synthetic reference', { exact: true }).waitFor();
  await snapshot('dashboard');
  await button('Compare').click();
  await page.getByText(/Score changes are hidden/).waitFor();
  await snapshot('compare');
  await field('Find A · Reference run').fill('run_archive_000');
  await page.getByText('1 match', { exact: true }).waitFor();
  await field('A · Reference run').selectOption('run_archive_000');
  await page.locator('a[href="#run/run_archive_000"]').waitFor();
  await button('Swap runs').click();
  assert.equal(await field('B · Comparison run').inputValue(), 'run_archive_000');
  await button('Dashboard').click();
  await field('Search scans').fill('Clean synthetic');
  await page.getByText('1–1 of 1', { exact: true }).waitFor();
  assert.equal(await page.locator('article').count(), 1);
  await button('Sign out').click();
  await login(credentials.TEST_READER);
  await page.getByText('Clean synthetic reference', { exact: true }).waitFor();
  assert.equal(await button('New Scan').count(), 0);
  assert.equal(await page.getByRole('button', { name: /^Delete / }).count(), 0);
  const storage = await page.evaluate(() =>
    JSON.stringify([localStorage, sessionStorage, location.href, document.cookie]),
  );
  for (const token of Object.values(credentials)) assert.equal(storage.includes(token), false);
  await page.reload();
  await field('Service token').waitFor();
  assert.deepEqual(errors, []);
  console.log(
    'Passed pagination, archived search, roles, login, form, YAML, failure, stream interruption, scans, review cancellation, revision history, export, comparison and responsive checks.',
  );
} finally {
  if (browser) await browser.close();
  await rm(work, { recursive: true, force: true });
  if (server.exitCode === null) {
    server.kill('SIGINT');
    await once(server, 'exit');
  }
}
