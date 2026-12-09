const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const fs = require('node:fs/promises');
const net = require('node:net');
const path = require('node:path');
const { chromium } = require('../../frontend/node_modules/.web-qa/node_modules/playwright');

const repo = path.resolve(__dirname, '../..');
const evidence = path.join(repo, 'artifacts', `standard_browser_${Date.now()}`);
const edge = process.env.EDGE_PATH || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const python = process.env.PYTHON || 'python';

async function freePort() {
  const server = net.createServer();
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  await new Promise(resolve => server.close(resolve));
  return port;
}

function start(command, args, env, cwd) {
  return spawn(command, args, { cwd, env, stdio: ['ignore', 'pipe', 'pipe'] });
}

async function stop(child) {
  if (!child || child.exitCode !== null) return;
  child.kill();
  await Promise.race([new Promise(resolve => child.once('exit', resolve)), new Promise(resolve => setTimeout(resolve, 12000))]);
  if (child.exitCode === null) child.kill('SIGKILL');
}

async function waitFor(url, child) {
  for (let attempt = 0; attempt < 120; attempt++) {
    if (child.exitCode !== null) throw new Error(`Server exited (${child.exitCode}).`);
    try { if ((await fetch(url)).ok) return; } catch {}
    await new Promise(resolve => setTimeout(resolve, 250));
  }
  throw new Error(`Server did not become ready: ${url}`);
}

async function main() {
  await fs.mkdir(evidence, { recursive: true });
  const backendPort = await freePort();
  const frontendPort = 5173;
  const base = `http://127.0.0.1:${backendPort}`;
  const web = `http://localhost:${frontendPort}`;
  const backendEnv = { ...process.env, AUTOPREP_DATA_DIR: path.join(evidence, 'persistent-store'), PYTHONPATH: repo };
  const frontendEnv = { ...process.env, VITE_API_URL: base };
  let backend, frontend, browser;
  const facts = { api_statuses: [], api_requests: [], request_failures: [], console_errors: [], screenshots: [], export_checks: [], errors: [], server_logs: [] };
  const rows = 80;
  const csv = ['signal,category,target', ...Array.from({ length: rows }, (_, index) =>
    `${index % 17},${index % 3 === 0 ? 'blue' : 'green'},${index % 2}`)].join('\n');
  try {
    backend = start(python, ['-m', 'uvicorn', 'api_server:app', '--host', '127.0.0.1', '--port', String(backendPort), '--log-level', 'info'], backendEnv, repo);
    for (const stream of [backend.stdout, backend.stderr]) stream.on('data', chunk => facts.server_logs.push(chunk.toString()));
    await waitFor(`${base}/api/capabilities`, backend);
    frontend = start(process.execPath, ['node_modules/vite/bin/vite.js', '--host', 'localhost', '--port', String(frontendPort), '--strictPort'], frontendEnv, path.join(repo, 'frontend'));
    await waitFor(web, frontend);
    browser = await chromium.launch({ executablePath: edge, headless: true });
    const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, acceptDownloads: true });
    const page = await context.newPage();
    page.setDefaultTimeout(30000);
    page.on('pageerror', error => facts.errors.push(error.message));
    page.on('console', message => { if (message.type() === 'error') facts.console_errors.push(message.text()); });
    page.on('request', request => { if (request.url().includes('/api/')) facts.api_requests.push({ method: request.method(), path: new URL(request.url()).pathname, payload: request.postDataJSON() }); });
    page.on('requestfailed', request => facts.request_failures.push({ url: request.url(), error: request.failure()?.errorText }));
    page.on('response', response => { if (response.url().includes('/api/')) facts.api_statuses.push([response.status(), new URL(response.url()).pathname]); });
    await page.goto(web);
    await page.waitForLoadState('networkidle');
    const protectedToggle = page.locator('input[type="checkbox"]').first();
    assert.equal(await protectedToggle.isChecked(), false, 'Standard Mode must not require a protected reservation.');
    await page.locator('input[type="file"]').setInputFiles({ name: 'standard-synthetic.csv', mimeType: 'text/csv', buffer: Buffer.from(csv) });
    await page.getByLabel('Colonne cible').selectOption('target');
    await page.getByLabel('Type de tâche').selectOption('classification');
    const configuredResponse = page.waitForResponse(response => response.url().endsWith('/api/config') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Valider et explorer' }).click();
    const configured = await configuredResponse;
    assert.equal(configured.status(), 200, await configured.text());
    facts.standard_config_status = configured.status();
    facts.session_id = (await page.evaluate(() => JSON.parse(sessionStorage.getItem('autoprepa.workflow.v1')))).dataset.session_id;
    await page.getByRole('heading', { name: 'Inventaire des features' }).waitFor();
    await page.screenshot({ path: path.join(evidence, '01-import-analysis.png'), fullPage: true });

    await page.waitForLoadState('networkidle');
    const recommendationsResponse = page.waitForResponse(response => response.url().endsWith('/api/analyze') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Voir les recommandations' }).click();
    const recommendations = await recommendationsResponse;
    assert.equal(recommendations.status(), 200, await recommendations.text());
    await page.getByRole('button', { name: 'Configurer le pipeline' }).click();
    await page.getByRole('button', { name: 'Configurer les variables créées' }).click();
    await page.getByRole('button', { name: 'Vérifier la sélection et exécuter' }).click();
    await page.getByRole('button', { name: 'Calculer l’aperçu de sélection' }).click();
    await page.getByLabel(/Je confirme la sélection/).check();
    const processingResponse = page.waitForResponse(response => response.url().endsWith('/api/preprocess') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Exécuter le prétraitement' }).click();
    const processing = await processingResponse;
    assert.equal(processing.status(), 200, await processing.text());
    const processed = await processing.json();
    facts.processing_status = processing.status();
    facts.processing_shapes = { input: processed.input_shape, train: processed.train_shape, test: processed.test_shape, full: processed.full_shape };
    facts.downloads = processed.downloads;
    assert.equal(processed.input_shape[0], rows);
    assert.ok(processed.downloads.includes('train') && processed.downloads.includes('test') && processed.downloads.includes('full'));
    await page.screenshot({ path: path.join(evidence, '02-processed.png'), fullPage: true });

    await page.getByText(/Validation crois.*r.sultats calcul.s/).click();
    await page.getByLabel('Plis externes').fill('2');
    await page.getByLabel('Plis internes').fill('2');
    const nestedResponse = page.waitForResponse(response => response.url().endsWith('/api/evaluate-nested') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Lancer la Nested CV' }).click();
    const nested = await nestedResponse;
    assert.equal(nested.status(), 200, await nested.text());
    facts.nested_status = nested.status();
    facts.nested_metrics = (await nested.json()).metrics;
    const [nestedDownload] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Exporter les résultats Nested CV (JSON)' }).click()]);
    assert.equal(nestedDownload.suggestedFilename(), 'nested_cv_result.json');
    await nestedDownload.saveAs(path.join(evidence, nestedDownload.suggestedFilename()));
    const reservationResponse = page.waitForResponse(response => response.url().endsWith('/api/final-partition') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Réserver le test final' }).click();
    const reservation = await reservationResponse;
    assert.equal(reservation.status(), 200, await reservation.text());
    facts.final_partition_status = reservation.status();
    const finalButton = page.getByRole('button', { name: 'Calculer une fois sur le test final' });
    facts.before_final = { enabled: await finalButton.isEnabled(), panel: await page.locator('.nested-panel').innerText() };
    const finalStarted = Date.now();
    const finalResponse = page.waitForResponse(response => response.url().endsWith('/api/evaluate-final') && response.request().method() === 'POST', { timeout: 130000 });
    await finalButton.click();
    const final = await finalResponse;
    facts.final_elapsed_ms = Date.now() - finalStarted;
    assert.equal(final.status(), 200, await final.text());
    facts.final_evaluation_status = final.status();
    facts.final_test_rows = (await final.json()).final_test_row_count;
    const [finalDownload] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Exporter le résultat final (JSON)' }).click()]);
    assert.equal(finalDownload.suggestedFilename(), 'final_holdout_result.json');
    await finalDownload.saveAs(path.join(evidence, finalDownload.suggestedFilename()));
    await page.screenshot({ path: path.join(evidence, '03-final-result.png'), fullPage: true });

    const exportsNav = page.getByRole('button', { name: /07\s+Export des r.sultats/ });
    if (await exportsNav.count()) await exportsNav.click();
    else await page.getByRole('button', { name: /Voir les exports/ }).click();
    const excelPreparation = page.waitForResponse(response => response.url().endsWith('/api/export-excel') && response.request().method() === 'POST');
    await page.getByRole('button', { name: /Préparer le dataset Excel/ }).click();
    assert.equal((await excelPreparation).status(), 200);
    const exportPanel = page.locator('.panel').filter({ has: page.getByRole('heading', { name: /Résultats et fichiers/ }) });
    const labels = await exportPanel.locator('.downloads button').allInnerTexts();
    facts.visible_export_labels = labels;
    assert.ok(labels.some(label => /Train CSV/.test(label)) && labels.some(label => /Dataset Excel/.test(label)));
    assert.equal(labels.some(label => /Provenance du train CSV/.test(label)), false);
    facts.provenance_unavailable_message = await exportPanel.getByText(/La provenance du train est indisponible/).innerText();
    assert.match(facts.provenance_unavailable_message, /aucun r.*chantillonnage/i);
    const exports = [['train', /Train CSV/], ['test', /Test CSV/], ['full', /Complet CSV/],
      ['report_xlsx', /Rapport Excel/], ['report_json', /Rapport JSON/], ['full_xlsx', /Dataset Excel/],
      ['preprocessor', /Pr.processeur des variables trait.es/]];
    for (const [kind, name] of exports) {
      const [download] = await Promise.all([page.waitForEvent('download'), exportPanel.getByRole('button', { name }).click()]);
      const filename = download.suggestedFilename();
      const file = path.join(evidence, `ui-export-${kind}-${filename}`);
      await download.saveAs(file);
      const content = await fs.readFile(file);
      facts.export_checks.push({ kind, filename, bytes: content.length });
      assert.ok(content.length > 0);
      const expectedNames = { train: 'train.csv', test: 'test.csv', full: 'full.csv', report_xlsx: 'rapport.xlsx',
        report_json: 'report.json', full_xlsx: 'dataset_transforme.xlsx', preprocessor: 'preprocesseur.joblib' };
      assert.equal(filename, expectedNames[kind]);
      if (kind.endsWith('xlsx')) assert.equal(content.subarray(0, 2).toString(), 'PK');
      if (kind === 'report_json') JSON.parse(content.toString('utf8'));
      if (['train', 'test', 'full'].includes(kind)) {
        const count = content.toString('utf8').trim().split(/\r?\n/).length - 1;
        const expected = kind === 'train' ? processed.train_shape[0] : kind === 'test' ? processed.test_shape[0] : processed.full_shape[0];
        assert.equal(count, expected, `${kind} row count mismatch`);
      }
    }
    await page.screenshot({ path: path.join(evidence, '04-step07-exports.png'), fullPage: true });
    facts.screenshots = ['01-import-analysis.png', '02-processed.png', '03-final-result.png', '04-step07-exports.png'];
    assert.deepEqual(facts.request_failures, []);
    assert.deepEqual(facts.api_statuses.filter(([status, route]) => status >= 400 && !(status === 404 && route.startsWith('/api/final-result/'))), []);
    assert.deepEqual(facts.errors, []);
    await fs.writeFile(path.join(evidence, 'standard-browser-evidence.json'), JSON.stringify(facts, null, 2));
    console.log(JSON.stringify({ evidence, facts }, null, 2));
  } catch (error) {
    facts.failure = error.stack || String(error);
    if (browser) {
      const pages = browser.contexts().flatMap(context => context.pages());
      if (pages[0]) {
        facts.failure_page = await pages[0].locator('body').innerText().catch(() => 'unavailable');
        await pages[0].screenshot({ path: path.join(evidence, 'failure.png'), fullPage: true }).catch(() => {});
      }
    }
    await fs.writeFile(path.join(evidence, 'standard-browser-evidence.json'), JSON.stringify(facts, null, 2));
    console.error(`Evidence: ${evidence}`);
    throw error;
  } finally {
    if (browser) await browser.close();
    await stop(frontend);
    await stop(backend);
  }
}

main().catch(error => { console.error(error.stack || error); process.exitCode = 1; });
