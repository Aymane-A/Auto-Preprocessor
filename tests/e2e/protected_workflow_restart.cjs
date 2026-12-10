const assert = require('node:assert/strict');
const { spawn, execFileSync } = require('node:child_process');
const fs = require('node:fs/promises');
const net = require('node:net');
const os = require('node:os');
const path = require('node:path');
const { chromium } = require('../../frontend/node_modules/.web-qa/node_modules/playwright');

const repo = path.resolve(__dirname, '../..');
const python = process.env.PYTHON || 'python';
const edge = process.env.EDGE_PATH || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const evidence = path.join(os.tmpdir(), `autoprepa-browser-evidence-${Date.now()}`);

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

function hasSentinel(kind, data, evidence) {
  if (kind === 'report_xlsx' || kind === 'full_xlsx') {
    const saved = path.join(evidence, `${kind}.xlsx`);
    require('node:fs').writeFileSync(saved, data);
    const probe = "import sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); sys.stdout.write('1' if any(b'PROTECTED_SENTINEL_' in z.read(n) for n in z.namelist() if n.endswith('.xml')) else '0')";
    return execFileSync(python, ['-c', probe, saved], { encoding: 'utf8' }).trim() === '1';
  }
  return data.includes(Buffer.from('PROTECTED_SENTINEL_'));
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
    try { const response = await fetch(url); if (response.ok) return; } catch {}
    await new Promise(resolve => setTimeout(resolve, 250));
  }
  throw new Error(`Server did not become ready: ${url}`);
}

async function readProtectedState(page, base, sessionId) {
  const statuses = [];
  for (let attempt = 0; attempt < 20; attempt++) {
    const response = await page.request.get(`${base}/api/protected/state/${sessionId}`);
    statuses.push(response.status());
    if (response.status() === 200) return { state: await response.json(), statuses };
    if (response.status() !== 409) throw new Error(`Protected state returned HTTP ${response.status()}: ${await response.text()}`);
    await page.waitForTimeout(250);
  }
  throw new Error(`Protected state stayed busy: ${statuses.join(',')}`);
}

async function main() {
  await fs.mkdir(evidence, { recursive: true });
  const backendPort = await freePort();
  const frontendPort = 5173;
  const base = `http://127.0.0.1:${backendPort}`;
  const web = `http://localhost:${frontendPort}`;
  const storage = path.join(evidence, 'persistent-store');
  const backendEnv = { ...process.env, AUTOPREP_DATA_DIR: storage, PYTHONPATH: repo };
  const frontendEnv = { ...process.env, VITE_API_URL: base };
  let backend;
  let frontend;
  let browser;
  const facts = { backend_restarts: 0, api_statuses: [], screenshots: [], leaked_sentinels: [], errors: [] };
  const rows = 80;
  const csv = ['signal,time,target,protected_marker', ...Array.from({ length: rows }, (_, index) => {
    const time = new Date(Date.UTC(2025, 0, 1 + index)).toISOString().slice(0, 10);
    const signal = index >= 72 ? `PROTECTED_SENTINEL_SIGNAL_${index}` : String(index % 9);
    const marker = index >= 72 ? `PROTECTED_SENTINEL_LABEL_${index}` : '';
    return `${signal},${time},${index % 4 === 0 ? 1 : 0},${marker}`;
  })].join('\n');
  const launchBackend = async () => {
    backend = start(python, ['-m', 'uvicorn', 'api_server:app', '--host', '127.0.0.1', '--port', String(backendPort), '--log-level', 'info'], backendEnv, repo);
    await waitFor(`${base}/api/capabilities`, backend);
    facts.backend_restarts++;
  };
  try {
    await launchBackend();
    frontend = start(process.execPath, ['node_modules/vite/bin/vite.js', '--host', 'localhost', '--port', String(frontendPort), '--strictPort'], frontendEnv, path.join(repo, 'frontend'));
    await waitFor(web, frontend);
    browser = await chromium.launch({ executablePath: edge, headless: true });
    const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, acceptDownloads: true });
    const page = await context.newPage();
    page.setDefaultTimeout(20000);
    page.on('pageerror', error => facts.errors.push(error.message));
    page.on('console', message => {
      if (message.type() === 'error' && !message.text().startsWith('Failed to load resource:'))
        facts.errors.push(`console: ${message.text()}`);
    });
    page.on('request', request => { if (request.url().includes('/api/')) console.log('API request', request.method(), request.url()); });
    page.on('response', response => { if (response.url().includes('/api/')) facts.api_statuses.push([response.status(), new URL(response.url()).pathname]); });
    await page.goto(web);
    await page.waitForLoadState('networkidle');
    facts.initial_controls = await page.locator('input,select,button').evaluateAll(nodes => nodes.map(node => ({ tag: node.tagName, type: node.type || '', text: node.innerText || '', aria: node.getAttribute('aria-label') || '', label: node.closest('label')?.innerText || '' })));
    await page.screenshot({ path: path.join(evidence, '00-initial.png'), fullPage: true });
    console.log('Browser opened; controls:', facts.initial_controls.map(control => `${control.tag}:${control.type}:${control.aria || control.label || control.text}`).join(' | '));
    await page.locator('input[type="checkbox"]').first().check();
    await page.locator('input[type="file"]').setInputFiles({ name: 'protected-synthetic.csv', mimeType: 'text/csv', buffer: Buffer.from(csv) });
    await page.waitForTimeout(1500);
    console.log('Upload state:', facts.api_statuses, (await page.locator('body').innerText()).slice(-900));
    await page.getByLabel('Colonne cible').selectOption('target');
    await page.locator('label').filter({ hasText: 'Type de tâche' }).locator('select').selectOption('classification');
    await page.getByLabel('Découpage final').selectOption('time');
    await page.getByLabel('Colonne de date').selectOption('time');
    const configResponse = page.waitForResponse(response => response.url().endsWith('/api/config') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Valider et explorer' }).click();
    console.log('Protected import submitted.');
    const configured = await configResponse;
    console.log('Configuration response', configured.status(), await configured.text());
    assert.equal(configured.status(), 200);
    const heading = page.getByRole('heading', { name: 'Inventaire des features' });
    await heading.waitFor();
    const stateSaved = await page.evaluate(() => JSON.parse(sessionStorage.getItem('autoprepa.workflow.v1')));
    facts.session_id = stateSaved.dataset.session_id;
    facts.dataset_fingerprint = stateSaved.dataset.dataset_fingerprint;
    facts.reservation_rows = stateSaved.reservation.final_test_positions.length;
    assert.equal(Math.min(...stateSaved.reservation.final_test_positions) >= 72, true);
    await page.screenshot({ path: path.join(evidence, '01-reserved.png'), fullPage: true });

    await page.waitForLoadState('networkidle');
    const recommendationsResponse = page.waitForResponse(response => response.url().endsWith('/api/analyze') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Voir les recommandations' }).click();
    const recommendations = await recommendationsResponse;
    assert.equal(recommendations.status(), 200, await recommendations.text());
    await page.getByRole('button', { name: 'Configurer le pipeline' }).waitFor();
    await page.getByRole('button', { name: 'Configurer le pipeline' }).click();
    await page.getByRole('button', { name: 'Configurer les variables créées' }).click();
    await page.getByRole('button', { name: 'Vérifier la sélection et exécuter' }).click();
    await page.getByLabel('Part du test interne (%)').fill('30');
    assert.match(await page.locator('body').innerText(), /Ce découpage concerne uniquement les données de développement pour les exports train\/test/);
    assert.match(await page.locator('body').innerText(), /Le découpage interne est aléatoire \(stratifié pour la classification\)/);
    await page.getByLabel(/Gestion du déséquilibre/).selectOption('random_over');
    await page.getByRole('button', { name: 'Calculer l’aperçu de sélection' }).click();
    await page.getByLabel(/Je confirme la sélection/).check();
    const processResponse = page.waitForResponse(response => response.url().endsWith('/api/process-development') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Exécuter le prétraitement' }).click();
    const processed = await processResponse;
    assert.equal(processed.request().postDataJSON().options.test_size_pct, 30);
    facts.internal_test_size_pct = 30;
    console.log('Development processing returned', processed.status());
    assert.equal(processed.status(), 200, await processed.text());
    const processedBody = await processed.json();
    facts.processing_rows = processedBody.input_shape[0];
    facts.processing_train_rows = processedBody.train_shape[0];
    facts.processing_test_rows = processedBody.test_shape[0];
    facts.processing_full_rows = processedBody.full_shape[0];
    facts.imbalance_method = processedBody.imbalance?.method ?? 'none';
    facts.synthetic_rows = Math.max(processedBody.imbalance?.synthetic_rows ?? 0,
      processedBody.imbalance?.duplicated_rows ?? 0,
      processedBody.imbalance?.provenance?.marked_rows ?? 0);
    assert.equal(facts.imbalance_method, 'random_over');
    assert.ok(facts.synthetic_rows > 0, 'Random oversampling did not create training rows.');
    assert.equal(processedBody.scope, 'development');
    assert.equal(processedBody.dataset_fingerprint, facts.dataset_fingerprint);
    facts.development_dataset_fingerprint = processedBody.development_dataset_fingerprint;
    await page.screenshot({ path: path.join(evidence, '02-processed.png'), fullPage: true });

    const unauthorized = await page.request.post(`${base}/api/evaluate-final`, { data: {
      session_id: facts.session_id, dataset_fingerprint: facts.dataset_fingerprint,
      family: 'logistic', outer_folds: 2, inner_folds: 2, time_column: 'time', time_gap_rows: 0,
      options: { selection_method: 'variance', outlier_method: 'none' }, protocol: stateSaved.finalProtocol,
    } });
    assert.equal(unauthorized.status(), 409);
    facts.final_before_freeze_status = unauthorized.status();

    await page.getByText('Validation croisée imbriquée · résultats calculés', { exact: true }).click();
    await page.getByLabel('Plis externes').fill('2');
    await page.getByLabel('Plis internes').fill('2');
    const selectResponse = page.waitForResponse(response => response.url().endsWith('/api/protected/model-selection'));
    await page.getByRole('button', { name: 'Sélectionner le modèle sur le développement' }).click();
    const selected = await selectResponse;
    console.log('Model selection returned', selected.status());
    assert.equal(selected.status(), 200, await selected.text());
    const freezeResponse = page.waitForResponse(response => response.url().endsWith('/api/protected/freeze'));
    await page.getByRole('button', { name: 'Figer la configuration' }).click();
    assert.equal((await freezeResponse).status(), 200);
    console.log('Configuration frozen.');
    await page.getByRole('button', { name: 'Configuration figée' }).waitFor();
    await page.screenshot({ path: path.join(evidence, '03-frozen.png'), fullPage: true });

    await page.reload();
    await page.getByText(/Validation crois.*r.sultats calcul.s/).click();
    facts.after_reload_panel = await page.locator('.nested-panel').innerText();
    facts.after_reload_buttons = await page.locator('.nested-panel button').allInnerTexts();
    await page.screenshot({ path: path.join(evidence, '04-reloaded-debug.png'), fullPage: true });
    console.log('After reload nested state:', facts.after_reload_buttons, facts.after_reload_panel.slice(-1200));
    await page.getByRole('button', { name: 'Configuration figée' }).waitFor();
    facts.reload_restored = true;
    await page.screenshot({ path: path.join(evidence, '04-reloaded.png'), fullPage: true });
    await page.waitForLoadState('networkidle');
    const sid = facts.session_id;
    const request = await page.evaluate(() => {
      const saved = JSON.parse(sessionStorage.getItem('autoprepa.workflow.v1'));
      return { session_id: saved.dataset.session_id, dataset_fingerprint: saved.dataset.dataset_fingerprint };
    });
    await page.waitForLoadState('networkidle');
    const beforeRead = await readProtectedState(page, base, sid);
    const remoteBefore = beforeRead.state;
    facts.before_restart_state_statuses = beforeRead.statuses;
    assert.equal(remoteBefore.processed, true);
    assert.equal(remoteBefore.evaluation_status, 'NOT_STARTED');
    await stop(backend);
    await launchBackend();
    await page.reload();
    await page.getByText('Validation croisée imbriquée · résultats calculés', { exact: true }).click();
    await page.getByRole('button', { name: 'Configuration figée' }).waitFor();
    await page.waitForLoadState('networkidle');
    const afterRead = await readProtectedState(page, base, sid);
    const remoteAfter = afterRead.state;
    facts.after_restart_state_statuses = afterRead.statuses;
    assert.equal(remoteAfter.evaluation_status, 'NOT_STARTED');
    assert.ok(remoteAfter.selection && remoteAfter.frozen);
    facts.restart_restored = true;
    await page.screenshot({ path: path.join(evidence, '05-restarted.png'), fullPage: true });

    const finalResponse = page.waitForResponse(response => response.url().endsWith('/api/evaluate-final') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Calculer une fois sur le test final' }).click();
    const final = await finalResponse;
    assert.equal(final.status(), 200, await final.text());
    facts.final_result = await final.json();
    const repeated = await page.request.post(`${base}/api/evaluate-final`, { data: await final.request().postDataJSON() });
    assert.equal(repeated.status(), 409);
    facts.second_evaluation_status = repeated.status();
    await page.screenshot({ path: path.join(evidence, '06-final.png'), fullPage: true });
    await page.getByRole('button', { name: /Voir les exports/ }).click();
    await page.getByRole('heading', { name: /R.sultats et fichiers/ }).waitFor();
    const excelPreparation = page.waitForResponse(response => response.url().endsWith('/api/export-excel') && response.request().method() === 'POST');
    await page.getByRole('button', { name: /Pr.parer le dataset Excel/ }).click();
    const excelPrepared = await excelPreparation;
    facts.excel_prepare_status = excelPrepared.status();
    assert.equal(excelPrepared.status(), 200, await excelPrepared.text());
    facts.export_checks = [];
    const exportButtons = [
      ['train', /Train CSV/], ['test', /Test CSV/], ['full', /Complet CSV/],
      ['train_provenance', /Provenance du train CSV/], ['report_xlsx', /Rapport Excel/],
      ['report_json', /Rapport JSON/], ['full_xlsx', /Dataset Excel/],
      ['preprocessor', /Pr.processeur des variables trait.es/],
    ];
    const exportPanel = page.locator('.panel').filter({ has: page.getByRole('heading', { name: /R.sultats et fichiers/ }) });
    facts.visible_export_labels = await exportPanel.locator('.downloads button').allInnerTexts();
    for (const [kind, label] of exportButtons) {
      const button = exportPanel.getByRole('button', { name: label });
      assert.equal(await button.count(), 1, `Missing Step 07 UI control for ${kind}: ${facts.visible_export_labels.join(' | ')}`);
      const [download] = await Promise.all([page.waitForEvent('download'), button.click()]);
      const filename = download.suggestedFilename();
      const saved = path.join(evidence, `ui-export-${kind}-${filename}`);
      await download.saveAs(saved);
      const data = await fs.readFile(saved);
      facts.export_checks.push({ kind, status: 'downloaded', filename, bytes: data.length });
      const expectedNames = { train: 'train.csv', test: 'test.csv', full: 'full.csv',
        train_provenance: 'train_provenance.csv', report_xlsx: 'rapport.xlsx', report_json: 'report.json',
        full_xlsx: 'dataset_transforme.xlsx', preprocessor: 'preprocesseur.joblib' };
      assert.equal(filename, expectedNames[kind]);
      assert.equal(hasSentinel(kind, data, evidence), false, `${kind} leaked a sentinel`);
      if (['train', 'test', 'full', 'train_provenance'].includes(kind)) {
        const dataRows = data.toString('utf8').trim().split(/\r?\n/).length - 1;
        const expected = kind === 'train' ? facts.processing_train_rows
          : kind === 'train_provenance' ? facts.synthetic_rows
          : kind === 'test' ? facts.processing_test_rows : facts.processing_full_rows;
        assert.equal(dataRows, expected, `${kind} export row count mismatch`);
        facts.export_rows ??= {};
        facts.export_rows[kind] = dataRows;
      }
    }
    facts.screenshots = ['00-initial.png', '01-reserved.png', '02-processed.png', '03-frozen.png',
      '04-reloaded.png', '05-restarted.png', '06-final.png'];
    await fs.writeFile(path.join(evidence, 'e2e-evidence.json'), JSON.stringify(facts, null, 2));
    console.log(JSON.stringify({ evidence, facts }, null, 2));
    assert.deepEqual(facts.errors, []);
  } finally {
    if (browser) await browser.close();
    await stop(frontend);
    await stop(backend);
  }
}

main().catch(error => { console.error(error.stack || error); process.exitCode = 1; });
