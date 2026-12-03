/** M8.2 live Edge acceptance on generated rows; no preprocessing or evaluation. */
const { chromium } = require('../../frontend/node_modules/.web-qa/node_modules/playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');

const base = 'http://127.0.0.1:8000';
const evidence = path.resolve('artifacts/m8_2_browser_2026_12_03');
const csv = ['signal,segment,target', ...Array.from({length: 72}, (_, i) =>
  `${i % 5 === 0 ? '' : i % 9},${['a', 'b', 'c'][i % 3]},${i % 2}`)].join('\n');

async function main() {
  await fs.mkdir(evidence, {recursive: true});
  const browser = await chromium.launch({executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', headless: true});
  const result = {scenarios: [], requests: [], unexpected: [], page_errors: [], failed_requests: [], http_errors: [], expected_http_errors: []};
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 900}, reducedMotion: 'reduce'});
    page.setDefaultTimeout(150000);
    page.on('pageerror', error => result.page_errors.push(error.message));
    page.on('requestfailed', request => result.failed_requests.push([request.url(), request.failure()?.errorText]));
    page.on('response', response => {if (response.status() >= 400) {
      (response.status() === 503 && response.url().endsWith('/api/pipeline-explanation') ? result.expected_http_errors : result.http_errors)
        .push([response.status(), response.url()]);
    }});
    page.on('request', request => {
      if (request.url().endsWith('/api/pipeline-explanation')) result.requests.push(request.postDataJSON());
      if (/\/api\/(preprocess|evaluate|evaluate-final|evaluate-nested)/.test(request.url())) result.unexpected.push(request.url());
    });
    await page.goto(base);
    await page.waitForLoadState('networkidle');
    const upload = page.waitForResponse(r => r.url().includes('/api/upload') && r.request().method() === 'POST');
    await page.getByLabel('Fichier source', {exact: true}).setInputFiles({name: 'm82-controlled.csv', mimeType: 'text/csv', buffer: Buffer.from(csv)});
    const uploaded = await upload;
    assert.equal(uploaded.status(), 200);
    const identity = await uploaded.json();
    await page.getByLabel('Colonne cible').selectOption('target');
    await page.locator('label').filter({hasText: 'Type de tâche'}).locator('select').selectOption('classification');
    await page.getByRole('button', {name: 'Valider et explorer'}).click();
    await page.getByRole('heading', {name: 'Inventaire des features'}).waitFor();
    await page.getByRole('button', {name: 'Voir les recommandations'}).click();
    await page.getByRole('heading', {name: 'Choix par feature'}).waitFor();
    await page.getByRole('button', {name: 'Configurer le pipeline'}).click();
    await page.getByRole('heading', {name: 'Explication du pipeline'}).waitFor();
    assert.equal(result.requests.length, 0);
    await page.getByText('Configurer plusieurs opérations par variable', {exact: true}).click();
    await page.getByLabel('Variable à configurer').selectOption('signal');
    await page.locator('.step-controls summary[title^="missing /"]').click();
    await page.getByLabel('Action pour missing').selectOption('MEDIAN');
    await page.getByRole('button', {name: 'Appliquer l’étape missing'}).click();
    await page.getByRole('heading', {name: 'Explication du pipeline'}).waitFor();
    const deterministicPromise = page.waitForResponse(r => r.url().endsWith('/api/pipeline-explanation') && r.request().method() === 'POST');
    await page.getByRole('button', {name: 'Expliquer la configuration'}).click();
    await page.getByRole('button', {name: 'Analyse en cours…'}).waitFor();
    const deterministicResponse = await deterministicPromise;
    assert.equal(deterministicResponse.status(), 200, await deterministicResponse.text());
    const deterministic = await deterministicResponse.json();
    assert.equal(deterministic.dataset_fingerprint, identity.dataset_fingerprint);
    assert.equal(deterministic.interpretation.status, 'disabled');
    assert.ok(deterministic.operations.some(op => op.action === 'MEDIAN' && op.certainty === 'configured'));
    assert.ok(deterministic.operations.some(op => op.certainty === 'fit_dependent'));
    assert.deepEqual(deterministic.operations.map(op => op.position), [...deterministic.operations.map(op => op.position)].sort((a,b) => a-b));
    assert.equal(result.requests.length, 1);
    assert.equal(result.requests[0].interpret, false);
    await page.getByText('opérations décrites dans l’ordre du moteur', {exact: false}).waitFor();
    assert.equal(await page.locator('.pipeline-explanation-report li').count(), deterministic.operations.length);
    await page.screenshot({path: path.join(evidence, 'deterministic.png'), fullPage: true});
    result.deterministic = {operation_count: deterministic.operations.length, actions: deterministic.operations.map(op => op.action),
      certainty: deterministic.operations.map(op => op.certainty), findings: deterministic.findings};
    result.scenarios.push('real configured median imputation and fit-dependent operations rendered in engine order');
    if (process.env.QA_SKIP_OLLAMA !== '1') {
      const llmPromise = page.waitForResponse(r => r.url().endsWith('/api/pipeline-explanation') && r.request().method() === 'POST');
      await page.getByRole('button', {name: 'Interpréter avec Ollama local'}).click();
      const llmResponse = await llmPromise;
      assert.equal(llmResponse.status(), 200, await llmResponse.text());
      const llm = await llmResponse.json();
      assert.deepEqual(llm.operations, deterministic.operations);
      assert.deepEqual(llm.findings, deterministic.findings);
      if (llm.interpretation.status === 'completed')
        assert.deepEqual(llm.interpretation.items.map(item => item.operation_id), deterministic.operations.slice(0, 12).map(op => op.id));
      result.ollama = {status: llm.interpretation.status, model: llm.interpretation.model, item_count: llm.interpretation.items.length,
        message: llm.interpretation.message};
      await page.screenshot({path: path.join(evidence, 'ollama.png'), fullPage: true});
      result.scenarios.push('real local Ollama response preserves deterministic plan');
    }
    await page.route('**/api/pipeline-explanation', route => route.fulfill({status: 200, contentType: 'application/json',
      body: JSON.stringify({...deterministic, findings: [
        {kind: 'confirmed', code: 'selection_overlap', message: 'Une variable est incluse et exclue de la sélection.'},
        {kind: 'contextual', code: 'encoding_leakage', message: 'Vérifier la validation hors pli.'}]})}));
    await page.getByRole('button', {name: 'Expliquer la configuration'}).click();
    await page.getByText('Problème de configuration', {exact: false}).waitFor();
    await page.getByText('Point à vérifier', {exact: false}).waitFor();
    result.scenarios.push('intercepted confirmed and contextual concerns are visually distinct');
    await page.unroute('**/api/pipeline-explanation');
    await page.route('**/api/pipeline-explanation', route => route.fulfill({status: 200, contentType: 'application/json',
      body: JSON.stringify({...deterministic, operations: []})}));
    await page.getByRole('button', {name: 'Expliquer la configuration'}).click();
    await page.getByText('0 opérations décrites', {exact: false}).waitFor();
    await page.unroute('**/api/pipeline-explanation');
    await page.route('**/api/pipeline-explanation', route => route.fulfill({status: 503, contentType: 'application/json',
      body: JSON.stringify({detail: 'Explication temporairement indisponible.'})}));
    await page.getByRole('button', {name: 'Expliquer la configuration'}).click();
    await page.getByRole('alert').waitFor();
    assert.equal(await page.getByText('0 opérations décrites', {exact: false}).count(), 1);
    await page.screenshot({path: path.join(evidence, 'empty-error.png'), fullPage: true});
    result.scenarios.push('intercepted empty and error responses leave panel usable');
    await page.unroute('**/api/pipeline-explanation');
    await page.getByRole('button', {name: 'Configurer les variables créées'}).click();
    await page.getByRole('heading', {name: 'Feature Engineering'}).waitFor();
    result.scenarios.push('workflow continues without processing or evaluation');
    assert.deepEqual(result.unexpected, []);
    assert.deepEqual(result.page_errors, []);
    assert.deepEqual(result.failed_requests, []);
    assert.deepEqual(result.http_errors, []);
  } catch (error) {
    result.failure = error.stack || String(error);
    throw error;
  } finally {
    await fs.writeFile(path.join(evidence, 'result.json'), JSON.stringify(result, null, 2));
    await browser.close();
    console.log(JSON.stringify(result, null, 2));
  }
}
main().catch(() => process.exitCode = 1);
