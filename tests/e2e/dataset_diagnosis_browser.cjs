/** Live M8.1 browser acceptance on generated data; no protected final evaluation. */
const { chromium } = require('../../frontend/node_modules/.web-qa/node_modules/playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');

const base = 'http://127.0.0.1:8000';
const evidence = path.resolve('artifacts/m8_1_browser_2026_12_02');
const csv = ['row_id,signal,segment,target', ...Array.from({ length: 72 }, (_, i) =>
  `${i + 1},${i % 5 === 0 ? '' : i % 9},${['A', 'B', 'C'][i % 3]},${i % 2}`)].join('\n');

async function main() {
  await fs.mkdir(evidence, { recursive: true });
  const browser = await chromium.launch({ executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', headless: true });
  const results = { scenarios: [], requests: [], responses: [], unexpected_execution: [], page_errors: [], request_failures: [], http_errors: [], expected_http_errors: [] };
  try {
    for (const protectedMode of [false, true]) {
      const requestBaseline = results.requests.length;
      const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' });
      page.setDefaultTimeout(150000);
      page.on('pageerror', error => results.page_errors.push(error.message));
      page.on('requestfailed', request => results.request_failures.push([request.url(), request.failure()?.errorText]));
      page.on('response', response => { if (response.status() >= 400) {
        const entry = [response.status(), response.url()];
        (response.status() === 503 && response.url().endsWith('/api/dataset-diagnosis') ? results.expected_http_errors : results.http_errors).push(entry);
      } });
      page.on('request', request => {
        if (request.url().endsWith('/api/dataset-diagnosis')) results.requests.push({ protectedMode, payload: request.postDataJSON() });
        if (/\/api\/(process|evaluate|evaluate-final|nested-evaluate)/.test(request.url()))
          results.unexpected_execution.push(request.url());
      });
      await page.goto(base);
      await page.waitForLoadState('networkidle');
      if (protectedMode) await page.getByLabel('Étude protégée : réserver le test final avant l’exploration').check();
      const upload = page.waitForResponse(r => r.url().includes('/api/upload') && r.request().method() === 'POST');
      await page.getByLabel('Fichier source', { exact: true }).setInputFiles({ name: 'm81-controlled.csv', mimeType: 'text/csv', buffer: Buffer.from(csv) });
      const uploaded = await upload;
      assert.equal(uploaded.status(), 200);
      const identity = await uploaded.json();
      assert.equal(identity.protected, protectedMode);
      await page.getByLabel('Colonne cible').selectOption('target');
      if (protectedMode) await page.locator('label').filter({ hasText: 'Type de tâche' }).locator('select').selectOption('classification');
      const configuration = page.waitForResponse(r => r.url().endsWith('/api/config') && r.request().method() === 'POST');
      await page.getByRole('button', { name: 'Valider et explorer' }).click();
      const configured = await configuration;
      assert.equal(configured.status(), 200, await configured.text());
      const config = await configured.json();
      await page.getByRole('heading', { name: 'Diagnostic du jeu de données' }).waitFor();
      assert.equal(results.requests.length, requestBaseline, 'panel must not auto-request diagnosis');
      assert.equal(await page.getByText('Interpréter avec Ollama local').count(), 0);
      const diagnosis = page.waitForResponse(r => r.url().endsWith('/api/dataset-diagnosis') && r.request().method() === 'POST');
      await page.getByRole('button', { name: 'Calculer le diagnostic' }).click();
      await page.getByRole('button', { name: 'Calcul en cours…' }).waitFor();
      const response = await diagnosis;
      assert.equal(response.status(), 200, await response.text());
      const report = await response.json();
      results.responses.push({ protectedMode, status: response.status(), fingerprint: report.dataset_fingerprint,
        summary: report.summary, priorities: report.findings.map(f => f.priority), basis: report.findings.map(f => f.basis),
        interpretation: report.interpretation.status, provenance: report.provenance });
      assert.equal(report.status, 'completed');
      assert.equal(report.dataset_fingerprint, identity.dataset_fingerprint);
      assert.equal(report.summary.scope, 'training');
      assert.equal(report.provenance.scope, 'training');
      assert.equal(report.interpretation.status, 'disabled');
      assert.ok(report.findings.length > 0);
      assert.ok(report.findings.some(f => f.basis === 'computed'));
      assert.ok(report.findings.some(f => f.basis === 'heuristic'));
      assert.equal(report.summary.finding_count, report.findings.length);
      assert.ok(report.summary.rows < (protectedMode ? report.provenance.development_rows : 72));
      if (protectedMode) {
        assert.equal(report.provenance.development_rows, config.reservation.development_positions.length);
        assert.ok(report.provenance.development_rows < 72);
      }
      await page.getByText('Diagnostic statistique terminé', { exact: false }).waitFor();
      assert.equal(await page.locator('.diagnosis-finding').count(), report.findings.length);
      assert.equal(await page.getByText('Signal heuristique à vérifier').count(), report.findings.filter(f => f.basis === 'heuristic').length);
      assert.equal(await page.getByText('Constat calculé').count(), report.findings.filter(f => f.basis === 'computed').length);
      assert.ok(await page.locator('.diagnosis-evidence dd').count() > 0);
      assert.equal(await page.getByRole('alert').count(), 0);
      assert.equal(results.requests.length, requestBaseline + 1);
      const lastRequest = results.requests.at(-1).payload;
      assert.equal(lastRequest.interpret, false);
      assert.equal(lastRequest.session_id, identity.session_id);
      assert.equal(lastRequest.dataset_fingerprint, identity.dataset_fingerprint);
      await page.screenshot({ path: path.join(evidence, protectedMode ? 'protected-diagnosis.png' : 'standard-diagnosis.png'), fullPage: true });
      results.scenarios.push(protectedMode ? 'protected import, reserved development-only diagnosis, no final evaluation' : 'standard import and rendered engine diagnosis');
      if (!protectedMode && process.env.QA_SKIP_OLLAMA !== '1') {
        const interpretation = page.waitForResponse(r => r.url().endsWith('/api/dataset-diagnosis') && r.request().method() === 'POST');
        await page.getByRole('button', { name: 'Interpréter avec Ollama local' }).click();
        const interpretedResponse = await interpretation;
        assert.equal(interpretedResponse.status(), 200, await interpretedResponse.text());
        const interpreted = await interpretedResponse.json();
        assert.deepEqual(interpreted.findings, report.findings);
        assert.deepEqual(interpreted.summary, report.summary);
        assert.ok(['completed', 'invalid', 'unavailable', 'error'].includes(interpreted.interpretation.status));
        if (interpreted.interpretation.status === 'completed') {
          assert.deepEqual(interpreted.interpretation.items.map(item => item.finding_id), report.findings.slice(0, 5).map(f => f.id));
        }
        results.ollama = { status: interpreted.interpretation.status, model: interpreted.interpretation.model,
          message: interpreted.interpretation.message, item_count: interpreted.interpretation.items.length };
        await page.getByText('Interprétation locale :', { exact: false }).waitFor();
        await page.screenshot({ path: path.join(evidence, 'ollama-interpretation.png'), fullPage: true });
        results.scenarios.push('real local Ollama request preserves authoritative engine findings');
      }
      if (!protectedMode) {
        await page.route('**/api/dataset-diagnosis', route => route.fulfill({ status: 200, contentType: 'application/json',
          body: JSON.stringify({ ...report, findings: [], summary: { ...report.summary, finding_count: 0, high_priority_count: 0 } }) }));
        await page.getByRole('button', { name: 'Recalculer le diagnostic' }).click();
        await page.getByText('Aucun constat ne dépasse les seuils du diagnostic.', { exact: false }).waitFor();
        assert.equal(await page.locator('.diagnosis-finding').count(), 0);
        await page.unroute('**/api/dataset-diagnosis');
        await page.route('**/api/dataset-diagnosis', route => route.fulfill({ status: 503, contentType: 'application/json',
          body: JSON.stringify({ detail: 'Diagnostic temporairement indisponible.' }) }));
        await page.getByRole('button', { name: 'Recalculer le diagnostic' }).click();
        await page.getByRole('alert').waitFor();
        assert.ok((await page.getByRole('alert').innerText()).includes('indisponible'));
        assert.equal(await page.getByText('Aucun constat ne dépasse les seuils du diagnostic.', { exact: false }).count(), 1);
        await page.screenshot({ path: path.join(evidence, 'empty-and-error-states.png'), fullPage: true });
        results.scenarios.push('intercepted empty and HTTP error responses show fallback states without losing report');
        await page.unroute('**/api/dataset-diagnosis');
      }
      await page.getByRole('button', { name: 'Voir les recommandations' }).click();
      await page.getByRole('heading', { name: 'Choix par feature' }).waitFor();
      results.scenarios.push(protectedMode ? 'protected recommendation workflow remains available' : 'standard recommendation workflow remains available');
      await page.close();
    }
    assert.deepEqual(results.page_errors, []);
    assert.deepEqual(results.request_failures, []);
    assert.deepEqual(results.http_errors, []);
    assert.deepEqual(results.unexpected_execution, []);
  } catch (error) {
    results.failure = error.stack || String(error);
    throw error;
  } finally {
    await fs.writeFile(path.join(evidence, 'result.json'), JSON.stringify(results, null, 2));
    await browser.close();
    console.log(JSON.stringify(results, null, 2));
  }
}

main().catch(() => process.exitCode = 1);
