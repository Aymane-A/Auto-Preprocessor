/** Live M7, CV, MLflow and protected-final browser checks on generated data. */
const { chromium } = require('../../frontend/node_modules/.web-qa/node_modules/playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');

const evidence = path.resolve('artifacts/post_release_browser_2026_11_30');
const base = 'http://127.0.0.1:8000';
const csv = ['signal,segment,group,target', ...Array.from({ length: 72 }, (_, i) =>
  `${i % 9 + (i % 3) / 10},${['A', 'B', 'C'][i % 3]},g${Math.floor(i / 6)},${i % 2}`)].join('\n');
const skipCompleted = process.env.QA_SKIP_COMPLETED === '1';
const onlyProtected = process.env.QA_ONLY_PROTECTED === '1';
const onlyM7 = process.env.QA_ONLY_M7 === '1';
const onlyKnn = process.env.QA_ONLY_KNN === '1';
const onlyProtectedForm = process.env.QA_ONLY_PROTECTED_FORM === '1';

async function importAndConfigure(page, protectedMode) {
  await page.goto(base);
  await page.waitForLoadState('networkidle');
  if (protectedMode) await page.getByLabel('Étude protégée : réserver le test final avant l’exploration').check();
  const upload = page.waitForResponse(response => response.url().includes('/api/upload') && response.request().method() === 'POST');
  await page.getByLabel('Fichier source', { exact: true }).setInputFiles({ name: 'controlled-evaluation.csv', mimeType: 'text/csv', buffer: Buffer.from(csv) });
  const uploaded = await upload;
  assert.equal(uploaded.status(), 200);
  const identity = await uploaded.json();
  assert.equal(identity.protected, protectedMode);
  await page.getByLabel('Colonne cible').selectOption('target');
  if (protectedMode && onlyProtectedForm) {
    assert.equal(await page.getByRole('button', { name: 'Valider et explorer' }).isDisabled(), true);
    await page.getByText('Choisissez explicitement « Classification » ou « Régression »', { exact: false }).waitFor();
  }
  if (protectedMode) await page.locator('label').filter({ hasText: 'Type de tâche' }).locator('select').selectOption('classification');
  if (protectedMode && onlyProtectedForm) assert.equal(await page.getByRole('button', { name: 'Valider et explorer' }).isDisabled(), false);
  const configuredPromise = page.waitForResponse(response => response.url().endsWith('/api/config') && response.request().method() === 'POST');
  await page.getByRole('button', { name: 'Valider et explorer' }).click();
  const configured = await configuredPromise;
  assert.equal(configured.status(), 200, await configured.text());
  await page.getByRole('heading', { name: 'Inventaire des features' }).waitFor();
  return identity;
}

async function toEvaluation(page) {
  await page.getByRole('button', { name: 'Voir les recommandations' }).click();
  await page.getByRole('heading', { name: 'Choix par feature' }).waitFor();
  await page.getByRole('button', { name: 'Configurer le pipeline' }).click();
  await page.getByRole('heading', { name: 'Assistant d’encodage local' }).waitFor();
}

async function main() {
  await fs.mkdir(evidence, { recursive: true });
  const browser = await chromium.launch({ executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', headless: true });
  const findings = { passed: [], http_errors: [], page_errors: [], failed_requests: [], run_ids: {} };
  const newPage = async () => {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, acceptDownloads: true, reducedMotion: 'reduce' });
    page.setDefaultTimeout(150000);
    page.on('pageerror', error => findings.page_errors.push(error.message));
    page.on('requestfailed', request => findings.failed_requests.push([request.url(), request.failure()?.errorText]));
    page.on('response', response => { if (response.status() >= 400) findings.http_errors.push([response.status(), response.url()]); });
    return page;
  };
  try {
    if (!onlyProtected) {
    const page = await newPage();
    await importAndConfigure(page, false);
    await toEvaluation(page);
    if (!skipCompleted) {
    const eligible = page.getByLabel('Quelle variable souhaitez-vous examiner ?');
    await eligible.selectOption('segment');
    await page.getByRole('button', { name: 'Ajouter à l’analyse' }).click();
    const advicePromise = page.waitForResponse(response => response.url().includes('/api/encoding-assistant/recommend'));
    await page.getByRole('button', { name: 'Analyser l’encodage' }).click();
    const advice = await advicePromise;
    findings.m7_http_status = advice.status();
    if (advice.status() === 200) {
      await page.getByText('Conseil 1 sur 1', { exact: false }).waitFor();
      findings.passed.push('real Ollama advice rendered in browser');
      await page.screenshot({ path: path.join(evidence, '07-m7-advice.png'), fullPage: true });
      if (onlyM7) {
        await page.getByRole('checkbox', { name: /J’ai examiné les risques/ }).check();
        await page.getByRole('button', { name: 'Ajouter au pipeline' }).click();
        await page.getByText('Choix configuré. L’exécution du pipeline confirmera la transformation.').waitFor();
        findings.passed.push('M7 approval and explicit pipeline configuration');
        await page.screenshot({ path: path.join(evidence, '07-m7-approved.png'), fullPage: true });
        return;
      }
    }
    }
    await page.getByRole('button', { name: 'Configurer les variables créées' }).click();
    await page.getByRole('button', { name: 'Vérifier la sélection et exécuter' }).click();
    if (onlyKnn) {
      await page.getByText('Validation croisée des mises à l’échelle', { exact: true }).click();
      await page.getByLabel('Modèle de validation').selectOption('knn');
      await page.getByText('Réglages KNN', { exact: true }).waitFor();
      await page.getByText('Validation croisée imbriquée · résultats calculés', { exact: true }).click();
      await page.getByLabel('Modèle Nested CV', { exact: true }).selectOption('knn');
      await page.getByText('Réglages KNN · classification', { exact: true }).waitFor();
      findings.passed.push('project KNN model controls in ordinary and Nested CV');
      await page.screenshot({ path: path.join(evidence, '11-knn-controls.png'), fullPage: true });
      return;
    }

    if (!skipCompleted) {
    await page.getByText('Validation croisée des mises à l’échelle', { exact: true }).click();
    await page.getByLabel('Modèle de validation').selectOption('decision_tree');
    await page.getByLabel('Nombre de plis').fill('2');
    const ordinaryTracking = page.getByLabel('Enregistrer les métriques dans MLflow (facultatif)').first();
    assert.equal(await ordinaryTracking.isChecked(), false);
    await ordinaryTracking.check();
    const ordinaryPromise = page.waitForResponse(response => response.url().endsWith('/api/evaluate') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Comparer par validation croisée' }).click();
    const ordinary = await ordinaryPromise;
    assert.equal(ordinary.status(), 200, await ordinary.text());
    const ordinaryResult = await ordinary.json();
    assert.equal(ordinaryResult.tracking.status, 'logged');
    assert.ok(ordinaryResult.tracking.run_id);
    findings.run_ids.ordinary = ordinaryResult.tracking.run_id;
    findings.passed.push('ordinary CV and real MLflow status/run ID');
    await page.screenshot({ path: path.join(evidence, '08-ordinary-cv.png'), fullPage: true });
    }

    await page.getByText('Validation croisée imbriquée · résultats calculés', { exact: true }).click();
    await page.getByLabel('Modèle Nested CV', { exact: true }).selectOption('decision_tree');
    await page.getByLabel('Plis externes').fill('2');
    await page.getByLabel('Plis internes').fill('2');
    await page.getByLabel('Stratégie de validation').selectOption('group');
    await page.getByLabel('Colonne de groupe').selectOption('group');
    const nestedTracking = page.getByLabel('Enregistrer les métriques dans MLflow (facultatif)').last();
    assert.equal(await nestedTracking.isChecked(), false);
    await nestedTracking.check();
    const nestedPromise = page.waitForResponse(response => response.url().endsWith('/api/evaluate-nested') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Lancer la Nested CV' }).click();
    const nested = await nestedPromise;
    assert.equal(nested.status(), 200, await nested.text());
    const nestedResult = await nested.json();
    assert.equal(nestedResult.split_mode, 'group');
    assert.equal(nestedResult.tracking.status, 'logged');
    assert.ok(nestedResult.tracking.run_id);
    for (const fold of nestedResult.outer_folds) {
      const trainGroups = new Set(fold.train_row_positions.map(position => Math.floor(position / 6)));
      const validationGroups = new Set(fold.validation_row_positions.map(position => Math.floor(position / 6)));
      assert.ok([...trainGroups].every(group => !validationGroups.has(group)));
      assert.ok(!fold.selected_features.includes('group'));
    }
    findings.run_ids.nested = nestedResult.tracking.run_id;
    findings.passed.push('group-aware Nested CV isolation and real MLflow status/run ID');
    await page.screenshot({ path: path.join(evidence, '09-group-nested.png'), fullPage: true });
    }

    const protectedPage = await newPage();
    const identity = await importAndConfigure(protectedPage, true);
    if (onlyProtectedForm) {
      findings.passed.push('protected import requires explicit task before reservation');
      await protectedPage.screenshot({ path: path.join(evidence, '12-protected-form.png'), fullPage: true });
      return;
    }
    await toEvaluation(protectedPage);
    await protectedPage.getByRole('button', { name: 'Configurer les variables créées' }).click();
    await protectedPage.getByRole('button', { name: 'Vérifier la sélection et exécuter' }).click();
    await protectedPage.getByText('Validation croisée imbriquée · résultats calculés', { exact: true }).click();
    await protectedPage.getByLabel('Modèle Nested CV', { exact: true }).selectOption('decision_tree');
    await protectedPage.getByLabel('Plis externes').fill('2');
    await protectedPage.getByLabel('Plis internes').fill('2');
    await protectedPage.getByLabel('Enregistrer les métriques dans MLflow (facultatif)').last().check();
    const finalPromise = protectedPage.waitForResponse(response => response.url().endsWith('/api/evaluate-final') && response.request().method() === 'POST');
    await protectedPage.getByRole('button', { name: 'Calculer une fois sur le test final' }).click();
    const finalResponse = await finalPromise;
    assert.equal(finalResponse.status(), 200, await finalResponse.text());
    const finalResult = await finalResponse.json();
    assert.equal(finalResult.status, 'completed');
    assert.equal(finalResult.tracking.status, 'logged');
    assert.ok(finalResult.tracking.run_id);
    assert.equal(await protectedPage.getByRole('button', { name: 'Calculer une fois sur le test final' }).isDisabled(), true);
    findings.run_ids.final = finalResult.tracking.run_id;
    findings.passed.push('protected reservation, one-shot final result and real MLflow status/run ID');
    const downloadPromise = protectedPage.waitForEvent('download');
    await protectedPage.getByRole('button', { name: 'Exporter le résultat final (JSON)' }).click();
    const download = await downloadPromise;
    const saved = path.join(evidence, 'final-result.json');
    await download.saveAs(saved);
    const exported = JSON.parse(await fs.readFile(saved, 'utf8'));
    assert.equal(exported.status, 'completed');
    assert.equal(exported.protocol_fingerprint, finalResult.protocol_fingerprint);
    await fs.unlink(saved);
    const stored = await protectedPage.request.get(`${base}/api/final-result/${identity.session_id}`);
    assert.equal(stored.status(), 200);
    assert.equal((await stored.json()).protocol_fingerprint, finalResult.protocol_fingerprint);
    findings.passed.push('native browser JSON download verified and final result endpoint accessible');
    await protectedPage.screenshot({ path: path.join(evidence, '10-protected-final.png'), fullPage: true });
  } catch (error) {
    findings.failure = error.stack || String(error);
    throw error;
  } finally {
    await fs.writeFile(path.join(evidence, 'evaluation-result.json'), JSON.stringify(findings, null, 2));
    await browser.close();
    console.log(JSON.stringify(findings, null, 2));
  }
}

main().catch(() => process.exitCode = 1);
