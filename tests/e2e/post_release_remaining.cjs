/** Remaining live browser checks on generated, non-sensitive data. */
const { chromium } = require('../../frontend/node_modules/.web-qa/node_modules/playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const base = 'http://127.0.0.1:8000';
const evidence = path.resolve('artifacts/post_release_browser_2026_12_01');
const records = Array.from({length: 72}, (_, i) => ({
  signal: i % 9 + (i % 3) / 10,
  second: i % 7 + 1,
  target: i % 2,
  date: `2025-${String(Math.floor(i / 28) + 1).padStart(2, '0')}-${String(i % 28 + 1).padStart(2, '0')}`,
}));
const makeCsv = (task, missing = false) => ['signal,second,date,target', ...records.map((r, i) =>
  `${missing && i % 7 === 0 ? '' : r.signal},${r.second},${r.date},${task === 'regression' ? (r.signal * 2 + r.second) : r.target}`)].join('\n');
const result = {passed: [], requests: [], page_errors: [], failures: []};
async function session(browser, task = 'classification', missing = false) {
  const page = await browser.newPage({viewport: {width: 1440, height: 900}, acceptDownloads: true, reducedMotion: 'reduce'});
  page.setDefaultTimeout(150000);
  page.on('pageerror', e => result.page_errors.push(e.message));
  await page.goto(base);
  const upload = page.waitForResponse(r => r.url().endsWith('/api/upload') && r.request().method() === 'POST');
  await page.getByLabel('Fichier source', {exact: true}).setInputFiles({name: `${task}-${missing}.csv`, mimeType: 'text/csv', buffer: Buffer.from(makeCsv(task, missing))});
  assert.equal((await upload).status(), 200);
  await page.getByLabel('Colonne cible').selectOption('target');
  await page.locator('label').filter({hasText: 'Type de tâche'}).locator('select').selectOption(task);
  const config = page.waitForResponse(r => r.url().endsWith('/api/config') && r.request().method() === 'POST');
  await page.getByRole('button', {name: 'Valider et explorer'}).click();
  assert.equal((await config).status(), 200);
  await page.getByRole('heading', {name: 'Inventaire des features'}).waitFor();
  await page.getByRole('button', {name: 'Voir les recommandations'}).click();
  await page.getByRole('button', {name: 'Configurer le pipeline'}).click();
  await page.getByRole('heading', {name: 'Assistant d’encodage local'}).waitFor();
  return page;
}
async function toExecution(page) {
  await page.getByRole('button', {name: 'Configurer les variables créées'}).click();
  await page.getByRole('button', {name: 'Vérifier la sélection et exécuter'}).click();
}
async function checkKnn(browser, task) {
  const page = await session(browser, task);
  await toExecution(page);
  await page.getByText('Validation croisée des mises à l’échelle', {exact: true}).click();
  await page.getByLabel('Modèle de validation').selectOption('knn');
  await page.getByLabel('Comparaison KNN · nombre de voisins').fill('3');
  await page.getByLabel('Comparaison KNN · distance').selectOption('manhattan');
  await page.getByLabel('Comparaison KNN · pondération').selectOption('distance');
  await page.getByLabel('Nombre de plis').fill('2');
  const response = page.waitForResponse(r => r.url().endsWith('/api/evaluate') && r.request().method() === 'POST');
  await page.getByRole('button', {name: 'Comparer par validation croisée'}).click();
  const observed = await response;
  result.requests.push({workflow: `knn_${task}`, payload: observed.request().postDataJSON(), status: observed.status()});
  assert.equal(observed.status(), 200, await observed.text());
  const body = await observed.json();
  assert.equal(body.family, 'knn');
  assert.deepEqual(body.model_params, {n_neighbors: 3, metric: 'manhattan', weights: 'distance'});
  assert.equal(body.results[0].scores.length, 2);
  assert.ok(body.results[0].scores.every(Number.isFinite));
  await page.getByText('Réglages utilisés · 3 voisins · Manhattan · selon la distance').waitFor();
  await page.screenshot({path: path.join(evidence, `knn-${task}.png`), fullPage: true});
  result.passed.push(`live browser ${task} custom KNN CV, two scored folds and effective parameters`);
  await page.close();
}
async function checkImputer(browser) {
  const page = await session(browser, 'classification', true);
  await page.getByText('Configurer plusieurs opérations par variable', {exact: true}).click();
  await page.getByLabel('Variable à configurer').selectOption('signal');
  await page.locator('.step-controls summary[title^="missing /"]').click();
  await page.getByLabel('Action pour missing').selectOption('KNN');
  await page.getByLabel('Imputation KNN · nombre de voisins').fill('3');
  await page.getByLabel('Imputation KNN · distance').selectOption('manhattan');
  await page.getByLabel('Imputation KNN · pondération').selectOption('distance');
  await page.getByRole('button', {name: 'Appliquer l’étape missing'}).click();
  await page.getByText('Imputation KNN : signal (3, manhattan, distance)').waitFor();
  await page.screenshot({path: path.join(evidence, 'knn-imputer-config.png'), fullPage: true});
  await toExecution(page);
  const previewResponse = page.waitForResponse(r => r.url().endsWith('/api/selection-preview') && r.request().method() === 'POST');
  await page.getByRole('button', {name: 'Calculer l’aperçu de sélection'}).click();
  const previewObserved = await previewResponse;
  result.requests.push({workflow: 'knn_imputer_preview', payload: previewObserved.request().postDataJSON(), status: previewObserved.status(), response: await previewObserved.json()});
  assert.equal(previewObserved.status(), 200, JSON.stringify(result.requests.at(-1)));
  await page.getByText('Features attendues').waitFor();
  await page.getByLabel('Je confirme la sélection de variables et l’exécution sur une copie des données.').check();
  const response = page.waitForResponse(r => r.url().endsWith('/api/preprocess') && r.request().method() === 'POST');
  await page.getByRole('button', {name: 'Exécuter le prétraitement'}).click();
  const observed = await response;
  result.requests.push({workflow: 'knn_imputer',payload: observed.request().postDataJSON(),status:observed.status()});
  assert.equal(observed.status(), 200, await observed.text());
  await page.getByRole('heading', {name: 'Traitement terminé'}).waitFor();
  await page.getByRole('button', {name: 'Voir les exports'}).click();
  const report = await page.request.get(`${base}/api/report/${observed.request().postDataJSON().session_id}`);
  assert.equal(report.status(), 200);
  const body = await report.json();
  const signal = body.features.find(f => f.column === 'signal');
  assert.ok(signal);
  assert.match(JSON.stringify(signal), /KNN/);
  const waiting = page.waitForEvent('download');
  await page.getByRole('button', {name: 'Complet CSV ↓'}).click();
  await (await waiting).saveAs(path.join(evidence, 'knn-imputed.csv'));
  result.passed.push('live browser custom KNN imputer configuration, execution, report and processed CSV');
  await page.screenshot({path: path.join(evidence, 'knn-imputer-result.png'),fullPage:true});
  await page.close();
}
async function checkFeaturesAndDownloads(browser) {
  const page = await session(browser, 'classification', true);
  await page.getByRole('button', {name: 'Configurer les variables créées'}).click();
  await page.getByRole('heading', {name: 'Feature Engineering'}).waitFor();
  await page.getByLabel('Nom de sortie').fill('signal_band');
  await page.getByRole('button', {name: 'Vérifier le choix'}).click();
  await page.getByRole('button', {name: 'Ajouter la variable'}).click();
  await page.getByLabel('Que souhaitez-vous faire avec cette variable ?').selectOption('arithmetic');
  await page.getByLabel('Deuxième colonne').selectOption('second');
  await page.getByLabel('Nom de sortie').fill('signal_plus_second');
  await page.getByRole('button', {name: 'Vérifier le choix'}).click();
  await page.getByRole('button', {name: 'Ajouter la variable'}).click();
  await page.getByLabel('Que souhaitez-vous faire avec cette variable ?').selectOption('interaction');
  await page.getByLabel('Nom de sortie').fill('signal_times_second');
  await page.getByRole('button', {name: 'Vérifier le choix'}).click();
  await page.getByRole('button', {name: 'Ajouter la variable'}).click();
  await page.getByLabel('Nom de sortie').fill('signal_band');
  await page.getByRole('button', {name: 'Vérifier le choix'}).click();
  await page.getByRole('button', {name: 'Ajouter la variable'}).click();
  await page.getByText('Le nom de sortie existe déjà.').waitFor();
  await page.getByRole('button', {name: 'Modifier'}).click();
  await page.getByLabel('Nom de sortie').fill('');
  const previewResponse = page.waitForResponse(r => r.url().endsWith('/api/selection-preview') && r.request().method() === 'POST');
  await page.getByRole('button', {name: 'Aperçu sur le train'}).click();
  const preview = await previewResponse;
  result.requests.push({workflow: 'feature_preview', payload: preview.request().postDataJSON(), status: preview.status()});
  assert.equal(preview.status(), 200, await preview.text());
  const previewBody = (await preview.json()).feature_engineering;
  assert.equal(previewBody.generated.length, 3);
  for (const name of ['signal_band', 'signal_plus_second', 'signal_times_second'])
    assert.ok(previewBody.output_schema.some(x => x.includes(name)));
  await page.screenshot({path: path.join(evidence, 'feature-operations.png'), fullPage: true});
  result.passed.push('three Feature Engineering recipes, train preview and duplicate-name error');
  await page.getByRole('button', {name: 'Vérifier la sélection et exécuter'}).click();
  await page.getByRole('button', {name: 'Calculer l’aperçu de sélection'}).click();
  await page.getByText('Features attendues').waitFor();
  await page.getByLabel('Je confirme la sélection de variables et l’exécution sur une copie des données.').check();
  const runResponse = page.waitForResponse(r => r.url().endsWith('/api/preprocess') && r.request().method() === 'POST');
  await page.getByRole('button', {name: 'Exécuter le prétraitement'}).click();
  const run = await runResponse;
  result.requests.push({workflow: 'preprocess', payload: run.request().postDataJSON(), status: run.status()});
  assert.equal(run.status(), 200, await run.text());
  const execution = await run.json();
  await page.getByRole('heading', {name: 'Traitement terminé'}).waitFor();
  for (const name of ['signal_plus_second', 'signal_times_second'])
    assert.ok(execution.output_columns.some(x => x.includes(name)));
  await page.getByRole('button', {name: 'Voir les exports'}).click();
  for (const [label, filename] of [['Complet CSV ↓', 'processed.csv'], ['Rapport Excel ↓', 'report.xlsx']]) {
    const waiting = page.waitForEvent('download');
    await page.getByRole('button', {name: label}).click();
    const download = await waiting;
    await download.saveAs(path.join(evidence, filename));
    assert.ok((await fs.stat(path.join(evidence, filename))).size > 100);
  }
  await page.getByRole('button', {name: 'Préparer le dataset Excel'}).click();
  await page.getByRole('button', {name: 'Dataset Excel ↓'}).waitFor();
  const waiting = page.waitForEvent('download');
  await page.getByRole('button', {name: 'Dataset Excel ↓'}).click();
  await (await waiting).saveAs(path.join(evidence, 'processed.xlsx'));
  result.passed.push('Feature Engineering execution and CSV/XLSX browser downloads created');
  await page.screenshot({path: path.join(evidence, 'processed-exports.png'), fullPage: true});
  await page.close();
}
async function checkTimeNested(browser) {
  const page = await session(browser);
  await toExecution(page);
  await page.getByText('Validation croisée imbriquée · résultats calculés', {exact: true}).click();
  await page.getByLabel('Modèle Nested CV', {exact: true}).selectOption('decision_tree');
  await page.getByLabel('Plis externes').fill('2');
  await page.getByLabel('Plis internes').fill('2');
  await page.getByLabel('Stratégie de validation').selectOption('time');
  await page.getByLabel('Colonne temporelle').selectOption('date');
  const response = page.waitForResponse(r => r.url().endsWith('/api/evaluate-nested') && r.request().method() === 'POST');
  await page.getByRole('button', {name: 'Lancer la Nested CV'}).click();
  const observed = await response;
  result.requests.push({workflow: 'time_nested', payload: observed.request().postDataJSON(), status: observed.status()});
  assert.equal(observed.status(), 200, await observed.text());
  const body = await observed.json();
  assert.equal(body.split_mode, 'time');
  assert.equal(body.outer_folds.length, 2);
  for (const fold of body.outer_folds) {
    assert.ok(Math.max(...fold.train_row_positions) < Math.min(...fold.validation_row_positions));
    assert.ok(!fold.selected_features.includes('date'));
    assert.ok(fold.pipeline_fit_count >= 3);
  }
  await page.getByText('Validation croisée imbriquée · résultats calculés', {exact: true}).waitFor();
  await page.screenshot({path: path.join(evidence, 'time-nested.png'), fullPage: true});
  result.passed.push('time-aware Nested CV chronological outer folds, fold fits and date exclusion');
  await page.close();
}
async function main() {
  await fs.mkdir(evidence, {recursive: true});
  const browser = await chromium.launch({executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', headless: true});
  try {
    const mode = process.env.QA_MODE || 'all';
    if (['all', 'knn'].includes(mode)) { await checkKnn(browser, 'classification'); await checkKnn(browser, 'regression'); }
    if (['all', 'imputer'].includes(mode)) await checkImputer(browser);
    if (['all', 'features'].includes(mode)) await checkFeaturesAndDownloads(browser);
    if (['all', 'time'].includes(mode)) await checkTimeNested(browser);
  } catch (e) { result.failures.push(e.stack || String(e)); process.exitCode = 1; }
  finally {
    await fs.writeFile(path.join(evidence, `remaining-${process.env.QA_MODE || 'all'}.json`), JSON.stringify(result, null, 2));
    await browser.close();
    console.log(JSON.stringify(result, null, 2));
  }
}
main();
