/** Live local browser verification; data are generated in memory and never committed. */
const { chromium } = require('../../frontend/node_modules/.web-qa/node_modules/playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');

const base = 'http://127.0.0.1:8000';
const evidence = path.resolve('artifacts/post_release_browser_2026_11_30');
async function capture(page, name) {
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: path.join(evidence, name), fullPage: true });
}

async function main() {
  await fs.mkdir(evidence, { recursive: true });
  const browser = await chromium.launch({ executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', headless: true });
  const findings = { passed: [], http_errors: [], page_errors: [], failed_requests: [] };
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, acceptDownloads: true, reducedMotion: 'reduce' });
    page.setDefaultTimeout(45000);
    page.on('pageerror', error => findings.page_errors.push(error.message));
    page.on('requestfailed', request => findings.failed_requests.push([request.url(), request.failure()?.errorText]));
    page.on('response', response => { if (response.status() >= 400) findings.http_errors.push([response.status(), response.url()]); });
    await page.goto(base);
    await page.waitForLoadState('networkidle');
    assert.match(await page.title(), /Import des données/);
    await capture(page, '01-import.png');
    findings.passed.push('rendered import page on loopback origin');

    const csv = ['signal,segment,group,target', ...Array.from({ length: 72 }, (_, i) =>
      `${i % 9 + (i % 3) / 10},${['A', 'B', 'C'][i % 3]},g${Math.floor(i / 6)},${i % 2}`)].join('\n');
    const upload = page.waitForResponse(response => response.url().includes('/api/upload') && response.request().method() === 'POST');
    await page.getByLabel('Fichier source', { exact: true }).setInputFiles({ name: 'controlled-browser.csv', mimeType: 'text/csv', buffer: Buffer.from(csv) });
    assert.equal((await upload).status(), 200);
    await page.getByLabel('Colonne cible').selectOption('target');
    await page.getByRole('button', { name: 'Valider et explorer' }).click();
    await page.getByRole('heading', { name: 'Inventaire des features' }).waitFor();
    assert.equal(await page.getByRole('alert').count(), 0);
    findings.passed.push('import, task configuration and EDA');
    await page.getByLabel('Mesure de corrélation').selectOption('cramers_v');
    assert.equal(await page.getByText('V de Cramér mesure la force d’association', { exact: false }).count(), 1);
    await capture(page, '02-eda.png');
    findings.passed.push('Pearson and Cramér V controls and rendered target relations');

    await page.getByRole('button', { name: 'Voir les recommandations' }).click();
    await page.getByRole('heading', { name: 'Choix par feature' }).waitFor();
    await page.getByRole('button', { name: 'Configurer le pipeline' }).click();
    await page.getByRole('heading', { name: 'Assistant d’encodage local' }).waitFor();
    assert.equal(await page.getByRole('button', { name: 'Analyser l’encodage' }).isDisabled(), true);
    await capture(page, '03-pipeline.png');
    findings.passed.push('pipeline stage and M7 entry state');

    await page.getByRole('button', { name: 'Configurer les variables créées' }).click();
    await page.getByRole('heading', { name: 'Feature Engineering' }).waitFor();
    await page.getByLabel('Nom de sortie').fill('signal_band');
    await page.getByRole('button', { name: 'Vérifier le choix' }).click();
    await page.getByRole('button', { name: 'Ajouter la variable' }).click();
    await page.getByRole('button', { name: 'Aperçu sur le train' }).click();
    await page.getByText('variable(s) créées', { exact: false }).waitFor();
    assert.equal(await page.getByRole('alert').count(), 0);
    await capture(page, '04-feature-engineering.png');
    findings.passed.push('Feature Engineering recipe and train preview');

    await page.getByRole('button', { name: 'Vérifier la sélection et exécuter' }).click();
    await page.getByRole('button', { name: 'Calculer l’aperçu de sélection' }).click();
    await page.getByText('Features attendues').waitFor();
    assert.equal(await page.getByRole('alert').count(), 0);
    await capture(page, '05-selection.png');
    findings.passed.push('selection preview on live API');
    await page.getByLabel('Je confirme la sélection de variables et l’exécution sur une copie des données.').check();
    await page.getByRole('button', { name: 'Exécuter le prétraitement' }).click();
    await page.getByRole('heading', { name: 'Traitement terminé' }).waitFor();
    assert.equal(await page.getByRole('alert').count(), 0);
    await page.getByRole('button', { name: 'Voir les exports' }).click();
    await page.getByRole('heading', { name: 'Exécution disponible' }).waitFor();
    const downloadPromise = page.waitForEvent('download');
    await page.getByRole('button', { name: /Rapport JSON/ }).click();
    const download = await downloadPromise;
    const saved = path.join(evidence, 'report.json');
    await download.saveAs(saved);
    const report = JSON.parse(await fs.readFile(saved, 'utf8'));
    assert.ok(report.summary && report.features);
    findings.passed.push('preprocessing, export stage and verified JSON report download');
    await capture(page, '06-export.png');
  } catch (error) {
    findings.failure = error.stack || String(error);
    throw error;
  } finally {
    await fs.writeFile(path.join(evidence, 'result.json'), JSON.stringify(findings, null, 2));
    await browser.close();
    console.log(JSON.stringify(findings, null, 2));
  }
}

main().catch(() => process.exitCode = 1);
