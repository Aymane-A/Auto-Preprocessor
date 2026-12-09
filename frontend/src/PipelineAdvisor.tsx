import { useState } from "react";
import { api, requireDatasetMatch } from "./api";
import type { AdvisorPreview, AdvisorReport, Choices, Options, OrdinalAdvice, Recommendation } from "./api";

/** Advisory only until a fresh server validation and a separate user confirmation. */
export function PipelineAdvisor({ sessionId, fingerprint, options, choices, rows, busy, onApply }: {
  sessionId: string; fingerprint?: string; options: Options; choices: Choices; rows: Recommendation[]; busy: boolean;
  onApply: (options: Options, choices: Choices) => Promise<boolean>;
}) {
  const [report, setReport] = useState<AdvisorReport | null>(null);
  const [preview, setPreview] = useState<AdvisorPreview | null>(null);
  const [rejected, setRejected] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [shareLabels, setShareLabels] = useState(false);
  const [ordinalSelection, setOrdinalSelection] = useState<string[]>([]);
  const [ordinalAdvice, setOrdinalAdvice] = useState<OrdinalAdvice | null>(null);
  const [ordinalDrafts, setOrdinalDrafts] = useState<Record<string, string[]>>({});
  const [ordinalRejected, setOrdinalRejected] = useState<string[]>([]);
  const [activeOrdinal, setActiveOrdinal] = useState<{ column: string; order: string[] } | null>(null);
  const base = { session_id: sessionId, dataset_fingerprint: fingerprint, options, choices };
  const showValue = (value: unknown) => value !== null && typeof value === "object" ? JSON.stringify(value) : String(value);
  const ordinalCandidates = rows.filter(row => !row.is_target &&
    ["CATEGORICAL_LOW_CARD", "ORDINAL", "CATEGORICAL_HIGH_CARD"].includes(row.type));
  async function analyzeOrdinal() {
    if (!ordinalSelection.length || loading || busy) return;
    setLoading(true); setError(""); setOrdinalAdvice(null); setPreview(null); setActiveOrdinal(null);
    try {
      const result = await api<OrdinalAdvice>("/pipeline-advisor", { ...base,
        ordinal_action: "analyze", share_category_labels: shareLabels, ordinal_features: ordinalSelection });
      setOrdinalAdvice(result);
      setOrdinalDrafts(Object.fromEntries(result.items.filter(item => item.decision === "ORDINAL")
        .map(item => [item.column_id, item.ordered_categories])));
      setOrdinalRejected([]);
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Analyse ordinale impossible."); }
    finally { setLoading(false); }
  }
  async function reviewOrdinal(column: string, order: string[]) {
    setLoading(true); setError("");
    try {
      const next = await api<AdvisorPreview>("/pipeline-advisor", { ...base,
        ordinal_action: "preview", share_category_labels: shareLabels,
        recommendation_id: "ordinal_order", ordinal_column: column, ordinal_order: order });
      setActiveOrdinal({ column, order }); setPreview(next);
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Ordre invalide."); }
    finally { setLoading(false); }
  }
  async function load(interpret = false) {
    if (busy || loading) return;
    setLoading(true); setError(""); setPreview(null);
    try {
      const next = await api<AdvisorReport>("/pipeline-advisor", { ...base, interpret });
      requireDatasetMatch(fingerprint, next.dataset_fingerprint);
      setReport(next);
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Conseils indisponibles."); }
    finally { setLoading(false); }
  }
  async function review(id: string) {
    setLoading(true); setError("");
    try {
      const next = await api<AdvisorPreview>("/pipeline-advisor", { ...base, recommendation_id: id });
      if (next.configuration_fingerprint !== report?.configuration_fingerprint) throw new Error("Configuration modifiée. Recalculez les conseils.");
      setPreview(next);
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Aperçu indisponible."); }
    finally { setLoading(false); }
  }
  async function confirm() {
    if (!preview) return;
    setLoading(true); setError("");
    try {
      const next = await api<{ status: string; preview: AdvisorPreview }>("/pipeline-advisor", {
        ...base, recommendation_id: preview.recommendation_id, confirmed: true,
        ...(activeOrdinal ? { ordinal_action: "preview", share_category_labels: shareLabels,
          ordinal_column: activeOrdinal.column, ordinal_order: activeOrdinal.order } : {}),
      });
      if (next.status !== "confirmed" || next.preview.configuration_fingerprint !== preview.configuration_fingerprint
          || JSON.stringify(next.preview.proposed) !== JSON.stringify(preview.proposed))
        throw new Error("L'aperçu a changé. Recommencez la revue.");
      if (!await onApply(next.preview.proposed.options, next.preview.proposed.choices)) throw new Error("La configuration n'a pas été appliquée.");
      setPreview(null); setReport(null); setRejected([]); setActiveOrdinal(null); setOrdinalAdvice(null);
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Application impossible."); }
    finally { setLoading(false); }
  }
  async function cancel() {
    setLoading(true); setError("");
    try {
      await api("/pipeline-advisor", { ...base, cancel: true });
      setPreview(null); setActiveOrdinal(null); setOrdinalAdvice(null); setOrdinalDrafts({});
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Annulation impossible."); }
    finally { setLoading(false); }
  }
  return <section className="panel" aria-label="Pipeline Advisor">
    <h2>Pipeline Advisor</h2>
    <p className="muted">Conseils fondés sur la configuration et l'analyse du train. Chaque modification demande une revue et une confirmation.</p>
    <div className="diagnosis-actions">
      <button type="button" disabled={busy || loading} onClick={() => void load()}>{loading ? "Chargement…" : report ? "Recalculer les conseils" : "Analyser le pipeline"}</button>
      {report && <button type="button" disabled={busy || loading} onClick={() => void load(true)}>Commenter avec Ollama local</button>}
    </div>
    {error && <p role="alert" className="notice error">{error}</p>}
    <section className="diagnosis-finding" aria-label="Analyse ordinale locale">
      <h3>Ordre sémantique des catégories</h3>
      <p className="muted">Avec votre accord, les libellés distincts des catégories sélectionnées sont envoyés à Ollama sur votre ordinateur. Aucune ligne ni valeur cible n’est envoyée. Le résultat est un conseil à vérifier.</p>
      <p className="muted">Après approbation, les catégories inconnues lors du traitement reçoivent le code explicite −1 du moteur.</p>
      <label><input type="checkbox" checked={shareLabels} onChange={event => {
        setShareLabels(event.target.checked); setOrdinalAdvice(null); setPreview(null); setActiveOrdinal(null);
      }} /> Autoriser l’envoi des libellés à Ollama local</label>
      <div className="assistant-selection">{ordinalCandidates.map(row => <label key={row.column}>
        <input type="checkbox" checked={ordinalSelection.includes(row.column)} disabled={busy || loading ||
          (!ordinalSelection.includes(row.column) && ordinalSelection.length >= 5)}
          onChange={event => { setOrdinalSelection(previous => event.target.checked ? [...previous, row.column] :
            previous.filter(name => name !== row.column)); setOrdinalAdvice(null); }} /> {row.column} · {row.type}</label>)}</div>
      <button type="button" disabled={busy || loading || !ordinalSelection.length} onClick={() => void analyzeOrdinal()}>
        {loading ? "Analyse locale en cours…" : "Analyser l’ordre des catégories"}</button>
      {!shareLabels && <p role="status">Partage désactivé par défaut : aucun libellé ne sera envoyé.</p>}
      {ordinalAdvice && <><p role="status">{ordinalAdvice.status} · {ordinalAdvice.message}</p>
        {ordinalAdvice.columns.map(column => {
          const item = ordinalAdvice.items.find(value => value.column_id === column.column_id);
          const draft = ordinalDrafts[column.column_id] ?? [];
          return <article key={column.column_id} className="diagnosis-finding">
            <h4>{column.column} · {column.status === "eligible" ? item?.decision ?? ordinalAdvice.status :
              `NON PRIS EN CHARGE : ${column.reason}`}</h4>
            {item && <><p>{item.reasoning}{item.ambiguity && ` · Incertitude : ${item.ambiguity}`}</p>
              <p>Confiance déclarée par le modèle : {item.confidence.toFixed(2)} (à vérifier).</p></>}
            {item?.decision === "ORDINAL" && !ordinalRejected.includes(column.column_id) && <>
              <p>Correspondance proposée : {draft.map((label, index) => `${label} → ${index}`).join(" ; ")}</p>
              {draft.map((label, index) => <label key={index} className="field">Position {index + 1}
                <select value={label} onChange={event => { const next = [...draft]; next[index] = event.target.value;
                  setOrdinalDrafts(previous => ({ ...previous, [column.column_id]: next })); setPreview(null); setActiveOrdinal(null); }}>
                  {column.categories.map(category => <option key={category} value={category}>{category}</option>)}</select></label>)}
              <div className="diagnosis-actions"><button type="button" disabled={busy || loading ||
                new Set(draft).size !== column.categories.length || draft.length !== column.categories.length}
                onClick={() => void reviewOrdinal(column.column, draft)}>Revoir l’ordre et prévisualiser</button>
                <button type="button" onClick={() => { setOrdinalRejected(previous => [...previous, column.column_id]);
                  setPreview(null); setActiveOrdinal(null); }}>Rejeter l’ordre</button></div>
            </>}
          </article>;
        })}</>}
    </section>
    {report && <>
      <section className="diagnosis-finding" aria-label="Ordre et dépendances d'exécution">
        <h3>Ordre et dépendances d’exécution</h3>
        <p className="muted">L’ordre des étapes est fixé par le moteur. Aucun changement d’ordre n’est appliqué depuis cet écran.</p>
        {report.execution_order.paths.map(path => <details key={path.id}>
          <summary>{path.id} · {path.order.length} étapes · {path.rules.length} règles</summary>
          <p>Source : {path.source}</p>
          <ol>{path.nodes.map(node => <li key={node.id}>{node.stage} · {node.scope} · {node.condition}
            {node.operation_ids.length > 0 && ` · ${node.operation_ids.join(", ")}`}</li>)}</ol>
          <details><summary>Dépendances vérifiées</summary><ul>{path.rules.filter(rule => rule.required_predecessors.length).map(rule =>
            <li key={rule.id}>{rule.required_predecessors.join(", ")} → {rule.operation_id} · {rule.conditional_on}</li>)}</ul></details>
        </details>)}
        {!report.execution_order.findings.length && <p>Aucune violation d’ordre détectée dans les chemins du moteur pour cette configuration.</p>}
        {report.execution_order.findings.map(finding => <article className="diagnosis-finding" key={finding.id}>
          <h4>{finding.kind === "confirmed" ? "Problème confirmé" : "Point dépendant du contexte"} · {finding.id}</h4>
          <p>{finding.explanation}</p><p><strong>Action :</strong> {finding.suggested_action}</p>
          <dl className="diagnosis-evidence">{Object.entries(finding.evidence).map(([key, value]) =>
            <div key={key}><dt>{key}</dt><dd>{String(value)}</dd></div>)}</dl>
          <p className="muted">Opérations : {finding.operation_ids.join(", ") || "configuration"} · gravité {finding.severity}</p>
        </article>)}
      </section>
      {!report.recommendations.length && <p>Aucune amélioration déterministe couverte par cet advisor pour cette configuration.</p>}
      {report.recommendations.filter(item => !rejected.includes(item.id)).map(item => <article className="diagnosis-finding" key={item.id}>
        <h3>{item.title}</h3><p>{item.kind === "confirmed" ? "Problème confirmé" : "Suggestion heuristique"} · confiance {item.confidence}</p>
        <p>{item.problem}</p><dl className="diagnosis-evidence">{Object.entries(item.evidence).map(([key, value]) =>
          <div key={key}><dt>{key}</dt><dd>{String(value)}</dd></div>)}</dl>
        <p><strong>Modification :</strong> {item.modification}</p><p>{item.explanation}</p>
        <p><strong>Bénéfice attendu :</strong> {item.benefits}</p><p><strong>Risque :</strong> {item.risks}</p>
        <p className="muted">Opérations : {item.operation_ids.join(", ")} · tâches : {item.tasks.join(", ")}</p>
        {report.interpretation.items.find(note => note.recommendation_id === item.id) && <aside className="diagnosis-advice">
          Commentaire Ollama : {report.interpretation.items.find(note => note.recommendation_id === item.id)?.explanation}</aside>}
        <div className="diagnosis-actions"><button type="button" disabled={busy || loading} onClick={() => void review(item.id)}>Revoir et prévisualiser</button>
          <button type="button" disabled={busy || loading} onClick={() => { setRejected(previous => [...previous, item.id]); if (preview?.recommendation_id === item.id) setPreview(null); }}>Rejeter ce conseil</button></div>
      </article>)}
      <p role="status">Ollama local : {report.interpretation.status}. {report.interpretation.message}</p>
    </>}
    {preview && <section className="diagnosis-finding" aria-label="Aperçu de modification">
      <h3>Aperçu avant confirmation</h3>
      <dl className="diagnosis-evidence">{Object.entries(preview.parameters_changed).map(([key, change]) => <div key={key}>
        <dt>{key}</dt><dd>Actuel : {showValue(change.from)} → Proposé : {showValue(change.to)}</dd>
      </div>)}</dl>
      <p>Opérations ajoutées : {preview.operations_added.map(op => `${op.step} ${op.action}`).join(", ") || "aucune"}</p>
      <p>Opérations retirées : {preview.operations_removed.map(op => `${op.step} ${op.action}`).join(", ") || "aucune"}</p>
      <p>Ordre actuel : {preview.order_before.join(" → ")}</p><p>Ordre proposé : {preview.order_after.join(" → ")}</p>
      <p>{preview.expected_consequences.benefits} Risque : {preview.expected_consequences.risks}</p>
      <details><summary>Configurations complètes</summary>
        <p>Actuelle</p><pre className="json-report">{JSON.stringify(preview.current, null, 2)}</pre>
        <p>Proposée</p><pre className="json-report">{JSON.stringify(preview.proposed, null, 2)}</pre>
      </details>
      <div className="diagnosis-actions"><button type="button" disabled={busy || loading} onClick={() => void confirm()}>Confirmer et appliquer</button>
        <button type="button" disabled={loading} onClick={() => void cancel()}>Annuler</button></div>
    </section>}
  </section>;
}
