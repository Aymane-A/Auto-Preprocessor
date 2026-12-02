import { useEffect, useState } from "react";
import { api } from "./api";
import type { Choice, Choices, Options, Recommendation } from "./api";
import { actionLabel } from "./labels";

type Advice = { feature: string; method: string | null; alternatives: string[];
  evidence: { type: string; rows: number; cardinality: number; cardinality_ratio: number;
    missing_pct: number; frequency_counts: number[]; rare_category_pct: number; identifier_like: boolean };
  advantages: string; limitations: string; risks: string; requires_target: boolean;
  requires_cross_validation: boolean; confidence: string; human_review: boolean };
type AdviceResponse = { status: string; model: string; message?: string; recommendations: Advice[] };

export function eligibleEncodingRows(rows: Recommendation[]): Recommendation[] {
  return rows.filter(row => !row.is_target
    && ["BINARY", "ORDINAL", "CATEGORICAL_LOW_CARD", "CATEGORICAL_HIGH_CARD"].includes(row.type)
    && row.action !== "DROP"
    && row.diagnostics?.fuite_suspectee !== true
    && row.diagnostics?.alerte_identifiant !== true
    && row.steps?.encoding?.choices?.length !== 0);
}

export function EncodingAssistant({ rows, choices, options, sessionId, fingerprint, busy, onChoice }: {
  rows: Recommendation[]; choices: Choices; options: Options; sessionId: string; fingerprint?: string;
  busy: boolean; onChoice: (column: string, value: Choice) => void;
}) {
  const eligible = eligibleEncodingRows(rows);
  const [selected, setSelected] = useState<string[]>([]);
  const [candidate, setCandidate] = useState("");
  const [page, setPage] = useState(0);
  const [response, setResponse] = useState<AdviceResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [accepted, setAccepted] = useState<Record<string, boolean>>({});
  const [method, setMethod] = useState<Record<string, string>>({});
  const [configured, setConfigured] = useState<string[]>([]);
  const [rejected, setRejected] = useState<string[]>([]);
  const optionsKey = JSON.stringify(options);
  useEffect(() => { setResponse(null); setAccepted({}); setConfigured([]); setRejected([]); setPage(0); }, [optionsKey]);
  async function analyze() {
    setLoading(true); setError(""); setResponse(null); setConfigured([]); setRejected([]);
    try {
      const result = await api<AdviceResponse>("/encoding-assistant/recommend", {
        session_id: sessionId, dataset_fingerprint: fingerprint, options, choices,
        features: selected,
      });
      setResponse(result);
      setPage(0);
      setMethod(Object.fromEntries(result.recommendations.map(item => [item.feature, item.method ?? ""])));
      setAccepted({});
    } catch (failure) { setError(failure instanceof Error ? failure.message : "Analyse impossible."); }
    finally { setLoading(false); }
  }
  function apply(item: Advice) {
    const chosen = method[item.feature];
    if (!accepted[item.feature] || !chosen || ![item.method, ...item.alternatives].includes(chosen)) return;
    const old = choices[item.feature];
    if (old === "none" || (typeof old === "string" && old !== "recommended" && !old.startsWith("encoding:"))) {
      setError(`Réinitialisez d'abord le choix existant pour ${item.feature}.`); return;
    }
    const orders = options.ordinal_orders as Record<string, string[]> | undefined;
    const parameters = chosen === "ORDINAL" ? (orders?.[item.feature] ?? []).join(", ") : "";
    if (chosen === "ORDINAL" && !parameters) { setError("Ordre ordinal explicite requis."); return; }
    onChoice(item.feature, { ...(typeof old === "object" ? old : {}), encoding: { action: chosen, parameters } });
    setConfigured(previous => [...previous, item.feature]);
  }
  return <section className="panel" aria-label="Assistant d'encodage local">
    <h2>Assistant d’encodage local</h2>
    <p className="muted">Conseils de qwen3.5:9b via Ollama local, sur statistiques du train. Choisissez jusqu’à 5 variables, puis examinez chaque conseil. Aucun choix n’est modifié sans votre accord.</p>
    {!eligible.length && <p className="notice">Aucune variable catégorielle éligible. La cible, les identifiants et les variables à supprimer sont exclus. Examinez leurs diagnostics dans les recommandations.</p>}
    <div className="assistant-picker"><label className="field">Quelle variable souhaitez-vous examiner ?
      <select value={candidate} disabled={busy || loading || selected.length >= 5} onChange={event => setCandidate(event.target.value)}>
        <option value="">Choisir une variable</option>{eligible.filter(row => !selected.includes(row.column)).map(row =>
          <option key={row.column} value={row.column}>{row.column} · {row.type}</option>)}</select></label>
      <button type="button" disabled={!candidate || busy || loading || selected.length >= 5} onClick={() => {
        if (!eligible.some(row => row.column === candidate)) return;
        setSelected(previous => previous.includes(candidate) ? previous : [...previous, candidate]); setCandidate(""); setResponse(null);
      }}>Ajouter à l’analyse</button></div>
    {!selected.length && <p className="muted">Sélectionnez une variable dans la liste, puis cliquez sur « Ajouter à l’analyse ». L’analyse reste désactivée tant qu’aucune variable n’est choisie.</p>}
    {selected.length >= 5 && <p className="muted">Cinq variables sélectionnées : retirez-en une pour en ajouter une autre.</p>}
    {!!selected.length && <div className="assistant-selection" aria-label="Variables à examiner">{selected.map(name =>
      <span key={name}>{name} · {configured.includes(name) ? "ajouté au pipeline" : rejected.includes(name) ? "conseil rejeté" : response?.recommendations.some(item => item.feature === name) ? "à examiner" : "en attente d’analyse"} <button type="button" aria-label={`Retirer ${name}`} disabled={busy || loading}
        onClick={() => { setSelected(previous => previous.filter(value => value !== name)); setResponse(null); }}>Retirer</button></span>)}</div>}
    <button type="button" disabled={busy || loading || !selected.length || selected.length > 5}
      onClick={() => void analyze()}>{loading ? "Analyse locale en cours…" : "Analyser l’encodage"}</button>
    {busy && <p className="muted">Une autre opération est en cours ; l’assistant sera disponible après sa fin.</p>}
    {error && <p role="alert">{error}</p>}
    {response && response.status !== "success" && <p role="status">{response.message ?? `Assistant ${response.status}.`}</p>}
    {(response?.status === "success" || response?.status === "partial_success") && !response.recommendations.length &&
      <p role="status">Aucun conseil exploitable n’a été renvoyé. Vérifiez les diagnostics de ces variables et réessayez.</p>}
    {(response?.status === "success" || response?.status === "partial_success") && !!response.recommendations.length && <div className="assistant-review">
      <p role="status">Conseil {Math.min(page + 1, response.recommendations.length)} sur {response.recommendations.length} · {response.model}</p>
      {response.recommendations.slice(page, page + 1).map(item => <article key={item.feature}>
      <h3>{item.feature}</h3>
      <p>Sur le train : {item.evidence.rows} lignes, {item.evidence.cardinality} modalités,
        ratio {item.evidence.cardinality_ratio}, manquants {item.evidence.missing_pct} %,
        modalités rares {item.evidence.rare_category_pct} %.
        {item.evidence.identifier_like && " Identifiant potentiel."}</p>
      <p>Effectifs des modalités les plus fréquentes (sans valeurs brutes) : {item.evidence.frequency_counts.join(", ") || "aucun"}.</p>
      <h4>Que recommande l’assistant ?</h4>
      <p><strong>{item.method ? actionLabel(item.method) : "Examen humain requis"}</strong> · {item.advantages}</p>
      <p>Limite : {item.limitations} Risque : {item.risks}</p>
      <p>Confiance : {item.confidence}. Cible requise : {item.requires_target ? "oui" : "non"}.
        Validation croisée spéciale : {item.requires_cross_validation ? "oui" : "non"}.
        {item.human_review && " Vérification humaine recommandée."}</p>
      {rejected.includes(item.feature) && <p>Conseil rejeté. Aucun choix du pipeline n’a été modifié.</p>}
      {!configured.includes(item.feature) && !rejected.includes(item.feature) &&
        <button type="button" disabled={busy} onClick={() => setRejected(previous => [...previous, item.feature])}>Rejeter ce conseil</button>}
      {item.method && !rejected.includes(item.feature) && <><label>Accepter ou modifier le choix <select value={method[item.feature] ?? item.method}
        onChange={event => setMethod(previous => ({ ...previous, [item.feature]: event.target.value }))}>
        {[item.method, ...item.alternatives].map(value => <option key={value} value={value}>{actionLabel(value)}</option>)}</select></label>
      <label><input type="checkbox" checked={!!accepted[item.feature]}
        onChange={event => setAccepted(previous => ({ ...previous, [item.feature]: event.target.checked }))} />J’ai examiné les risques et j’approuve ce choix.</label>
      <button type="button" disabled={busy || !accepted[item.feature] || configured.includes(item.feature)}
        onClick={() => apply(item)}>Ajouter au pipeline</button>
      {configured.includes(item.feature) && <p>Choix configuré. L’exécution du pipeline confirmera la transformation.</p>}</>}
    </article>)}
      <div className="assistant-navigation"><button type="button" disabled={page === 0} onClick={() => setPage(page - 1)}>Variable précédente</button>
        <button type="button" disabled={page >= response.recommendations.length - 1} onClick={() => setPage(page + 1)}>Variable suivante</button></div>
      <details><summary>Résumé des décisions</summary><ul>{response.recommendations.map(item => <li key={item.feature}>{item.feature} : {configured.includes(item.feature) ? `choix ajouté (${actionLabel(method[item.feature])})` : rejected.includes(item.feature) ? "conseil rejeté" : "en attente de votre décision"}</li>)}</ul></details>
    </div>}
  </section>;
}
