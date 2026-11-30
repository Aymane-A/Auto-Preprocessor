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

export function EncodingAssistant({ rows, choices, options, sessionId, fingerprint, busy, onChoice }: {
  rows: Recommendation[]; choices: Choices; options: Options; sessionId: string; fingerprint?: string;
  busy: boolean; onChoice: (column: string, value: Choice) => void;
}) {
  const eligible = rows.filter(row => !row.is_target &&
    (["BINARY", "ORDINAL", "CATEGORICAL_LOW_CARD", "CATEGORICAL_HIGH_CARD", "DROP_ID"].includes(row.type)));
  const [selected, setSelected] = useState<string[]>([]);
  const [response, setResponse] = useState<AdviceResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [accepted, setAccepted] = useState<Record<string, boolean>>({});
  const [method, setMethod] = useState<Record<string, string>>({});
  const [configured, setConfigured] = useState<string[]>([]);
  const [rejected, setRejected] = useState<string[]>([]);
  const optionsKey = JSON.stringify(options);
  useEffect(() => { setResponse(null); setAccepted({}); setConfigured([]); setRejected([]); }, [optionsKey]);
  async function analyze() {
    setLoading(true); setError(""); setResponse(null); setConfigured([]); setRejected([]);
    try {
      const result = await api<AdviceResponse>("/encoding-assistant/recommend", {
        session_id: sessionId, dataset_fingerprint: fingerprint, options, choices,
        features: selected,
      });
      setResponse(result);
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
    <p className="muted">Conseils de qwen3.5:9b via Ollama local, sur statistiques du train. Sélectionnez jusqu’à 5 variables. Aucun choix n’est modifié sans votre accord.</p>
    {!eligible.length && <p>Aucune variable catégorielle éligible.</p>}
    <div className="step-controls">{eligible.map(row => <label key={row.column}>
      <input type="checkbox" checked={selected.includes(row.column)} disabled={busy || loading}
        onChange={event => { setSelected(previous => event.target.checked ? [...previous, row.column] : previous.filter(name => name !== row.column)); setResponse(null); }} />
      {row.column} · {row.type}
    </label>)}</div>
    <button type="button" disabled={busy || loading || !selected.length || selected.length > 5}
      onClick={() => void analyze()}>{loading ? "Analyse locale en cours…" : "Analyser l’encodage"}</button>
    {error && <p role="alert">{error}</p>}
    {response && response.status !== "success" && <p role="status">{response.message ?? `Assistant ${response.status}.`}</p>}
    {(response?.status === "success" || response?.status === "partial_success") && <div role="status">{response.recommendations.map(item => <article key={item.feature} className="panel">
      <h3>{item.feature} · {item.method ? actionLabel(item.method) : "Examen humain requis"}</h3>
      <p>Preuves (train) : {item.evidence.rows} lignes, {item.evidence.cardinality} modalités,
        ratio {item.evidence.cardinality_ratio}, manquants {item.evidence.missing_pct} %,
        modalités rares {item.evidence.rare_category_pct} %.
        {item.evidence.identifier_like && " Identifiant potentiel."}</p>
      <p>Effectifs des modalités les plus fréquentes (sans valeurs brutes) : {item.evidence.frequency_counts.join(", ") || "aucun"}.</p>
      <p>Avantage : {item.advantages} Limite : {item.limitations} Risque : {item.risks}</p>
      <p>Confiance : {item.confidence}. Cible requise : {item.requires_target ? "oui" : "non"}.
        Validation croisée spéciale : {item.requires_cross_validation ? "oui" : "non"}.
        {item.human_review && " Vérification humaine recommandée."}</p>
      {rejected.includes(item.feature) && <p>Conseil rejeté. Aucun choix du pipeline n’a été modifié.</p>}
      {!configured.includes(item.feature) && !rejected.includes(item.feature) &&
        <button type="button" disabled={busy} onClick={() => setRejected(previous => [...previous, item.feature])}>Rejeter ce conseil</button>}
      {item.method && !rejected.includes(item.feature) && <><label>Choix validé <select value={method[item.feature] ?? item.method}
        onChange={event => setMethod(previous => ({ ...previous, [item.feature]: event.target.value }))}>
        {[item.method, ...item.alternatives].map(value => <option key={value} value={value}>{actionLabel(value)}</option>)}</select></label>
      <label><input type="checkbox" checked={!!accepted[item.feature]}
        onChange={event => setAccepted(previous => ({ ...previous, [item.feature]: event.target.checked }))} />J’ai examiné les risques et j’approuve ce choix.</label>
      <button type="button" disabled={busy || !accepted[item.feature] || configured.includes(item.feature)}
        onClick={() => apply(item)}>Ajouter au pipeline</button>
      {configured.includes(item.feature) && <p>Choix configuré. L’exécution du pipeline confirmera la transformation.</p>}</>}
    </article>)}</div>}
  </section>;
}
