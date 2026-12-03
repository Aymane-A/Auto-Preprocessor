/** Read-only view of the current recipe and optional local commentary. */
import { useState } from "react";
import { api, requireDatasetMatch } from "./api";
import type { Choices, Options, PipelineExplanation } from "./api";

export function PipelineExplainer({ sessionId, fingerprint, options, choices, busy }: {
  sessionId: string; fingerprint?: string; options: Options; choices: Choices; busy: boolean;
}) {
  const [report, setReport] = useState<PipelineExplanation | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  async function run(interpret: boolean) {
    if (loading || busy) return;
    setLoading(true); setError("");
    try {
      const result = await api<PipelineExplanation>("/pipeline-explanation", {
        session_id: sessionId, dataset_fingerprint: fingerprint, options, choices, interpret,
      });
      requireDatasetMatch(fingerprint, result.dataset_fingerprint);
      setReport(result);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Explication indisponible. Réessayez.");
    } finally { setLoading(false); }
  }
  return <section className="panel" aria-label="Explication du pipeline">
    <h2>Explication du pipeline</h2>
    <p className="muted">Lecture de la configuration actuelle. Les opérations automatiques restent conditionnelles jusqu’à l’ajustement sur le train.</p>
    <div className="diagnosis-actions">
      <button type="button" disabled={busy || loading} onClick={() => void run(false)}>{loading ? "Analyse en cours…" : "Expliquer la configuration"}</button>
      {report && <button type="button" disabled={busy || loading} onClick={() => void run(true)}>Interpréter avec Ollama local</button>}
    </div>
    {error && <p role="alert" className="notice error">{error}</p>}
    {report && <div className="pipeline-explanation-report">
      <p role="status">{report.operations.length} opérations décrites dans l’ordre du moteur. Aucune transformation n’a été exécutée.</p>
      <ol>{report.operations.map(operation => {
        const advice = report.interpretation.items.find(item => item.operation_id === operation.id);
        return <li key={operation.id}><article className="diagnosis-finding">
          <h3>{operation.step} · {operation.action}</h3>
          <p>{operation.certainty === "configured" ? "Choix explicite" : "Comportement conditionnel au fit"} · {operation.effect}</p>
          <p>Colonnes : {operation.columns.length ? operation.columns.join(" · ") : "groupe applicable après détection"}</p>
          {Object.keys(operation.parameters).length > 0 && <p>Paramètres : {Object.entries(operation.parameters).map(([key, value]) => `${key}=${String(value)}`).join(" · ")}</p>}
          {advice && <aside className="diagnosis-advice"><strong>Commentaire Ollama, à vérifier :</strong> {advice.explanation}<p>Limite : {advice.limitation}</p></aside>}
        </article></li>;
      })}</ol>
      {report.findings.map(finding => <p className="notice" key={finding.code}><strong>{finding.kind === "confirmed" ? "Problème de configuration" : "Point à vérifier"} :</strong> {finding.message}</p>)}
      <p role="status">Interprétation locale : {report.interpretation.status}. {report.interpretation.message}</p>
      <p className="muted">Les suggestions ne changent pas le pipeline. Vérifiez les choix avant une exécution séparée.</p>
    </div>}
  </section>;
}
