/** Advisory dataset diagnosis. Only the engine owns findings and priorities. */
import { useRef, useState } from "react";
import { api, requireDatasetMatch } from "./api";
import type { Choices, DatasetDiagnosis, Options } from "./api";

const priorityLabel = { high: "Priorité haute", medium: "Priorité moyenne", low: "Priorité basse" };
const evidenceLabel: Record<string, string> = {
  missing_pct: "Valeurs manquantes (%)", missing_count: "Valeurs manquantes", outlier_count: "Valeurs atypiques",
  observed_count: "Valeurs observées", outlier_pct: "Valeurs atypiques (%)", unique_count: "Valeurs distinctes",
  row_count: "Lignes", cv_score: "Score CV", duplicate_count: "Doublons", duplicate_pct: "Doublons (%)",
  minority_ratio: "Part minoritaire", effect: "Effet", q_value: "q-value", sample_size: "Échantillon",
};

export function DiagnosisReport({ report }: { report: DatasetDiagnosis }) {
  return <div className="diagnosis-report">
    <p role="status">Diagnostic statistique terminé · {report.summary.rows} lignes d’entraînement · {report.summary.finding_count} constats, dont {report.summary.high_priority_count} de priorité haute.</p>
    {report.summary.omitted_count > 0 && <p className="notice">{report.summary.omitted_count} constats de priorité inférieure ne sont pas affichés (limite de 100).</p>}
    <p className="muted">Source : {report.provenance.source}. Portée : entraînement, {report.provenance.development_rows} lignes de développement disponibles. Les priorités proviennent du moteur statistique.</p>
    {!report.findings.length && <p>Aucun constat ne dépasse les seuils du diagnostic. Cela ne garantit pas l’absence de risque.</p>}
    {report.findings.map(finding => {
      const advice = report.interpretation.items.find(item => item.finding_id === finding.id);
      return <article className="diagnosis-finding" key={finding.id}>
        <div className="diagnosis-heading"><h3>{finding.column ? `${finding.column} · ` : ""}{finding.title}</h3>
          <span className={`diagnosis-priority diagnosis-${finding.priority}`}>{priorityLabel[finding.priority]}</span></div>
        <p><strong>{finding.basis === "computed" ? "Constat calculé" : "Signal heuristique à vérifier"}</strong> · {finding.explanation}</p>
        <dl className="diagnosis-evidence">{Object.entries(finding.evidence).map(([key, value]) =>
          <div key={key}><dt>{evidenceLabel[key] ?? key}</dt><dd>{Number.isFinite(value) ? value.toLocaleString("fr-FR", { maximumFractionDigits: 4 }) : "indisponible"}</dd></div>)}</dl>
        <p className="muted">Limite : {finding.limitation}</p>
        <p>À envisager : {finding.suggested_action}</p>
        {advice && <aside className="diagnosis-advice"><strong>Interprétation Ollama, à vérifier :</strong> {advice.explanation}
          <p>Prochaine étape suggérée : {advice.next_step}</p><p>Incertitude : {advice.uncertainty}</p></aside>}
      </article>;
    })}
    <details><summary>Couverture du diagnostic</summary><ul>{Object.entries(report.coverage).map(([key, value]) =>
      <li key={key}>{key} : {value === "available" ? "calcul disponible" : value === "not_applicable" ? "non applicable" : "indisponible"}</li>)}</ul></details>
    <p role="status">Interprétation locale : {report.interpretation.status === "completed" ? "terminée" : report.interpretation.status === "disabled" ? "non demandée" : "indisponible"}. {report.interpretation.message}</p>
    <p className="muted">Ces conseils sont consultatifs. Vérifiez les risques avant tout choix manuel ; aucune configuration n’est appliquée ici.</p>
  </div>;
}

export function DatasetDiagnosisPanel({ sessionId, fingerprint, options, choices, busy }: {
  sessionId: string; fingerprint?: string; options: Options; choices: Choices; busy: boolean;
}) {
  const [report, setReport] = useState<DatasetDiagnosis | null>(null);
  const [loading, setLoading] = useState(false);
  const [interpreting, setInterpreting] = useState(false);
  const inFlight = useRef(false);
  const [error, setError] = useState("");

  async function run(interpret: boolean) {
    if (inFlight.current || busy) return;
    inFlight.current = true;
    setLoading(true); setInterpreting(interpret); setError("");
    try {
      const result = await api<DatasetDiagnosis>("/dataset-diagnosis", {
        session_id: sessionId, dataset_fingerprint: fingerprint, options, choices, interpret,
      });
      requireDatasetMatch(fingerprint, result.dataset_fingerprint);
      setReport(result);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Diagnostic indisponible. Réessayez.");
    } finally { inFlight.current = false; setLoading(false); setInterpreting(false); }
  }

  return <section className="panel" aria-label="Diagnostic du jeu de données">
    <h2>Diagnostic du jeu de données</h2>
    <p className="muted">AutoPrépa calcule les constats sur les données d’entraînement. L’interprétation locale est facultative et ne modifie jamais le pipeline.</p>
    <div className="diagnosis-actions">
      <button type="button" disabled={busy || loading} onClick={() => void run(false)}>{loading && !interpreting ? "Calcul en cours…" : report ? "Recalculer le diagnostic" : "Calculer le diagnostic"}</button>
      {report && <button type="button" disabled={busy || loading} onClick={() => void run(true)}>{interpreting ? "Interprétation Ollama en cours…" : "Interpréter avec Ollama local"}</button>}
    </div>
    {error && <p role="alert" className="notice error">{error}</p>}
    {report && <DiagnosisReport report={report} />}
  </section>;
}
