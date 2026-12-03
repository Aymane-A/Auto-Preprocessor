import { afterEach, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { DatasetDiagnosisPanel, DiagnosisReport } from "./DatasetDiagnosis";
import { api, validateResponse } from "./api";
import type { DatasetDiagnosis } from "./api";

const finding: DatasetDiagnosis["findings"][number] = {
  id: "leakage:feature_0", feature_id: "feature_0", column: "signal", category: "leakage",
  priority: "high", basis: "heuristic", title: "Fuite de cible possible",
  explanation: "Association à examiner.", evidence: { cv_score: .99 }, scope: "training",
  certainty: "review_required", limitation: "Association ne prouve pas une fuite.",
  suggested_action: "Vérifier la disponibilité.",
};
const report: DatasetDiagnosis = {
  status: "completed", dataset_fingerprint: "f".repeat(64),
  summary: { rows: 60, columns: 2, finding_count: 1, high_priority_count: 1, omitted_count: 0, scope: "training" },
  findings: [finding], coverage: { missingness: "available", class_imbalance: "not_applicable" },
  provenance: { source: "AutoPrépa statistical engine", scope: "training", training_rows: 60, development_rows: 72 },
  interpretation: { status: "unavailable", model: "qwen3.5:9b", message: "Ollama local indisponible.", items: [] },
};
afterEach(() => vi.unstubAllGlobals());

describe("dataset diagnosis", () => {
  it("keeps the diagnosis opt-in and advisory in the existing stage", () => {
    const html = renderToStaticMarkup(<DatasetDiagnosisPanel sessionId="s" fingerprint={report.dataset_fingerprint}
      options={{}} choices={{}} busy={false} />);
    expect(html).toContain("Calculer le diagnostic");
    expect(html).toContain("ne modifie jamais le pipeline");
    expect(html).not.toContain("Fuite de cible possible");
  });

  it("shows priority, heuristic limits, evidence and unavailable Ollama status", () => {
    const html = renderToStaticMarkup(<DiagnosisReport report={report} />);
    expect(html).toContain("Priorité haute");
    expect(html).toContain("Signal heuristique à vérifier");
    expect(html).toContain("Score CV");
    expect(html).toContain("Association ne prouve pas une fuite");
    expect(html).toContain("Interprétation locale : indisponible");
    expect(html).toContain("aucune configuration n’est appliquée ici");
    validateResponse("/dataset-diagnosis", report);
    expect(() => validateResponse("/dataset-diagnosis", { ...report, findings: [{ ...finding, evidence: "bad" }] })).toThrow();
  });

  it("renders an empty statistical diagnosis honestly", () => {
    const html = renderToStaticMarkup(<DiagnosisReport report={{ ...report,
      findings: [], summary: { ...report.summary, finding_count: 0, high_priority_count: 0 },
      interpretation: { status: "disabled", model: "qwen3.5:9b", message: "Non demandée.", items: [] } }} />);
    expect(html).toContain("Aucun constat ne dépasse les seuils");
    expect(html).toContain("Interprétation locale : non demandée");
  });

  it("shows only advisory text linked to the engine finding", () => {
    const html = renderToStaticMarkup(<DiagnosisReport report={{ ...report,
      interpretation: { status: "completed", model: "qwen3.5:9b", message: "Disponible.",
        items: [{ finding_id: finding.id, explanation: "Examiner la source.",
          next_step: "Parler au responsable métier.", uncertainty: "Contexte inconnu." }] } }} />);
    expect(html).toContain("Interprétation Ollama, à vérifier");
    expect(html).toContain("Parler au responsable métier");
    expect(html).toContain("Priorité haute");
  });

  it("surfaces a session error instead of treating the diagnosis as successful", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: false, status: 409,
      json: async () => ({ detail: "Le jeu de données a changé ; rechargez les résultats." }) }));
    await expect(api("/dataset-diagnosis", { session_id: "s" })).rejects.toThrow("Le jeu de données a changé");
  });
});
