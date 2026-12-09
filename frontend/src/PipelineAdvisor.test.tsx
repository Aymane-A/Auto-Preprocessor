import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { PipelineAdvisor } from "./PipelineAdvisor";
import { validateResponse } from "./api";

describe("PipelineAdvisor", () => {
  it("starts opt-in and requires a separate confirmation", () => {
    const html = renderToStaticMarkup(<PipelineAdvisor sessionId="s" fingerprint={"f".repeat(64)}
      options={{}} choices={{}} rows={[]} busy={false} onApply={async () => true} />);
    expect(html).toContain("Analyser le pipeline");
    expect(html).toContain("Autoriser l’envoi des libellés à Ollama local");
    expect(html).toContain("Partage désactivé par défaut");
    expect(html).not.toContain("checked=\"\"");
    expect(html).not.toContain("Confirmer et appliquer");
  });

  it("rejects malformed recommendation and preview responses", () => {
    const report = { status: "completed", dataset_fingerprint: "f".repeat(64),
      configuration_fingerprint: "a".repeat(64), recommendations: [{ id: "tree_scaling",
        operation_ids: ["operation_1"], kind: "heuristic", title: "Échelle", problem: "À revoir",
        evidence: { scaler_type: "standard" }, modification: "scaler_type → none", explanation: "Selon le moteur",
        benefits: "Simplification", risks: "Autre modèle", confidence: "medium", tasks: ["classification"],
        option: "scaler_type", proposed_value: "none" }],
      execution_order: { status: "completed", order_change: "unavailable_fixed_engine_order",
        paths: [{ id: "export", source: "AutoPreprocessor.fit", order: ["export:selection"],
          nodes: [{ id: "export:selection", stage: "selection", scope: "train", condition: "always", operation_ids: ["operation_1"] }],
          rules: [{ id: "export:selection:dependency", operation_id: "export:selection",
            required_predecessors: [], required_successors: [], forbidden_before: [], conditional_on: "always",
            applicable_tasks: ["classification"], evidence: "AutoPreprocessor.fit", severity: "high" }] }], findings: [] },
      interpretation: { status: "disabled", model: "qwen3.5:9b", message: "Non demandée", items: [] } };
    validateResponse("/pipeline-advisor", report);
    expect(() => validateResponse("/pipeline-advisor", { ...report,
      recommendations: [{ ...report.recommendations[0], evidence: [] }] })).toThrow();
    validateResponse("/pipeline-advisor", { status: "completed", model: "qwen3.5:9b", message: "À vérifier",
      columns: [{ column_id: "column_0", column: "education", status: "eligible", reason: null,
        type: "CATEGORICAL_LOW_CARD", categories: ["Low", "High"] }],
      items: [{ column_id: "column_0", decision: "ORDINAL", ordered_categories: ["Low", "High"],
        confidence: .8, reasoning: "Semantics", ambiguity: "" }] });
  });
});
