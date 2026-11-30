import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { buildEvaluationRequest } from "./api";
import type { Recommendation } from "./api";
import { KnnFields, defaultKnnImputer, defaultKnnModel, formatKnnParameters,
  parseKnnParameters, validateKnnSettings } from "./KnnSettings";
import { StepEditor, nextStepParameterDraft } from "./StepEditor";

describe("KNN configuration shared with the backend", () => {
  it("uses the model and imputer defaults and serializes per-column settings", () => {
    expect(defaultKnnModel.n_neighbors).toBe(3);
    expect(defaultKnnImputer.n_neighbors).toBe(5);
    expect(parseKnnParameters("3, manhattan, distance")).toEqual({
      n_neighbors: 3, metric: "manhattan", weights: "distance" });
    expect(parseKnnParameters(" ")).toEqual(defaultKnnImputer);
    expect(formatKnnParameters(defaultKnnImputer)).toBe("5, euclidean, uniform");
    expect(() => parseKnnParameters("5, cosine, uniform")).toThrow();
    expect(() => parseKnnParameters("0, euclidean, uniform")).toThrow();
    expect(() => parseKnnParameters("2.0, euclidean, uniform")).toThrow();
    expect(() => validateKnnSettings({ ...defaultKnnModel, n_neighbors: Number.NaN })).toThrow("entier");
  });

  it("keeps the KNN draft when changing an imputation method", () => {
    const drafts: Record<string, string> = {};
    const mode = nextStepParameterDraft("KNN", "7, manhattan, distance", "MODE", drafts);
    expect(mode).toBe("");
    expect(nextStepParameterDraft("MODE", mode, "KNN", drafts)).toBe("7, manhattan, distance");
  });

  it("keeps the requested KNN settings in the exploratory API payload", () => {
    const params = { n_neighbors: 7, metric: "manhattan", weights: "distance" };
    expect(buildEvaluationRequest("s", "fingerprint", { random_state: 4 }, "knn", 2, "", params)).toEqual({
      session_id: "s", dataset_fingerprint: "fingerprint", options: { random_state: 4 },
      family: "knn", folds: 2, time_column: null, model_params: params });
    expect(buildEvaluationRequest("s", undefined, {}, "linear", 2, "", params).model_params).toEqual({});
  });

  it("shows KNN on only the selected columns with editable numeric settings", () => {
    const missing = { action: "MODE", measure: null, threshold: null, explanation: null, confidence: null,
      choices: [{ value: "KNN", label: "KNN", parameters: "5, manhattan, distance", help: "Voisins du train" }] };
    const rows = ["x", "cat"].map((column, index) => ({ column,
      type: index ? "CATEGORICAL_LOW_CARD" : "NUMERIC_CONTINUOUS", is_target: false, anomalies: [],
      action: "AUTO", label: "", justification: { raison: "", preuve: "", explication: "" }, alternatives: [],
      steps: { missing } })) as Recommendation[];
    const choices = { x: { missing: { action: "KNN", parameters: "7, manhattan, distance" } },
      cat: { missing: { action: "KNN", parameters: "3, euclidean, uniform" } } };
    const html = renderToStaticMarkup(<StepEditor rows={rows} choices={choices} busy={false} onChoice={() => {}} />);
    expect(html).toContain("Imputation KNN : x (7, manhattan, distance), cat (3, euclidean, uniform)");
    expect(html).toContain('value="7"');
    expect(html).toContain("Les variables numériques utilisant KNN partagent les mêmes réglages");
    const rawRows = rows.map((item, index) => index ? item : { ...item, steps: { missing: { ...missing, action: "KNN" } } });
    const withoutX = renderToStaticMarkup(<StepEditor rows={rawRows} choices={{ ...choices, x: "none" }} busy={false} onChoice={() => {}} />);
    expect(withoutX).toContain("Imputation KNN : cat (3, euclidean, uniform)");
    const fields = renderToStaticMarkup(<KnnFields prefix="KNN" value={defaultKnnModel} onChange={() => {}} />);
    expect(fields).toContain("Nombre de voisins");
    expect(fields).toContain("Euclidienne");
    expect(fields).toContain("Pondération");
  });
});
