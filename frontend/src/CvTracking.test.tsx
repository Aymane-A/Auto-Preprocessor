import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { buildEvaluationRequest } from "./api";
import { EvaluationPanel } from "./AdvancedSettings";

describe("ordinary CV tracking", () => {
  it("sends the optional tracking choice without changing the model request", () => {
    const request = buildEvaluationRequest("session", "fingerprint", {}, "knn", 3, "",
      { n_neighbors: 3, metric: "euclidean", weights: "uniform" },
      { enabled: true, experiment_name: "Study" });
    expect(request.tracking).toEqual({ enabled: true, experiment_name: "Study" });
    expect(request.model_params).toEqual({ n_neighbors: 3, metric: "euclidean", weights: "uniform" });
  });

  it("shows a real response status and run ID while defaulting tracking off", () => {
    const html = renderToStaticMarkup(<EvaluationPanel columns={[]} supervised task="classification" busy={false}
      onEvaluate={() => {}} result={{ family: "linear", scoring: "accuracy", folds: 3, results: [],
        tracking: { status: "logged", message: "Enregistré", run_id: "actual-run-from-response" } }} />);
    expect(html).toContain("actual-run-from-response");
    expect(html).toContain("Suivi MLflow");
    expect(html).toContain('type="checkbox"');
    expect(html).not.toContain('type="checkbox" checked');
  });
});
