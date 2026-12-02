import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "./api";
import type { FeatureEngineeringOptions, Recommendation } from "./api";
import { eligibleFeatureEngineeringColumns, FeatureEngineeringPanel } from "./FeatureEngineeringPanel";

afterEach(() => vi.unstubAllGlobals());

describe("Feature Engineering contract", () => {
  const numeric = ["age", "price"].map(column => ({ column, type: "NUMERIC_CONTINUOUS", action: "SCALE", is_target: false })) as Recommendation[];
  it("shows the supported operation editor before backend preview", () => {
    const html = renderToStaticMarkup(<FeatureEngineeringPanel columns={["age", "price"]}
      rows={numeric} sessionId="s" options={{}} choices={{}} busy={false} onApply={() => {}} />);
    expect(html).toContain("Classes numériques");
    expect(html).toContain("Arithmétique");
    expect(html).toContain("Interaction produit");
    expect(html).toContain("Aperçu sur le train");
  });

  it("excludes identifier, leakage and dropped sources and defaults to the first eligible numeric input", () => {
    const rows = [
      { column: "transaction_id", type: "DROP_ID", action: "DROP", is_target: false },
      { column: "leaky", type: "NUMERIC_CONTINUOUS", action: "DROP", is_target: false,
        diagnostics: { fuite_suspectee: true } },
      { column: "age", type: "NUMERIC_CONTINUOUS", action: "SCALE", is_target: false },
      { column: "category", type: "CATEGORICAL_LOW_CARD", action: "ONEHOT", is_target: false },
    ] as Recommendation[];
    const columns = rows.map(row => row.column);
    expect(eligibleFeatureEngineeringColumns(columns, rows, [], {})).toEqual(["age"]);
    const html = renderToStaticMarkup(<FeatureEngineeringPanel columns={columns} rows={rows}
      sessionId="s" options={{}} choices={{}} busy={false} onApply={() => {}} />);
    expect(html).toContain('<option value="age" selected="">age</option>');
    expect(html).not.toContain('<option value="transaction_id"');
    expect(html).toContain("Identifiant");
  });

  it("explains when no numeric input is eligible", () => {
    const html = renderToStaticMarkup(<FeatureEngineeringPanel columns={["transaction_id"]}
      rows={[{ column: "transaction_id", type: "DROP_ID", action: "DROP", is_target: false } as Recommendation]}
      sessionId="s" options={{}} choices={{}} busy={false} onApply={() => {}} />);
    expect(html).toContain("Aucune variable numérique éligible");
    expect(html).toContain("Aucune variable éligible");
  });

  it("sends an ordered typed recipe to the backend", async () => {
    const operations: FeatureEngineeringOptions = { version: 1, operations: [
      { id: "age_band", kind: "numeric_bin", inputs: ["age"], output: "age_band",
        params: { strategy: "fixed", edges: [18, 65] } },
    ] };
    const fetch = vi.fn().mockResolvedValue(new Response(JSON.stringify({ features: [] })));
    vi.stubGlobal("fetch", fetch);
    await api("/analyze", { session_id: "s", options: { feature_engineering: operations } });
    const sent = JSON.parse(fetch.mock.calls[0][1].body);
    expect(sent.options.feature_engineering).toEqual(operations);
  });
});
