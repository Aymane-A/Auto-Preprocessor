import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "./api";
import type { FeatureEngineeringOptions } from "./api";
import { FeatureEngineeringPanel } from "./FeatureEngineeringPanel";

afterEach(() => vi.unstubAllGlobals());

describe("Feature Engineering contract", () => {
  it("shows the supported operation editor before backend preview", () => {
    const html = renderToStaticMarkup(<FeatureEngineeringPanel columns={["age", "price"]}
      sessionId="s" options={{}} choices={{}} busy={false} onApply={() => {}} />);
    expect(html).toContain("Classes numériques");
    expect(html).toContain("Arithmétique");
    expect(html).toContain("Interaction produit");
    expect(html).toContain("Aperçu sur le train");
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
