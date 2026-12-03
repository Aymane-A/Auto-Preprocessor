import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { PipelineExplainer } from "./PipelineExplainer";

describe("PipelineExplainer", () => {
  it("starts read-only and does not request an explanation on mount", () => {
    const html = renderToStaticMarkup(<PipelineExplainer sessionId="s" fingerprint={"f".repeat(64)}
      options={{ test_size_pct: 20 }} choices={{}} busy={false} />);
    expect(html).toContain("Expliquer la configuration");
    expect(html).toContain("conditionnelles");
    expect(html).not.toContain("Appliquer");
  });
});
