import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { eligibleEncodingRows, EncodingAssistant } from "./EncodingAssistant";
import type { Recommendation } from "./api";

describe("encoding assistant entry point", () => {
  it("shows only categorical features and requires a selection", () => {
    const rows = [
      { column: "segment", type: "CATEGORICAL_LOW_CARD", is_target: false },
      { column: "age", type: "NUMERIC_CONTINUOUS", is_target: false },
      { column: "target", type: "BINARY", is_target: true },
    ] as Recommendation[];
    const html = renderToStaticMarkup(<EncodingAssistant rows={rows} choices={{}} options={{}}
      sessionId="session" busy={false} onChoice={() => {}} />);
    expect(html).toContain("segment");
    expect(html).not.toContain("age ·");
    expect(html).not.toContain("target ·");
    expect(html).toContain("Analyser l’encodage");
    expect(html).toContain("L’analyse reste désactivée");
    expect(html).toContain("disabled");
  });

  it("does not offer identifiers, leaked, dropped or target variables", () => {
    const rows = [
      { column: "segment", type: "CATEGORICAL_LOW_CARD", action: "ONEHOT", is_target: false },
      { column: "transaction_id", type: "DROP_ID", action: "DROP", is_target: false },
      { column: "leak", type: "CATEGORICAL_LOW_CARD", action: "DROP", is_target: false,
        diagnostics: { fuite_suspectee: true } },
      { column: "target", type: "BINARY", action: "AUTO", is_target: true },
    ] as Recommendation[];
    expect(eligibleEncodingRows(rows).map(row => row.column)).toEqual(["segment"]);
    const html = renderToStaticMarkup(<EncodingAssistant rows={rows} choices={{}} options={{}}
      sessionId="session" busy={false} onChoice={() => {}} />);
    expect(html).toContain('<option value="segment"');
    expect(html).not.toContain('<option value="transaction_id"');
    expect(html).not.toContain('<option value="leak"');
  });
});
