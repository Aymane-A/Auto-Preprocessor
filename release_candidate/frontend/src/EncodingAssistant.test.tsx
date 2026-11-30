import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { EncodingAssistant } from "./EncodingAssistant";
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
    expect(html).toContain("disabled");
  });
});
