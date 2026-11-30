import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { Upload } from "./api";
import { ImportPanel } from "./panels";

const dataset = {
  session_id: "session", dataset_fingerprint: "fingerprint", filename: "sample.csv",
  shape: [60, 3], columns: ["signal", "when", "target"],
  dtypes: { signal: "float64", when: "object", target: "int64" },
  preview: [{ signal: 10000, when: "2024-02-29", target: 1 }],
} as Upload;

describe("protected import", () => {
  it("hides source-row values and offers reservation controls before configuration", () => {
    const html = renderToStaticMarkup(<ImportPanel dataset={{ ...dataset, protected: true }}
      config={{ mode: "supervised", target: "", task: "auto" }} busy={false} protectedMode
      finalDraft={{ split: "time", column: "when", fraction: 10, seed: 42, gap: 1 }}
      onFile={() => {}} onChange={() => {}} onConfigure={() => {}} />);
    expect(html).toContain("Réservation du test final");
    expect(html).toContain("Aperçu brut masqué");
    expect(html).not.toContain("10000");
    expect(html).not.toContain("Aperçu du fichier");
  });
});
