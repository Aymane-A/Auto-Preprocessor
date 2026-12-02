import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { EdaPanel } from "./panels";
import type { Eda } from "./api";

describe("categorical target association", () => {
  it("renders backend chi-square evidence separately from Cramér’s V", () => {
    const eda: Eda = {
      shape: [80, 2], features: [], missing_pct: 0, duplicate_count: 0, duplicate_examples: [],
      pearson: { columns: [], values: [], limit: 20, eligible: 0 },
      cramers_v: { columns: ["segment", "outcome"], values: [[1, .5], [.5, 1]], limit: 20, eligible: 2 },
      relation_sample_size: 80,
      target_relations: [{ column: "segment", method: "V de Cramér", effect: .5, sample_size: 80,
        note: null, p_value: .00001, tests: { khi_deux: { effet: .5, statistique: 20,
          p: .00001, degrees_of_freedom: 1, expected_below_5_fraction: 0,
          contingency: { rows: ["A", "B"], columns: ["yes", "no"],
            observed: [[30, 10], [10, 30]], expected: [[20, 20], [20, 20]] } } } }],
    };
    const html = renderToStaticMarkup(<EdaPanel eda={eda} feature={null} busy={false} onFeature={() => {}} />);
    expect(html).toContain("Tests d’association catégorielle avec la cible");
    expect(html).toContain("degrés de liberté : 1");
    expect(html).toContain("Effectifs observés");
    expect(html).toContain("Effectifs théoriques");
    expect(html).toContain("30");
  });
  it("labels Fisher's exact p-value separately from the descriptive chi-square statistic", () => {
    const eda: Eda = {
      shape: [12, 2], features: [], missing_pct: 0, duplicate_count: 0, duplicate_examples: [],
      pearson: { columns: [], values: [], limit: 20, eligible: 0 },
      cramers_v: { columns: ["segment", "outcome"], values: [[1, .4], [.4, 1]], limit: 20, eligible: 2 },
      relation_sample_size: 12,
      target_relations: [{ column: "segment", method: "V de Cramér", effect: .4, sample_size: 12,
        note: null, p_value: .000000001, tests: { fisher: { effet: .4, statistique: 1.92,
          p: .000000001, degrees_of_freedom: 1, expected_below_5_fraction: .5,
          contingency: { rows: ["A", "B"], columns: ["yes", "no"],
            observed: [[6, 0], [1, 5]], expected: [[3.5, 2.5], [3.5, 2.5]] } } } }],
    };
    const html = renderToStaticMarkup(<EdaPanel eda={eda} feature={null} busy={false} onFeature={() => {}} />);
    expect(html).toContain("Fisher (2 × 2)");
    expect(html).toContain("La p-value affichée provient du test exact de Fisher.");
    expect(html).toContain("χ² descriptif utilisé pour le V de Cramér");
    expect(html).not.toContain("p = 0</summary>");
  });
});
