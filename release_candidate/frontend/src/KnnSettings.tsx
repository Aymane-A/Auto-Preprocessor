/** Configuration fields only; distance search and prediction stay in Python. */
export type KnnSettings = { n_neighbors: number; metric: "euclidean" | "manhattan"; weights: "uniform" | "distance" };

export const defaultKnnModel: KnnSettings = { n_neighbors: 3, metric: "euclidean", weights: "uniform" };
export const defaultKnnImputer: KnnSettings = { n_neighbors: 5, metric: "euclidean", weights: "uniform" };

export function validateKnnSettings(value: KnnSettings): void {
  if (!Number.isInteger(value.n_neighbors) || value.n_neighbors < 1 || value.n_neighbors > 1000)
    throw new Error("Choisissez un nombre entier de voisins entre 1 et 1 000.");
  if (!["euclidean", "manhattan"].includes(value.metric))
    throw new Error("Choisissez une distance euclidienne ou Manhattan.");
  if (!["uniform", "distance"].includes(value.weights))
    throw new Error("Choisissez des poids uniformes ou selon la distance.");
}

export function parseKnnParameters(raw: string): KnnSettings {
  if (!raw.trim()) return { ...defaultKnnImputer };
  const parts = raw.split(",").map(part => part.trim().toLowerCase());
  if (!/^[0-9]+$/.test(parts[0])) throw new Error("Le nombre de voisins doit être un entier.");
  const value = { n_neighbors: Number(parts[0]), metric: parts[1] || "euclidean", weights: parts[2] || "uniform" } as KnnSettings;
  if (parts.length > 3 || parts.some(part => !part)) throw new Error("Paramètres KNN incomplets.");
  validateKnnSettings(value);
  return value;
}

export function formatKnnParameters(value: KnnSettings): string {
  return `${value.n_neighbors}, ${value.metric}, ${value.weights}`;
}

export function KnnFields({ value, onChange, prefix }: {
  value: KnnSettings; onChange: (value: KnnSettings) => void; prefix: string;
}) {
  return <div className="advanced-grid knn-fields">
    <label className="field">Nombre de voisins
      <input aria-label={`${prefix} · nombre de voisins`} type="number" min={1} max={1000} step={1} required
        value={Number.isFinite(value.n_neighbors) ? value.n_neighbors : ""}
        onChange={event => onChange({ ...value, n_neighbors: event.target.valueAsNumber })} />
    </label>
    <label className="field">Distance
      <select aria-label={`${prefix} · distance`} value={value.metric}
        onChange={event => onChange({ ...value, metric: event.target.value as KnnSettings["metric"] })}>
        <option value="euclidean">Euclidienne</option><option value="manhattan">Manhattan</option>
      </select>
    </label>
    <label className="field">Pondération
      <select aria-label={`${prefix} · pondération`} value={value.weights}
        onChange={event => onChange({ ...value, weights: event.target.value as KnnSettings["weights"] })}>
        <option value="uniform">Uniforme</option><option value="distance">Selon la distance</option>
      </select>
    </label>
  </div>;
}
