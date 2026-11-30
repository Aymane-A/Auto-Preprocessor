import { useRef, useState } from "react";
import { api } from "./api";
import type { Choices, FeatureEngineeringOptions, FeatureOperation, Options, SelectionPreview } from "./api";

type Props = { columns: string[]; sessionId: string; datasetFingerprint?: string; options: Options;
  choices: Choices; busy: boolean; onApply: (next: Options) => void };

function configured(value: unknown): FeatureEngineeringOptions {
  if (value && typeof value === "object" && Array.isArray((value as FeatureEngineeringOptions).operations))
    return value as FeatureEngineeringOptions;
  return { version: 1, operations: [] };
}

export function FeatureEngineeringPanel({ columns, sessionId, datasetFingerprint, options, choices, busy, onApply }: Props) {
  const [draft, setDraft] = useState<FeatureEngineeringOptions>(() => configured(options.feature_engineering));
  const [kind, setKind] = useState<Exclude<FeatureOperation["kind"], "group_aggregation">>("numeric_bin");
  const [first, setFirst] = useState(columns[0] ?? "");
  const [second, setSecond] = useState(columns[1] ?? "");
  const [output, setOutput] = useState("");
  const [strategy, setStrategy] = useState("quantile");
  const [bins, setBins] = useState(4);
  const [edges, setEdges] = useState("");
  const [operator, setOperator] = useState("add");
  const [preview, setPreview] = useState<SelectionPreview["feature_engineering"]>();
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const previewGeneration = useRef(0);

  function add() {
    previewGeneration.current++;
    setError(""); setPreview(undefined);
    if (!first || !output.trim() || (kind !== "numeric_bin" && !second)) {
      setError("Choisissez les colonnes source et un nom de sortie."); return;
    }
    const name = output.trim();
    if (columns.includes(name) || draft.operations.some(op => op.output === name)) {
      setError("Le nom de sortie existe déjà."); return;
    }
    const params: Record<string, string | number | number[]> = {};
    if (kind === "numeric_bin") {
      params.strategy = strategy;
      if (strategy === "fixed") {
        if (!edges.trim()) { setError("Indiquez au moins une borne."); return; }
        const values = edges.split(",").map(item => Number(item.trim()));
        if (!values.length || values.length > 31 || values.some((value, index) => !Number.isFinite(value) ||
            (index > 0 && value <= values[index - 1]))) {
          setError("Saisissez 1 à 31 bornes finies et strictement croissantes."); return;
        }
        params.edges = values;
      } else {
        if (!Number.isInteger(bins) || bins < 2 || bins > 32) { setError("Choisissez entre 2 et 32 classes."); return; }
        params.bins = bins;
      }
    }
    else if (kind === "interaction") params.operator = "multiply";
    else { params.operator = operator; params.zero = "zero"; }
    const op: FeatureOperation = { id: name, kind, inputs: kind === "numeric_bin" ? [first] : [first, second],
      output: name, params };
    const next = { ...draft, operations: [...draft.operations, op] };
    setDraft(next); onApply({ ...options, feature_engineering: next });
    setOutput("");
  }

  async function showPreview() {
    setLoading(true); setError(""); setPreview(undefined);
    const generation = ++previewGeneration.current;
    try {
      const result = await api<SelectionPreview>("/selection-preview", { session_id: sessionId,
        dataset_fingerprint: datasetFingerprint, options: { ...options, feature_engineering: draft }, choices });
      if (generation === previewGeneration.current) setPreview(result.feature_engineering);
    } catch (reason) { if (generation === previewGeneration.current)
      setError(reason instanceof Error ? reason.message : "Aperçu indisponible."); }
    finally { setLoading(false); }
  }

  return <section className="panel" aria-labelledby="fe-title">
    <h2 id="fe-title">Feature Engineering</h2>
    <p className="muted">Les entrées sont les colonnes numériques après prétraitement. Les dates, textes et catégories rares utilisent les choix par variable de l’étape Pipeline.</p>
    <div className="fe-controls">
      <label>Opération <select value={kind} onChange={event => setKind(event.target.value as typeof kind)}>
        <option value="numeric_bin">Classes numériques</option><option value="arithmetic">Arithmétique</option>
        <option value="interaction">Interaction produit</option></select></label>
      <label>Première colonne <select value={first} onChange={event => setFirst(event.target.value)}>
        {columns.map(name => <option key={name} value={name}>{name}</option>)}</select></label>
      {kind !== "numeric_bin" && <label>Deuxième colonne <select value={second} onChange={event => setSecond(event.target.value)}>
        {columns.map(name => <option key={name} value={name}>{name}</option>)}</select></label>}
      {kind === "numeric_bin" ? <><label>Stratégie <select value={strategy} onChange={event => setStrategy(event.target.value)}>
        <option value="quantile">Quantiles du train</option><option value="uniform">Largeur uniforme du train</option>
        <option value="fixed">Bornes fixes</option></select></label>
        {strategy === "fixed" ? <label>Bornes (séparées par des virgules) <input value={edges} onChange={event => setEdges(event.target.value)} /></label>
          : <label>Nombre de classes <input type="number" min={2} max={32} value={bins} onChange={event => setBins(Number(event.target.value))} /></label>}</>
        : kind === "arithmetic" && <label>Calcul <select value={operator} onChange={event => setOperator(event.target.value)}>
          <option value="add">Addition</option><option value="subtract">Soustraction</option>
          <option value="multiply">Multiplication</option><option value="divide">Division, zéro si dénominateur nul</option></select></label>}
      <label>Nom de sortie <input value={output} onChange={event => setOutput(event.target.value)} maxLength={80} /></label>
      <button type="button" disabled={busy} onClick={add}>Ajouter la variable</button>
    </div>
    {draft.operations.length > 0 && <ul>{draft.operations.map(op => <li key={op.id}>{op.output} · {op.kind} · {op.inputs.join(" × ")}
      <button type="button" disabled={busy} onClick={() => { previewGeneration.current++; const next = { ...draft,
        operations: draft.operations.filter(item => item.id !== op.id) }; setDraft(next);
        onApply({ ...options, feature_engineering: next }); setPreview(undefined); }}>Retirer</button></li>)}</ul>}
    <div className="advance"><button type="button" disabled={busy || loading} onClick={() => void showPreview()}>{loading ? "Calcul…" : "Aperçu sur le train"}</button></div>
    {error && <p className="notice error" role="alert">{error}</p>}
    {preview && <><p>{preview.generated.length} variable(s) créées · {preview.output_schema.length} colonnes intermédiaires.</p>
      <details><summary>Recette effective et schéma</summary><pre className="json-report">{JSON.stringify(preview.recipe, null, 2)}</pre>
        <p>{preview.output_schema.join(" · ")}</p></details>
      <details open><summary>Exemples du train</summary><pre className="json-report">{JSON.stringify(preview.sample, null, 2)}</pre></details></>}
  </section>;
}
