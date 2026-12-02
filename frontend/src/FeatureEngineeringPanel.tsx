import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { Choices, Feature, FeatureEngineeringOptions, FeatureOperation, Options, Recommendation, SelectionPreview } from "./api";

type Props = { columns: string[]; sessionId: string; datasetFingerprint?: string; options: Options;
  choices: Choices; rows: Recommendation[]; features?: Feature[]; busy: boolean; onApply: (next: Options) => void };

export function featureEngineeringUnavailable(name: string, rows: Recommendation[], features: Feature[], choices: Choices): string | null {
  const row = rows.find(item => item.column === name);
  const feature = features.find(item => item.column === name);
  if (!row || row.is_target) return "Diagnostic de variable indisponible ou cible.";
  if (row.type === "DROP_ID" || feature?.detected_type === "ID_LIKE" || row.diagnostics?.alerte_identifiant === true)
    return "Identifiant : ne convient pas comme entrée numérique.";
  if (row.diagnostics?.fuite_suspectee === true) return "Fuite de cible signalée par le moteur.";
  if (row.action === "DROP") return "Variable exclue par la recommandation du moteur.";
  const choice = choices[name];
  if (choice === "none" || typeof choice === "object" && choice?.type?.action === "DROP")
    return "Variable exclue du pipeline configuré.";
  if (!row.type.startsWith("NUMERIC") && feature?.type !== "numérique")
    return "Type non numérique : configurez cette variable dans Pipeline.";
  return null;
}

export function eligibleFeatureEngineeringColumns(columns: string[], rows: Recommendation[], features: Feature[], choices: Choices): string[] {
  return columns.filter(name => featureEngineeringUnavailable(name, rows, features, choices) === null);
}

function configured(value: unknown): FeatureEngineeringOptions {
  if (value && typeof value === "object" && Array.isArray((value as FeatureEngineeringOptions).operations))
    return value as FeatureEngineeringOptions;
  return { version: 1, operations: [] };
}

export function FeatureEngineeringPanel({ columns, rows, features = [], sessionId, datasetFingerprint, options, choices, busy, onApply }: Props) {
  const eligible = eligibleFeatureEngineeringColumns(columns, rows, features, choices);
  const [draft, setDraft] = useState<FeatureEngineeringOptions>(() => configured(options.feature_engineering));
  const [kind, setKind] = useState<Exclude<FeatureOperation["kind"], "group_aggregation">>("numeric_bin");
  const [first, setFirst] = useState(eligible[0] ?? "");
  const [second, setSecond] = useState(eligible[1] ?? eligible[0] ?? "");
  const [output, setOutput] = useState("");
  const [strategy, setStrategy] = useState("quantile");
  const [bins, setBins] = useState(4);
  const [edges, setEdges] = useState("");
  const [operator, setOperator] = useState("add");
  const [preview, setPreview] = useState<SelectionPreview["feature_engineering"]>();
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [reviewing, setReviewing] = useState(false);
  const previewGeneration = useRef(0);
  useEffect(() => {
    if (!eligible.includes(first)) { setFirst(eligible[0] ?? ""); setReviewing(false); }
    if (!eligible.includes(second)) { setSecond(eligible[1] ?? eligible[0] ?? ""); setReviewing(false); }
  }, [eligible.join("\u0000"), first, second]);

  function add() {
    previewGeneration.current++;
    setError(""); setPreview(undefined);
    if (!first || !eligible.includes(first) || !output.trim() || (kind !== "numeric_bin" && (!second || !eligible.includes(second)))) {
      setError("Choisissez les colonnes source et un nom de sortie."); return;
    }
    const name = output.trim();
    if (["__synthetic__", "row_index", "source_position"].includes(name)) {
      setError("Ce nom de sortie est réservé au suivi des lignes."); return;
    }
    if (kind === "interaction" && first === second) {
      setError("Choisissez deux variables distinctes pour une interaction."); return;
    }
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
    setOutput(""); setReviewing(false);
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
    <p className="muted">Créez une variable à partir de colonnes numériques après prétraitement. Les dates, textes et catégories utilisent les choix de l’étape Pipeline. Les paramètres de quantiles et de largeur uniforme sont appris sur le train.</p>
    {!eligible.length && <p className="notice">Aucune variable numérique éligible. Les identifiants, la cible et les variables exclues ne sont pas proposés. Vérifiez les diagnostics dans Recommandations ou configurez les types dans Pipeline.</p>}
    {columns.some(name => !eligible.includes(name)) && <details><summary>Pourquoi certaines variables sont indisponibles ?</summary><ul>
      {columns.filter(name => !eligible.includes(name)).map(name => <li key={name}>{name} : {featureEngineeringUnavailable(name, rows, features, choices)}</li>)}
    </ul></details>}
    <div className="fe-controls">
      <label>Quelle variable souhaitez-vous utiliser ? <select value={first} onChange={event => { setFirst(event.target.value); setReviewing(false); }}>
        {!eligible.length && <option value="">Aucune variable éligible</option>}
        {eligible.map(name => <option key={name} value={name}>{name}</option>)}</select></label>
      <label>Que souhaitez-vous faire avec cette variable ? <select value={kind} onChange={event => { setKind(event.target.value as typeof kind); setReviewing(false); }}>
        <option value="numeric_bin">Classes numériques</option><option value="arithmetic">Arithmétique</option>
        <option value="interaction">Interaction produit</option></select></label>
      <p className="fe-guidance">{kind === "numeric_bin" ? "Regrouper les valeurs en classes. Les quantiles visent des effectifs comparables ; la largeur uniforme partage l’étendue en intervalles égaux. Les bornes fixes utilisent vos seuils." : kind === "interaction" ? "Multiplier deux variables numériques pour représenter leur interaction." : "Combiner deux variables numériques par un calcul. Vérifiez leur échelle et le sens du résultat."}</p>
      {kind !== "numeric_bin" && <label>Deuxième colonne <select value={second} onChange={event => setSecond(event.target.value)}>
        {eligible.map(name => <option key={name} value={name}>{name}</option>)}</select></label>}
      {kind === "numeric_bin" ? <><label>Stratégie <select value={strategy} onChange={event => setStrategy(event.target.value)}>
        <option value="quantile">Quantiles du train</option><option value="uniform">Largeur uniforme du train</option>
        <option value="fixed">Bornes fixes</option></select></label>
        {strategy === "fixed" ? <label>Bornes (séparées par des virgules) <input value={edges} onChange={event => setEdges(event.target.value)} /></label>
          : <label>Nombre de classes <input type="number" min={2} max={32} value={bins} onChange={event => setBins(Number(event.target.value))} /></label>}</>
        : kind === "arithmetic" && <label>Calcul <select value={operator} onChange={event => setOperator(event.target.value)}>
          <option value="add">Addition</option><option value="subtract">Soustraction</option>
          <option value="multiply">Multiplication</option><option value="divide">Division, zéro si dénominateur nul</option></select></label>}
      <label>Nom de sortie <input value={output} onChange={event => setOutput(event.target.value)} maxLength={80} /></label>
      <button type="button" disabled={busy || !first || !output.trim() || kind === "interaction" && first === second} onClick={() => setReviewing(true)}>Vérifier le choix</button>
    </div>
    {reviewing && <div className="fe-review" role="group" aria-label="Vérification de la nouvelle variable">
      <h3>Vérifiez avant d’ajouter</h3>
      <p>Source : {first}{kind !== "numeric_bin" ? ` et ${second}` : ""}. Opération : {kind === "numeric_bin" ? "classes numériques" : kind === "interaction" ? "produit" : "arithmétique"}. Sortie : {output.trim()}.</p>
      {kind === "numeric_bin" && <p>Stratégie : {strategy === "quantile" ? "quantiles du train" : strategy === "uniform" ? "largeur uniforme du train" : `bornes fixes (${edges})`}{strategy !== "fixed" ? ` · ${bins} classes` : ""}.</p>}
      <button type="button" disabled={busy} onClick={add}>Ajouter la variable</button>
      <button type="button" onClick={() => setReviewing(false)}>Modifier</button>
    </div>}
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
