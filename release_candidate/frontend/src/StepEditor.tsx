import { useEffect, useRef, useState } from "react";
import type { Choice, Choices, Recommendation, StepChoice } from "./api";
import { resolvedChoice } from "./api";
import { actionLabel, operationLabel } from "./labels";
import { KnnFields, defaultKnnImputer, formatKnnParameters, parseKnnParameters,
  validateKnnSettings } from "./KnnSettings";
import type { KnnSettings } from "./KnnSettings";

function readableKnn(raw: string): KnnSettings {
  try { return parseKnnParameters(raw); }
  catch { return { ...defaultKnnImputer }; }
}
function knnSummary(raw: string): string {
  try { return formatKnnParameters(parseKnnParameters(raw)); }
  catch { return "réglages à corriger"; }
}

export function nextStepParameterDraft(currentAction: string, currentParameters: string, nextAction: string,
                                       drafts: Record<string, string>): string {
  drafts[currentAction] = currentParameters;
  return drafts[nextAction] ?? (nextAction === "KNN" ? formatKnnParameters(defaultKnnImputer) : "");
}

function expanded(row: Recommendation, choice: Choice): Record<string, StepChoice> {
  if (typeof choice !== "string") return choice;
  if (choice === "none" || choice === "recommended") return {};
  const [step, action] = choice.split(":");
  if (action) return { [step]: { action, parameters: "" } };
  const aliases: Record<string, [string, string]> = {
    SCALE_STANDARD: ["scaling", "STANDARD"], SCALE_ROBUST: ["scaling", "ROBUST"], SCALE_MINMAX: ["scaling", "MINMAX"],
    NO_SCALE: ["scaling", "NONE"], DROP: ["type", "DROP"], IMPUTE_MEDIAN: ["missing", "MEDIAN"],
  };
  const found = aliases[choice] ?? [Object.keys(row.steps).find(key => row.steps[key].choices?.some(item => item.value === choice)), choice];
  return found[0] ? { [found[0]]: { action: found[1]!, parameters: "" } } : {};
}

function StepControl({ name, detail, value, busy, columnType, otherNumericKnn, onSave }: {
  name: string; detail: Recommendation["steps"][string]; value?: StepChoice; busy: boolean;
  columnType: string; otherNumericKnn?: KnnSettings;
  onSave: (value: StepChoice | null) => void;
}) {
  const [action, setAction] = useState(value?.action ?? "recommended");
  const [parameters, setParameters] = useState(value?.parameters ?? "");
  const [knnDraft, setKnnDraft] = useState(() => readableKnn(value?.parameters ?? ""));
  const [error, setError] = useState("");
  const drafts = useRef<Record<string, string>>({});
  useEffect(() => { setAction(value?.action ?? "recommended"); setParameters(value?.parameters ?? "");
    setKnnDraft(readableKnn(value?.parameters ?? "")); }, [value?.action, value?.parameters]);
  const selected = detail.choices?.find(item => item.value === action);
  const knn = knnDraft;
  let invalidKnn = false;
  if (name === "missing" && action === "KNN") {
    try { parseKnnParameters(parameters); }
    catch { invalidKnn = true; }
  }
  return <form onSubmit={event => {
    event.preventDefault();
    try {
      if (action === "KNN" && name === "missing") {
        if (invalidKnn) throw new Error("Corrigez les paramètres KNN enregistrés avant de continuer.");
        validateKnnSettings(knn);
        if (columnType.startsWith("NUMERIC") && otherNumericKnn
          && formatKnnParameters(knn) !== formatKnnParameters(otherNumericKnn))
          throw new Error("Les colonnes numériques utilisant KNN doivent partager les mêmes réglages.");
        onSave({ action, parameters: formatKnnParameters(knn) });
      } else onSave(action === "recommended" ? null : { action, parameters });
      setError("");
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Réglages KNN invalides."); }
  }}>
     <fieldset disabled={busy}><div className="step-control-head"><strong title={name}>{operationLabel(name)}</strong><span title={detail.action}>Recommandation · {actionLabel(detail.action)}</span></div>
       <div className="advanced-grid"><label className="field">Action pour {operationLabel(name)}<select aria-label={`Action pour ${name}`} value={action} onChange={event => {
         const next = event.target.value;
         const nextParameters = nextStepParameterDraft(action, parameters, next, drafts.current);
         setAction(next); setParameters(nextParameters); setKnnDraft(readableKnn(nextParameters)); setError("");
       }}>
        <option value="recommended">Suivre la recommandation</option>
         {detail.choices?.map(item => <option key={item.value} value={item.value}>{actionLabel(item.value) === item.value ? item.label : actionLabel(item.value)}</option>)}
      </select></label>
        {selected?.parameters && action !== "KNN" && <label className="field">Paramètres pour {name}<input aria-label={`Paramètres pour ${name}`} value={parameters}
          placeholder={selected.parameters} onChange={event => setParameters(event.target.value)} /><small>{selected.parameters}</small></label>}
      </div>
      {name === "missing" && action === "KNN" && <div className="knn-configuration">
        <p className="muted">KNN remplit les valeurs absentes de cette variable uniquement. {columnType.startsWith("NUMERIC")
          ? "Les variables numériques utilisant KNN partagent les mêmes réglages."
          : "Une autre variable numérique est nécessaire ; les réglages des variables catégorielles sont indépendants."}</p>
        <KnnFields prefix="Imputation KNN" value={knn} onChange={next => { setKnnDraft(next); setParameters(formatKnnParameters(next)); setError(""); }} />
        {invalidKnn && <p role="alert" className="notice error">Paramètres KNN enregistrés invalides. Choisissez une valeur dans chaque champ.</p>}
      </div>}
      {error && <p role="alert" className="notice error">{error}</p>}
      <p className="muted">{selected?.help ?? detail.explanation}</p><small>{detail.measure} · {detail.threshold} · confiance {detail.confidence}</small>
       <button type="submit">Appliquer l’étape {operationLabel(name)}</button>
    </fieldset>
  </form>;
}

export function StepEditor({ rows, choices, busy, onChoice }: {
  rows: Recommendation[]; choices: Choices; busy: boolean; onChoice: (column: string, choice: Choice) => void;
}) {
  const [column, setColumn] = useState("");
  const available = rows.filter(row => !row.is_target);
  const row = available.find(item => item.column === column) ?? available[0];
  if (!row) return null;
  const current = expanded(row, resolvedChoice(choices, row.column));
  const knnColumns = available.flatMap(item => {
    const choice = resolvedChoice(choices, item.column);
    const selected = expanded(item, choice).missing;
    const recommended = choice === "recommended" && item.steps.missing?.action === "KNN";
    return selected?.action === "KNN" || recommended
      ? [`${item.column} (${knnSummary(selected?.parameters ?? "")}${recommended ? ", recommandé" : ""})`] : [];
  });
  const otherNumericKnn = available.filter(item => item.column !== row.column && item.type.startsWith("NUMERIC"))
    .map(item => {
      const choice = resolvedChoice(choices, item.column);
      const selected = expanded(item, choice).missing;
      return selected?.action === "KNN" ? selected : choice === "recommended" && item.steps.missing?.action === "KNN"
        ? { action: "KNN", parameters: "" } : undefined;
    }).find(item => item?.action === "KNN");
  let sharedKnn: KnnSettings | undefined;
  try { if (otherNumericKnn) sharedKnn = parseKnnParameters(otherNumericKnn.parameters); } catch { /* Backend validates imported choices. */ }
  return <section className="panel"><details><summary>Configurer plusieurs opérations par variable</summary>
    <p>Chaque étape peut suivre la recommandation ou recevoir un choix explicite. La règle des doublons est globale et doit être identique entre les variables.</p>
    <p className="muted">Imputation KNN : {knnColumns.length ? knnColumns.join(", ") : "aucune variable"}.</p>
    <label className="field">Variable à configurer<select value={row.column} disabled={busy} onChange={event => setColumn(event.target.value)}>
      {available.map(item => <option key={item.column}>{item.column}</option>)}</select></label>
     <div className="step-controls">{Object.entries(row.steps).filter(([name]) => !["nettoyage", "target"].includes(name) && (row.action !== "DROP" || name === "type")).map(([name, detail]) =>
       <details key={row.column + name}><summary title={`${name} / ${current[name]?.action ?? detail.action}`}>{operationLabel(name)} · {actionLabel(current[name]?.action ?? detail.action)}</summary>
       <StepControl name={name} detail={detail} value={current[name]} busy={busy} columnType={row.type}
         otherNumericKnn={name === "missing" ? sharedKnn : undefined} onSave={value => {
          const next = { ...current };
          if (value) next[name] = value;
          else delete next[name];
          onChoice(row.column, Object.keys(next).length ? next : "recommended");
        }} />
      </details>)}</div>
  </details></section>;
}
