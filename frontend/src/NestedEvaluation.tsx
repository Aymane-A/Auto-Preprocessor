/** Independent outer evaluation, separate from the exploratory /evaluate panel. */
import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { api, ApiError, requireDatasetMatch } from "./api";
import type { Capabilities, FinalPartition, FinalPartitionRequest, FinalResult, NestedRequest, NestedResult, Options, Row, ProtectedWorkflowState } from "./api";
import { DataTable } from "./components";
import { KnnFields, defaultKnnModel, validateKnnSettings } from "./KnnSettings";

const countMethods = new Set(["kbest", "chi2", "anova", "mutual_info", "rfe", "forward", "backward",
  "l1", "elastic_net", "select_from_model", "random_forest"]);
const wrapperMethods = new Set(["rfecv", "forward", "backward"]);

type Draft = { sessionId: string; datasetFingerprint?: string; task: string; options: Options; family: string; outerFolds: number; innerFolds: number;
  split: string; splitColumn: string; method: string; counts: string; scalers: string[]; modelParams: string;
  percentile: number; selectorFolds: number };

export function buildNestedRequest(draft: Draft, catalog: Capabilities, columns: string[]): NestedRequest {
  if (!["classification", "regression"].includes(draft.task)) throw new Error("Choisissez explicitement classification ou régression à l’import.");
  const schema = catalog.nested_evaluation?.properties;
  const methods = catalog.options.properties.selection_method?.enum ?? [];
  if (!schema || !methods.includes(draft.method)) throw new Error("Le serveur ne publie pas cette méthode de sélection.");
  if (draft.task === "regression" && draft.method === "chi2") throw new Error("Chi-Square exige une classification.");
  const families = schema.family?.enum ?? [];
  if (!families.includes(draft.family) || (draft.task === "regression" && draft.family === "logistic"))
    throw new Error("Ce modèle n’est pas disponible pour la tâche choisie.");
  const validFolds = (value: number, field: string) => {
    const limits = schema[field];
    if (!Number.isInteger(value) || value < (limits?.minimum ?? 2) || value > (limits?.maximum ?? 5))
      throw new Error("Le nombre de plis doit être dans les limites du serveur.");
  };
  validFolds(draft.outerFolds, "outer_folds");
  validFolds(draft.innerFolds, "inner_folds");
  if (!["stratified", "kfold", "group", "time"].includes(draft.split))
    throw new Error("Stratégie de plis inconnue.");
  if (draft.split === "stratified" && draft.task !== "classification"
      || draft.split === "kfold" && draft.task !== "regression") throw new Error("La stratégie de plis est incompatible avec la tâche.");
  if (draft.options.sparse_output && draft.family === "gradient_boosting")
    throw new Error("Gradient boosting exige une entrée dense.");
  if (["group", "time"].includes(draft.split) && (!draft.splitColumn || !columns.includes(draft.splitColumn)))
    throw new Error("Choisissez une colonne de groupe ou de date présente dans le fichier.");
  if (draft.splitColumn && !["group", "time"].includes(draft.split)) throw new Error("Colonne de découpage inattendue.");
  let params: unknown;
  try { params = JSON.parse(draft.modelParams); }
  catch { throw new Error("Les paramètres du modèle doivent être un tableau JSON valide."); }
  if (!Array.isArray(params) || params.length < 1 || params.length > 4 || params.some(item =>
    item === null || typeof item !== "object" || Array.isArray(item) || Object.values(item).some(value =>
      value !== null && !["string", "number", "boolean"].includes(typeof value)
      || typeof value === "number" && !Number.isFinite(value))))
    throw new Error("Indiquez de 1 à 4 objets JSON contenant uniquement des paramètres scalaires.");
  if (draft.family === "knn" && params.some(item => {
    const value = item as Record<string, unknown>;
    return Object.keys(value).some(key => !["n_neighbors", "metric", "weights", "batch_size"].includes(key))
      || (value.n_neighbors !== undefined && (!Number.isInteger(value.n_neighbors) || (value.n_neighbors as number) < 1 || (value.n_neighbors as number) > 1000))
      || (value.metric !== undefined && !["euclidean", "manhattan"].includes(value.metric as string))
      || (value.weights !== undefined && !["uniform", "distance"].includes(value.weights as string))
      || (value.batch_size !== undefined && (!Number.isInteger(value.batch_size) || (value.batch_size as number) < 1 || (value.batch_size as number) > 1024));
  })) throw new Error("Paramètres KNN invalides : voisins 1–1000, distance euclidean/manhattan, poids uniform/distance.");
  const counts = draft.counts.trim() ? draft.counts.split(",").map(value => Number(value.trim())) : [];
  if (counts.length > 4 || counts.some(value => !Number.isInteger(value) || value < 1 || value > 200)
      || counts.length > 0 && !countMethods.has(draft.method))
    throw new Error("Indiquez au plus quatre nombres de variables entre 1 et 200 pour cette méthode.");
  const availableScalers = schema.scalers?.items?.enum ?? ["none", "standard", "robust", "minmax"];
  if (draft.scalers.length > 4 || draft.scalers.some(value => !availableScalers.includes(value)))
    throw new Error("Une échelle choisie n’est pas prise en charge par le serveur.");
  if (Math.max(1, counts.length) * Math.max(1, draft.scalers.length) * params.length > 16)
    throw new Error("La recherche est limitée à 16 combinaisons de configurations.");
  const options: Options = { ...draft.options, selection_method: draft.method };
  if (draft.method === "percentile") {
    if (!Number.isInteger(draft.percentile) || draft.percentile < 1 || draft.percentile > 100)
      throw new Error("Le pourcentage doit être entre 1 et 100.");
    options.selection_percentile = draft.percentile;
  }
  if (wrapperMethods.has(draft.method)) {
    validFolds(draft.selectorFolds, "inner_folds");
    options.selection_folds = draft.selectorFolds;
  }
  return { session_id: draft.sessionId, ...(draft.datasetFingerprint ? { dataset_fingerprint: draft.datasetFingerprint } : {}), options, family: draft.family,
    outer_folds: draft.outerFolds, inner_folds: draft.innerFolds,
    time_column: draft.split === "time" ? draft.splitColumn : null,
    group_column: draft.split === "group" ? draft.splitColumn : null,
    selection_counts: counts, scalers: draft.scalers, model_params: params as NestedRequest["model_params"] };
}

const metricLabel: Record<string, string> = { accuracy: "Accuracy", balanced_accuracy: "Balanced accuracy",
  precision: "Précision", recall: "Rappel", f1: "F1", roc_auc: "ROC-AUC", pr_auc: "PR-AUC",
  f1_macro: "F1 macro", f1_weighted: "F1 pondéré", mae: "MAE", rmse: "RMSE", r2: "R²" };
const score = (value: number | null | undefined) => value == null ? "Indisponible" : value.toLocaleString("fr-FR", { maximumSignificantDigits: 8 });
const description = (value: Record<string, unknown>) => Object.keys(value).length ? JSON.stringify(value) : "Configuration courante";
const knnDescription = (value: Record<string, unknown>) => {
  const settings = { ...defaultKnnModel, ...value };
  return `${settings.n_neighbors} voisins · ${settings.metric === "manhattan" ? "Manhattan" : "Euclidienne"} · ${settings.weights === "distance" ? "selon la distance" : "uniforme"}`;
};

export function finalResultMatchesReservation(result: FinalResult, reservation: FinalPartition,
                                               datasetFingerprint?: string): boolean {
  return result.status === "completed" && result.protocol === "final_holdout_evaluation"
    && result.dataset_fingerprint === datasetFingerprint
    && result.protocol_fingerprint === reservation.protocol_fingerprint
    && result.final_test_positions.length === reservation.final_test_positions.length
    && result.final_test_positions.every((position, index) => position === reservation.final_test_positions[index])
    && result.predictions.length === result.targets.length
    && result.predictions.length === result.final_test_row_count;
}

export function finalInvalidationMessage(evaluated: boolean, reservationValid: boolean, protectedReservation: boolean): string {
  if (evaluated) return "Les réglages ont changé après le calcul officiel : ce résultat ne décrit plus la configuration affichée. Le test final de cette session a déjà été utilisé et ne peut pas être recalculé. Importez le fichier dans une nouvelle session protégée, réservez un nouveau test, puis évaluez la nouvelle configuration.";
  if (reservationValid) return "Les réglages du modèle ont changé : les résultats précédents ne décrivent plus cette configuration. La réservation du test final reste valide ; relancez la Nested CV sur le développement, puis calculez le test final une fois.";
  if (protectedReservation) return "Les réglages ont changé et la réservation protégée doit être vérifiée. Revenez à l’import protégé pour confirmer le protocole avant toute évaluation finale.";
  return "Les réglages ont changé : les résultats précédents ne décrivent plus cette configuration. Réservez le test final avec ce protocole, puis relancez la Nested CV sur le développement avant le calcul final.";
}

export function NestedResults({ result, selectionMethod, family, request }: { result: NestedResult; selectionMethod: string; family: string; request?: NestedRequest | null }) {
  const summaryRows: Row[] = Object.entries(result.outer_summary).map(([key, item]) => ({
    Métrique: metricLabel[key] ?? key, Moyenne: score(item.mean), "Écart-type": score(item.std), Plis: item.folds,
  }));
  const globalRows: Row[] = Object.entries(result.global_metrics).filter(([key]) => key !== "confusion_matrix")
    .map(([key, value]) => ({ Métrique: metricLabel[key] ?? key, "Valeur sur les prédictions externes": score(value as number) }));
  return <div className="nested-results" aria-label="Résultats Nested CV">
    <p className="notice">Résultat calculé et validation externe réalisée sur les données de cette exécution. Les scores internes choisissent une configuration ; les plis externes évaluent ce choix sur des lignes écartées de cet ajustement. Les moyennes et écarts-types sont descriptifs. Les plis répétés partagent des observations et sont dépendants : aucune supériorité générale ni incertitude indépendante n’est validée ici.</p>
    {request && <p className="muted">Protocole demandé : {request.outer_folds} plis externes ; {request.inner_folds} plis internes{wrapperMethods.has(selectionMethod) ? ` ; ${String(request.options.selection_folds ?? 3)} plis du sélecteur enveloppe` : ""}. Ces trois niveaux ont des rôles distincts.</p>}
    {request && family === "knn" && <p className="muted">KNN demandé : {request.model_params.map(params => knnDescription(params)).join(" ; ")}.</p>}
    {result.split_mode === "time" && <p className="notice">Résultat temporel descriptif. La disponibilité réelle des variables à l’instant de prédiction n’est pas vérifiée par ce découpage. Sans snapshots historiques ou journal horodaté, aucune performance de prévision opérationnelle n’est validée.</p>}
    <section className="nested-external" aria-labelledby="nested-external-title">
      <h3 id="nested-external-title">Résultats des plis externes</h3>
      <p>{result.outer_folds.length} plis · {result.predicted_row_positions.length} observations évaluées · {result.unscored_row_positions.length} non évaluées · découpage {result.split_mode} · modèle {family} · sélection {selectionMethod}</p>
      {result.unscored_row_positions.length > 0 && <p className="muted">Positions non évaluées : {result.unscored_row_positions.join(", ")}</p>}
      <h4>Moyenne et écart-type descriptifs des plis externes</h4><DataTable rows={summaryRows} />
      <h4>Métriques globales sur les prédictions externes</h4><DataTable rows={globalRows} />
      {Array.isArray(result.global_metrics.confusion_matrix) && <><h4>Matrice de confusion globale</h4>
        <DataTable rows={(result.global_metrics.confusion_matrix as number[][]).map((row, index) => ({
          "Classe réelle": String(result.classes?.[index] ?? index),
          ...Object.fromEntries(row.map((value, column) => [`Prédit ${String(result.classes?.[column] ?? column)}`, value])),
        }))} /></>}
      {result.task === "classification" && result.classes?.length === 2 && !("roc_auc" in result.global_metrics) &&
        <p className="muted">ROC-AUC et PR-AUC indisponibles pour les prédictions externes de ce protocole.</p>}
      {result.outer_folds.map(fold => <details key={fold.fold} className="nested-fold">
        <summary>Pli externe {fold.fold} · {fold.validation_row_positions.length} observations · {fold.selected_features.length} features</summary>
        <p>Temps : {score(fold.elapsed_seconds)} s · fits de pipeline : {fold.pipeline_fit_count ?? "indisponible"}</p>
        {(fold.metric_warnings ?? []).map((warning, index) => <p key={index} className="notice">{warning}</p>)}
        <DataTable rows={Object.entries(fold.metrics).filter(([key]) => key !== "confusion_matrix")
          .map(([key, value]) => ({ Métrique: metricLabel[key] ?? key, Valeur: score(value as number) }))} />
        {Array.isArray(fold.metrics.confusion_matrix) && <><h4>Matrice de confusion du pli</h4>
          <DataTable rows={(fold.metrics.confusion_matrix as number[][]).map((row, index) => ({
            "Classe réelle": String(result.classes?.[index] ?? index),
            ...Object.fromEntries(row.map((value, column) => [`Prédit ${String(result.classes?.[column] ?? column)}`, value])),
          }))} /></>}
        <p>Configuration retenue : sélection {selectionMethod} ; prétraitement {description(fold.selected_config.preprocessing)} ; modèle {family === "knn" ? knnDescription(fold.selected_config.model) : description(fold.selected_config.model)}.</p>
        <p>Features retenues : {fold.selected_features.join(", ") || "Aucune"}.</p>
        <section aria-label={`Recherche interne du pli ${fold.fold}`}>
          <h4>Recherche interne · pli externe {fold.fold}</h4>
          <p>Métrique de sélection : {result.scoring_inner}. Ces scores ne sont pas une performance finale.</p>
          <DataTable rows={fold.inner_search.map((item, index) => ({
            Configuration: index + 1, Prétraitement: description(item.preprocessing), Modèle: description(item.model),
            "Score interne moyen": score(item.mean), "Scores des plis internes": item.scores.map(score).join(" ; "),
          }))} />
        </section>
      </details>)}
    </section>
  </div>;
}

export function NestedEvaluationPanel({ sessionId, datasetFingerprint, columns, target, task, options, busy, initialReservation, reservedProtocol, protectedState, protectedMode = false, processingComplete = false, onTaskChange }: {
  sessionId: string; datasetFingerprint?: string; columns: string[]; target: string; task: string; options: Options; busy: boolean;
  initialReservation?: FinalPartition | null; reservedProtocol?: FinalPartitionRequest | null;
  protectedState?: ProtectedWorkflowState | null;
  protectedMode?: boolean; processingComplete?: boolean;
  onTaskChange: (task: "classification" | "regression") => void;
}) {
  const [catalog, setCatalog] = useState<Capabilities | null>(null);
  const [catalogError, setCatalogError] = useState("");
  const [retry, setRetry] = useState(0);
  const [family, setFamily] = useState(task === "classification" ? "logistic" : "linear");
  const [outerFolds, setOuterFolds] = useState(3);
  const [innerFolds, setInnerFolds] = useState(3);
  const [split, setSplit] = useState(reservedProtocol?.split === "group" ? "group" : reservedProtocol?.split === "time" ? "time" : task === "regression" ? "kfold" : "stratified");
  const [splitColumn, setSplitColumn] = useState(reservedProtocol?.group_column ?? reservedProtocol?.time_column ?? "");
  const [method, setMethod] = useState(task === "regression" && options.selection_method === "chi2"
    ? "auto" : String(options.selection_method ?? "auto"));
  const [counts, setCounts] = useState("");
  const [scalers, setScalers] = useState<string[]>([]);
  const [modelParams, setModelParams] = useState("[{}]");
  const [knn, setKnn] = useState({ ...defaultKnnModel });
  const [percentile, setPercentile] = useState(Number(options.selection_percentile ?? 50));
  const [selectorFolds, setSelectorFolds] = useState(Number(options.selection_folds ?? 3));
  const [result, setResult] = useState<NestedResult | null>(null);
  const [reservation, setReservation] = useState<FinalPartition | null>(initialReservation ?? null);
  const [finalResult, setFinalResult] = useState<FinalResult | null>(null);
  const [finalConsumed, setFinalConsumed] = useState(false);
  const [configurationFrozen, setConfigurationFrozen] = useState(false);
  const [developmentProcessed, setDevelopmentProcessed] = useState(processingComplete);
  const [protectedStageStatus, setProtectedStageStatus] = useState("");
  const [finalMessage, setFinalMessage] = useState(initialReservation ? "Test final réservé à l'import ; métriques finales indisponibles." : "Test final non évalué.");
  const [holdoutPercent, setHoldoutPercent] = useState(reservedProtocol ? reservedProtocol.holdout_fraction * 100 : 10);
  const [timeGapRows, setTimeGapRows] = useState(reservedProtocol?.time_gap_rows ?? 0);
  const [lastRequest, setLastRequest] = useState<NestedRequest | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [trackInMlflow, setTrackInMlflow] = useState(false);
  const [experimentName, setExperimentName] = useState("AutoPrépa");
  const requestVersion = useRef(0);
  const initialized = useRef(false);
  useEffect(() => {
    requestVersion.current += 1;
    setResult(null); setLastRequest(null); setReservation(initialReservation ?? null); setFinalResult(null);
    if (initialized.current) setFinalMessage(finalInvalidationMessage(finalConsumed, !!initialReservation, !!reservedProtocol));
    initialized.current = true; setError(""); setLoading(false);
  }, [sessionId, datasetFingerprint, target, task, options, initialReservation, reservedProtocol]);
  useEffect(() => {
    if (!protectedMode || !protectedState) return;
    if (protectedState.selection?.result) {
      setResult(protectedState.selection.result);
      setLastRequest(protectedState.selection.request);
      setProtectedStageStatus("Sélection de modèle restaurée depuis le serveur.");
    }
    setDevelopmentProcessed(protectedState.processed);
    setConfigurationFrozen(!!protectedState.frozen);
    if (protectedState.frozen) setProtectedStageStatus(`Configuration figée · ${protectedState.frozen.fingerprint.slice(0, 12)}`);
    if (protectedState.evaluation_status === "COMPLETED") setFinalConsumed(true);
  }, [protectedMode, sessionId, protectedState]);
  useEffect(() => {
    if (protectedMode && protectedState?.evaluation_status !== "COMPLETED") return;
    let cancelled = false;
    api<FinalResult>(`/final-result/${encodeURIComponent(sessionId)}`).then(stored => {
      if (cancelled || stored.status !== "completed" || stored.dataset_fingerprint !== datasetFingerprint) return;
      setFinalConsumed(true);
      setFinalMessage("Un résultat final officiel existe déjà pour cette session. Il reste enregistré, mais ne doit pas être réutilisé pour une autre configuration. Pour un nouveau calcul, importez le fichier dans une nouvelle session protégée et réservez un nouveau test.");
    }).catch(reason => { if (!cancelled && !(reason instanceof ApiError && reason.status === 404))
      setError(reason instanceof Error ? reason.message : "Vérification du test final indisponible."); });
    return () => { cancelled = true; };
  }, [sessionId, datasetFingerprint, protectedMode, protectedState?.evaluation_status]);
  useEffect(() => () => { requestVersion.current += 1; }, []);
  useEffect(() => {
    let cancelled = false;
    api<Capabilities>("/capabilities").then(data => {
      if (cancelled) return;
      if (!data.nested_evaluation?.properties.family?.enum?.length) throw new Error("Le serveur ne publie pas la validation imbriquée.");
      setCatalog(data); setCatalogError("");
    }).catch(reason => { if (!cancelled) setCatalogError(reason instanceof Error ? reason.message : "Catalogue indisponible."); });
    return () => { cancelled = true; };
  }, [retry]);
  const fields = catalog?.nested_evaluation?.properties;
  const familyChoices = (fields?.family?.enum ?? []).filter(name => task !== "regression" || name !== "logistic")
    .filter(name => !(options.sparse_output && name === "gradient_boosting"));
  const methods = catalog?.options.properties.selection_method?.enum ?? [];
  const scaleChoices = fields?.scalers?.items?.enum ?? [];
  const invalidate = () => { requestVersion.current += 1; setResult(null); setLastRequest(null);
    const validReservation = !!reservedProtocol && !!initialReservation;
    setReservation(validReservation ? initialReservation ?? null : null); setFinalResult(null);
    setFinalMessage(finalInvalidationMessage(finalConsumed, validReservation, !!reservedProtocol));
    setError(""); setLoading(false); };
  const draftRequest = () => {
    if (!catalog) throw new Error("Catalogue indisponible.");
    if (family === "knn") validateKnnSettings(knn);
    return { ...buildNestedRequest({ sessionId, datasetFingerprint, task, options, family, outerFolds, innerFolds, split, splitColumn,
      method, counts, scalers, modelParams: family === "knn" ? JSON.stringify([knn]) : modelParams,
      percentile, selectorFolds }, catalog, columns.filter(name => name !== target)),
      time_gap_rows: split === "time" ? timeGapRows : 0 };
  };
  const finalProtocol = (): FinalPartitionRequest => {
    if (reservedProtocol) return reservedProtocol;
    if (!Number.isInteger(holdoutPercent) || holdoutPercent < 1 || holdoutPercent >= 50)
      throw new Error("Le test final doit représenter entre 1 % et 49 % des lignes.");
    if (!Number.isInteger(timeGapRows) || timeGapRows < 0 || timeGapRows > 1000 || (timeGapRows && split !== "time"))
      throw new Error("Le gap temporel doit être un entier de 0 à 1 000.");
    return { session_id: sessionId, ...(datasetFingerprint ? { dataset_fingerprint: datasetFingerprint } : {}),
      mode: "final_holdout", split: split === "group" ? "group" : split === "time" ? "time" : "row",
      seed: Number(options.random_state ?? 42), stratify: split === "stratified", holdout_fraction: holdoutPercent / 100,
      group_column: split === "group" ? splitColumn : null, time_column: split === "time" ? splitColumn : null,
      time_gap_rows: split === "time" ? timeGapRows : 0, version: 1 };
  };
  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!catalog || loading) return;
    if (protectedMode && !(processingComplete || developmentProcessed)) { setError("Exécutez d’abord le traitement des données de développement."); return; }
    let request: NestedRequest;
    try {
      request = { ...draftRequest(), tracking: { enabled: trackInMlflow, experiment_name: experimentName } };
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Configuration invalide."); return; }
    const version = ++requestVersion.current;
    setResult(null); setLastRequest(null); setError(""); setLoading(true);
    try {
      const response = protectedMode
        ? await api<{ result: NestedResult }>("/protected/model-selection", request).then(value => value.result)
        : await api<NestedResult>("/evaluate-nested", request);
      requireDatasetMatch(datasetFingerprint, response.contract?.dataset_fingerprint);
      if (requestVersion.current === version) { setResult(response); setLastRequest(request); setConfigurationFrozen(false); }
    }
    catch (reason) {
      if (requestVersion.current === version)
        setError(reason instanceof Error ? reason.message : "Évaluation indisponible.");
    }
    finally { if (requestVersion.current === version) setLoading(false); }
  }
  async function freezeProtectedConfiguration() {
    if (!protectedMode || !(processingComplete || developmentProcessed) || !result || !lastRequest || loading) return;
    setLoading(true); setError("");
    try {
      const frozen = await api<{ configuration_fingerprint: string }>("/protected/freeze", lastRequest);
      setConfigurationFrozen(true);
      setProtectedStageStatus(`Configuration figée · ${frozen.configuration_fingerprint.slice(0, 12)}`);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Le serveur a refusé le gel de la configuration.");
    } finally { setLoading(false); }
  }
  async function reserveFinal() {
    if (loading || busy || finalConsumed) return;
    let request: NestedRequest;
    let protocol: FinalPartitionRequest;
    try { request = draftRequest(); protocol = finalProtocol(); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Protocole invalide."); return; }
    const version = ++requestVersion.current;
    setResult(null); setLastRequest(null); setReservation(null); setFinalResult(null);
    setFinalMessage("Réservation en cours…"); setError(""); setLoading(true);
    try {
      const reserved = await api<FinalPartition>("/final-partition", protocol);
      requireDatasetMatch(datasetFingerprint, reserved.dataset_fingerprint);
      if (requestVersion.current === version) {
        setReservation(reserved); setLastRequest(request);
        setFinalMessage("Test final réservé. Les métriques finales restent indisponibles jusqu’au calcul.");
      }
    } catch (reason) { if (requestVersion.current === version) {
      setFinalMessage("Test final non évalué."); setError(reason instanceof Error ? reason.message : "Réservation impossible.");
    } } finally { if (requestVersion.current === version) setLoading(false); }
  }
  async function runFinal() {
    if (loading || busy || !reservation || finalConsumed || protectedMode && !configurationFrozen) return;
    let request: NestedRequest;
    let protocol: FinalPartitionRequest;
    try {
      request = protectedMode && configurationFrozen && lastRequest
        ? lastRequest
        : { ...draftRequest(), tracking: { enabled: trackInMlflow, experiment_name: experimentName } };
      protocol = finalProtocol();
    }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Protocole invalide."); return; }
    const version = ++requestVersion.current;
    setFinalResult(null); setFinalMessage("Évaluation finale en cours…"); setError(""); setLoading(true);
    try {
      const response = await api<FinalResult>("/evaluate-final", { ...request, time_gap_rows: protocol.time_gap_rows, protocol });
      requireDatasetMatch(datasetFingerprint, response.dataset_fingerprint);
      if (!finalResultMatchesReservation(response, reservation, datasetFingerprint))
        throw new Error("Le résultat final ne correspond plus à la réservation. Réservez à nouveau.");
      if (requestVersion.current === version) { setFinalConsumed(true); setFinalResult(response); setFinalMessage("Évaluation finale calculée. Ce test est utilisé une seule fois dans cette session."); }
    } catch (reason) { if (requestVersion.current === version) {
      setFinalMessage("Test final non évalué."); setError(reason instanceof Error ? reason.message : "Évaluation finale impossible.");
    } } finally { if (requestVersion.current === version) setLoading(false); }
  }
  function exportResult() {
    if (!result) return;
    const interpretation = { computed: true, validated_on_executed_data: true, summary: "DESCRIPTIVE",
      generalization: "NOT VALIDATED", temporal_operational: result.split_mode === "time" ? "NOT VALIDATED" : "NOT APPLICABLE" };
    const url = URL.createObjectURL(new Blob([JSON.stringify({ request: lastRequest, result, interpretation }, null, 2)], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url; link.download = "nested_cv_result.json"; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function exportFinal() {
    if (!finalResult) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(finalResult, null, 2)], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url; link.download = "final_holdout_result.json"; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return <section className="panel nested-panel" aria-labelledby="nested-title"><details>
    <summary id="nested-title">Validation croisée imbriquée · résultats calculés</summary>
    <p>Le prétraitement, la sélection et le modèle sont réajustés dans chaque sous-train. Le score interne choisit la configuration ; les métriques externes évaluent ce choix. Entre 20 et 5 000 cibles renseignées, 16 configurations au plus.</p>
    <p className="muted">Cible : {target} · fichier courant · type de tâche configuré sur le serveur : {task}.</p>
    <label className="field">Type de tâche
      <select aria-label="Type de tâche Nested CV" value={task} disabled={busy || loading} onChange={event => onTaskChange(event.target.value as "classification" | "regression")}>
        {task === "auto" && <option value="auto">Choisir explicitement</option>}
        <option value="classification">Classification</option><option value="regression">Régression</option>
      </select>
    </label>
    <p className="muted">Changer la tâche revient à l’import pour la confirmer auprès du serveur.</p>
    {catalogError && <p role="alert" className="notice error">{catalogError}</p>}
    {!catalog && <button type="button" disabled={busy || loading} onClick={() => setRetry(value => value + 1)}>Recharger les capacités du serveur</button>}
    <form onSubmit={event => void submit(event)}><fieldset disabled={busy || loading || !catalog || task === "auto" || protectedMode && configurationFrozen}>
      <div className="advanced-grid">
        <label className="field">Modèle Nested CV<select aria-label="Modèle Nested CV" value={family} onChange={event => { invalidate(); setFamily(event.target.value); }}>
          {familyChoices.map(name => <option key={name} value={name}>{name === "knn" ? `KNN ${task === "regression" ? "régression" : "classification"}` : name}</option>)}</select></label>
        <label className="field">Plis externes<input aria-label="Plis externes" type="number" required min={fields?.outer_folds?.minimum ?? 2} max={fields?.outer_folds?.maximum ?? 5} value={outerFolds} onChange={event => { invalidate(); setOuterFolds(event.target.valueAsNumber); }} /></label>
        <label className="field">Plis internes<input aria-label="Plis internes" type="number" required min={fields?.inner_folds?.minimum ?? 2} max={fields?.inner_folds?.maximum ?? 5} value={innerFolds} onChange={event => { invalidate(); setInnerFolds(event.target.valueAsNumber); }} /></label>
        <label className="field">Stratégie de validation<select aria-label="Stratégie de validation" value={split} disabled={!!reservedProtocol} onChange={event => { invalidate(); setSplit(event.target.value); setSplitColumn(""); }}>
          {task === "classification" && <option value="stratified">Stratifiée</option>}
          {task === "regression" && <option value="kfold">KFold</option>}
          <option value="group">Groupée</option><option value="time">Temporelle</option></select></label>
        <p className="muted">Validation groupée : choisissez « Groupée » puis une colonne de groupe. Toutes les lignes d’un même groupe restent dans le même pli ; cette colonne est exclue des variables du modèle.</p>
        {(split === "group" || split === "time") && <label className="field">{split === "group" ? "Colonne de groupe" : "Colonne temporelle"}
          <select aria-label={split === "group" ? "Colonne de groupe" : "Colonne temporelle"} required value={splitColumn} disabled={!!reservedProtocol} onChange={event => { invalidate(); setSplitColumn(event.target.value); }}>
            <option value="">Choisir une colonne</option>{columns.filter(name => name !== target).map(name => <option key={name}>{name}</option>)}</select></label>}
        <label className="field">Méthode de sélection<select aria-label="Méthode Nested CV" value={method} onChange={event => { invalidate(); setMethod(event.target.value); setCounts(""); }}>
          {methods.filter(name => task !== "regression" || name !== "chi2").map(name => <option key={name}>{name}</option>)}</select></label>
        {countMethods.has(method) && <label className="field">Nombres de features à comparer (1 à 4, séparés par virgule)
          <input aria-label="Nombres de features" value={counts} placeholder="Ex. 2, 4" onChange={event => { invalidate(); setCounts(event.target.value); }} /></label>}
        {method === "percentile" && <label className="field">Pourcentage de features<input aria-label="Pourcentage Nested CV" type="number" min={1} max={100} value={percentile} onChange={event => { invalidate(); setPercentile(event.target.valueAsNumber); }} /></label>}
        {wrapperMethods.has(method) && <label className="field">Plis du sélecteur<input aria-label="Plis du sélecteur Nested CV" type="number" min={2} max={5} value={selectorFolds} onChange={event => { invalidate(); setSelectorFolds(event.target.valueAsNumber); }} /></label>}
      </div>
      <fieldset className="nested-scalers"><legend>Échelles à comparer (facultatif)</legend>
        {scaleChoices.map(name => <label key={name}><input type="checkbox" checked={scalers.includes(name)} onChange={event => { invalidate(); setScalers(current => event.target.checked ? [...current, name] : current.filter(value => value !== name)); }} /> {name}</label>)}
      </fieldset>
      {family === "knn" ? <fieldset className="knn-configuration"><legend>Réglages KNN · {task === "regression" ? "régression" : "classification"}</legend>
        <p className="muted">Valeurs par défaut : 3 voisins, distance euclidienne, poids uniformes. Le modèle est réajusté dans chaque pli.</p>
        <KnnFields prefix="Nested CV KNN" value={knn} onChange={value => { invalidate(); setKnn(value); }} />
      </fieldset> : <label className="field">Paramètres du modèle · tableau JSON de 1 à 4 objets<textarea aria-label="Paramètres du modèle Nested CV" rows={3} value={modelParams} onChange={event => { invalidate(); setModelParams(event.target.value); }} /></label>}
      {method === "chi2" && <p className="muted">Chi-Square exige des features non négatives ; choisissez MinMax si nécessaire.</p>}
      {split === "time" && <label className="field">Lignes de gap temporel<input type="number" min={0} max={1000} value={timeGapRows} disabled={!!reservedProtocol}
        onChange={event => { invalidate(); setTimeGapRows(event.target.valueAsNumber); }} /></label>}
      <label><input type="checkbox" checked={trackInMlflow} onChange={event => setTrackInMlflow(event.target.checked)} /> Enregistrer les métriques dans MLflow (facultatif)</label>
      {trackInMlflow && <label className="field">Expérience MLflow<input aria-label="Expérience MLflow" maxLength={80} value={experimentName} onChange={event => setExperimentName(event.target.value)} /></label>}
      <p className="muted">Une colonne de groupe est exclue des features ; la colonne temporelle sert uniquement au découpage. Les classes absentes d’un train provoquent une erreur explicite.</p>
      <button className="primary" type="submit" disabled={loading || busy || protectedMode && (!(processingComplete || developmentProcessed) || configurationFrozen)}>{protectedMode ? "Sélectionner le modèle sur le développement" : "Lancer la Nested CV"}</button>
    </fieldset></form>
    {loading && <p role="status">Nested CV en cours dans le worker Python… Le calcul peut durer plusieurs minutes.</p>}
    {error && <p role="alert" className="notice error">Calcul non réalisé — protocole rejeté ou configuration invalide : {error}</p>}
    {result && <><button type="button" onClick={exportResult}>Exporter les résultats Nested CV (JSON)</button>
      {protectedMode && <><p role="status">{protectedStageStatus || "Sélection calculée uniquement sur les données de développement."}</p>
        <button type="button" disabled={busy || loading || configurationFrozen || !(processingComplete || developmentProcessed)} onClick={() => void freezeProtectedConfiguration()}>{configurationFrozen ? "Configuration figée" : "Figer la configuration"}</button></>}
      {result.tracking && result.tracking.status !== "disabled" && <p role="status">Suivi MLflow : {result.tracking.message}{result.tracking.run_id ? ` (${result.tracking.run_id})` : ""}</p>}
      <NestedResults result={result} selectionMethod={method} family={family} request={lastRequest} /></>}
    <section aria-label="Évaluation du test final"><h3>Test final indépendant</h3>
      <p>{reservedProtocol ? "Le test final a été réservé avant l'exploration ; cette session n'expose que le développement pour les choix de modèle." : "Réservez le test avant de lancer une comparaison ou la Nested CV pour le protocole final. La recherche utilise ensuite uniquement les lignes de développement."}</p>
      {!reservedProtocol && <p className="notice">Une exploration antérieure du fichier entier peut avoir influencé vos choix. Réimportez le fichier en mode protégé pour une étude aveugle.</p>}
      {!reservedProtocol && <label className="field">Part du test final (%)<input type="number" min={1} max={49} value={holdoutPercent}
        onChange={event => { invalidate(); setHoldoutPercent(event.target.valueAsNumber); }} /></label>}
      {!reservedProtocol && <button type="button" disabled={busy || loading || !catalog || !!finalResult || finalConsumed} onClick={() => void reserveFinal()}>Réserver le test final</button>}
      {reservation && <><p className="muted">Réservation : {reservation.development_positions.length} lignes de développement · {reservation.final_test_positions.length} lignes de test · {reservation.embargo_positions?.length ?? 0} lignes de gap.</p>
        <button type="button" disabled={busy || loading || !!finalResult || finalConsumed || protectedMode && !configurationFrozen} onClick={() => void runFinal()}>Calculer une fois sur le test final</button></>}
      <p role="status">{finalMessage}</p>
      {finalResult && <><p>Résultat final calculé : {finalResult.family} · {finalResult.split} · {finalResult.final_test_row_count} lignes de test.</p>
        {finalResult.tracking && finalResult.tracking.status !== "disabled" && <p role="status">Suivi MLflow : {finalResult.tracking.message}{finalResult.tracking.run_id ? ` (${finalResult.tracking.run_id})` : ""}</p>}
        <button type="button" onClick={exportFinal}>Exporter le résultat final (JSON)</button>
        <p className="muted">Configuration retenue sur le développement : {description(finalResult.selected_config.preprocessing)} ; modèle {description(finalResult.effective_model_params)}.</p>
        <DataTable rows={Object.entries(finalResult.final_test_metrics).filter(([key]) => key !== "confusion_matrix")
          .map(([key, value]) => ({ Métrique: metricLabel[key] ?? key, "Test final": score(value as number | null) }))} />
        {finalResult.warnings.map((warning, index) => <p className="notice" key={index}>{warning}</p>)}</>}
    </section>
  </details></section>;
}
