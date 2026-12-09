/** Shared lifecycle for backend requests, selections and the six workflow stages. */
import { useEffect, useRef, useState } from "react";
import { api, ApiError, buildEvaluationRequest, downloadFile, featureEdaPath, resolvedChoice, requireDatasetMatch, uploadTable } from "./api";
import type { Choice, Choices, Options, EvaluationResult, Eda, Feature, Preview, Recommendation, Result, TransformationReport, Upload, FinalPartition, FinalPartitionRequest, ProtectedWorkflowState } from "./api";
import type { Configuration } from "./panels";
import type { SceneNode } from "./ScientificScene";
import { stages } from "./workflow";

const initialConfig: Configuration = { mode: "supervised", target: "", task: "auto" };
const WORKFLOW_STORAGE_KEY = "autoprepa.workflow.v1";

function savedWorkflow() {
  try { return JSON.parse(sessionStorage.getItem(WORKFLOW_STORAGE_KEY) ?? "null"); }
  catch { return null; }
}

export function useWorkflow() {
  const [step, setStep] = useState(() => savedWorkflow()?.step ?? 0);
  const [dataset, setDataset] = useState<Upload | null>(() => savedWorkflow()?.dataset ?? null);
  const [config, setConfig] = useState<Configuration>(() => savedWorkflow()?.config ?? initialConfig);
  const [configured, setConfigured] = useState(() => savedWorkflow()?.configured ?? false);
  const [reservation, setReservation] = useState<FinalPartition | null>(() => savedWorkflow()?.reservation ?? null);
  const [finalProtocol, setFinalProtocol] = useState<FinalPartitionRequest | null>(() => savedWorkflow()?.finalProtocol ?? null);
  const [protectedState, setProtectedState] = useState<ProtectedWorkflowState | null>(null);
  const [eda, setEda] = useState<Eda | null>(null);
  const [feature, setFeature] = useState<Feature | null>(null);
  const [featureError, setFeatureError] = useState("");
  const [analysisNote, setAnalysisNote] = useState("");
  const [recommendations, setRecommendations] = useState<Recommendation[] | null>(null);
  const [choices, setChoices] = useState<Choices>(() => savedWorkflow()?.choices ?? {});
  const [selected, setSelected] = useState<string | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [result, setResult] = useState<Result | null>(() => savedWorkflow()?.result ?? null);
  const [report, setReport] = useState<TransformationReport | null>(null);
  const [busy, setBusy] = useState("");
  const [processing, setProcessing] = useState(false);
  const [error, setError] = useState("");
  const [failedStep, setFailedStep] = useState<number | null>(null);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [testSize, setTestSize] = useState(() => savedWorkflow()?.testSize ?? 20);
  const [options, setOptions] = useState<Options>(() => savedWorkflow()?.options ?? {});
  const [evaluation, setEvaluation] = useState<EvaluationResult | null>(null);
  const [afterEda, setAfterEda] = useState<Eda | null>(null);
  const [pipelineReviewed, setPipelineReviewed] = useState(false);
  const lock = useRef(false);
  const context = useRef(0);

  useEffect(() => {
    if (!dataset) { sessionStorage.removeItem(WORKFLOW_STORAGE_KEY); return; }
    sessionStorage.setItem(WORKFLOW_STORAGE_KEY, JSON.stringify({ step, dataset, config, configured,
      reservation, finalProtocol, choices, result, testSize, options }));
  }, [step, dataset, config, configured, reservation, finalProtocol, choices, result, testSize, options]);

  function resetResults() {
    context.current++;
    setEda(null); setFeature(null); setFeatureError(""); setRecommendations(null); setAnalysisNote(""); setChoices({});
    setReservation(null); setFinalProtocol(null);
    setSelected(null); setPreview(null); setResult(null); setReport(null); setPipelineReviewed(false); setEvaluation(null); setAfterEda(null);
  }

  async function loadFeature(session: string, column: string, selectedChoices: Choices): Promise<Feature | null> {
    setFeatureError("");
    try { return await api<Feature>(featureEdaPath(session, column, selectedChoices)); }
    catch (reason) {
      if (reason instanceof ApiError && reason.status === 404 && reason.message.startsWith("Session")) throw reason;
      setFeatureError(`Visualisation indisponible pour cette colonne : ${column}.`);
      return null;
    }
  }

  async function perform(label: string, action: () => Promise<void>, stage = step) {
    if (lock.current) return false;
    lock.current = true;
    setBusy(label); setError(""); setFailedStep(null);
    try {
      await action();
      return true;
    } catch (reason) {
      if (reason instanceof ApiError && reason.status === 404 && reason.message.startsWith("Session")) {
        resetResults(); setDataset(null); setConfig(initialConfig); setOptions({}); setTestSize(20); setConfigured(false); setStep(0);
      }
      setError(reason instanceof Error ? reason.message : "Une erreur est survenue. Réessayez l’opération.");
      setFailedStep(stage);
      return false;
    } finally {
      lock.current = false;
      setBusy("");
    }
  }

  async function loadAnalysis() {
    if (!dataset) return;
    if (!recommendations) {
      const data = await api<{ features: Recommendation[]; sample_note?: string }>("/analyze", { session_id: dataset.session_id, dataset_fingerprint: dataset.dataset_fingerprint, options: { ...options, test_size_pct: testSize }, choices });
      setRecommendations(data.features); setAnalysisNote(data.sample_note ?? "");
    }
  }

  useEffect(() => {
    if (!dataset?.protected || !configured) { setProtectedState(null); return; }
    let cancelled = false;
    void (async () => {
      try {
        let remote: ProtectedWorkflowState | null = null;
        // This is an idempotent state read. Session operations are deliberately
        // non-blocking and return 409 while holding the session lock; retry that
        // transient contention for at most five seconds without bypassing the lock.
        for (let attempt = 0; attempt < 20 && !remote; attempt++) {
          try {
            remote = await api<ProtectedWorkflowState>(
              `/protected/state/${encodeURIComponent(dataset.session_id)}`);
          } catch (reason) {
            if (!(reason instanceof ApiError && reason.status === 409) || attempt === 19) throw reason;
            await new Promise(resolve => setTimeout(resolve, 250));
          }
        }
        if (cancelled) return;
        if (!remote) return;
        setProtectedState(remote);
        if (remote.reservation) setReservation(remote.reservation);
        if (remote.protocol) setFinalProtocol({ ...remote.protocol, session_id: dataset.session_id,
          dataset_fingerprint: dataset.dataset_fingerprint });
        if (remote.processing_result) setResult(remote.processing_result);
        if (!eda) {
          const restoredEda = await api<Eda>(`/eda/${dataset.session_id}`);
          if (!cancelled) {
            setEda(restoredEda);
            const first = restoredEda.features.find(item => item.type === "numérique") ?? restoredEda.features[0];
            if (first) setFeature(await loadFeature(dataset.session_id, first.column, choices));
          }
        }
      } catch (reason) {
        if (!cancelled) setError(reason instanceof Error ? reason.message : "La session protégée n’a pas pu être restaurée.");
      }
    })();
    return () => { cancelled = true; };
  }, [dataset?.session_id, configured]);

  async function navigate(index: number) {
    if (lock.current || index < 0 || index > 6) return;
    if (index > 0 && !configured) return;
    if (index === 6 && !result) return;
    setStep(index);
    if (index === 1 && !eda && dataset) {
      await perform("Calcul des statistiques et des distributions…", async () => {
        const data = await api<Eda>(`/eda/${dataset.session_id}`);
        setEda(data);
        const first = data.features.find(item => item.type === "numérique") ?? data.features[0];
        if (first) setFeature(await loadFeature(dataset.session_id, first.column, choices));
      }, index);
    }
    if (index >= 2 && index <= 5 && !recommendations) {
      await perform("Analyse des recommandations statistiques…", loadAnalysis, index);
    }
  }

  async function importFile(file: File, nextConfig = initialConfig, protectedMode = false) {
    const suffix = file.name.split(".").pop()?.toLowerCase();
    if (!suffix || !["csv","tsv","txt","xlsx","xls","json","parquet"].includes(suffix)) {
      setError("Format non pris en charge. Choisissez un fichier CSV, Excel, JSON ou Parquet.");
      setFailedStep(0);
      return;
    }
    await perform("Import et validation du fichier…", async () => {
      setUploadProgress(0);
      try {
        const uploaded = await uploadTable(file, setUploadProgress, protectedMode);
        if (!!uploaded.protected !== protectedMode || protectedMode && uploaded.preview.length)
          throw new ApiError("Le serveur n'a pas confirmé l'import protégé.", 502);
        if (dataset) {
          try { await api(`/session/${dataset.session_id}`, undefined, "DELETE"); }
          catch (reason) {
            if (!(reason instanceof ApiError && reason.status === 404)) {
              await api(`/session/${uploaded.session_id}`, undefined, "DELETE");
              throw reason;
            }
          }
        }
        setDataset(uploaded); setConfigured(false); setConfig(nextConfig); setStep(0); setOptions({}); setTestSize(20);
        resetResults();
      } finally {
        setUploadProgress(null);
      }
    }, 0);
  }

  function changeConfig(next: Configuration) {
    if (lock.current) return;
    resetResults(); setConfig(next); setConfigured(false);
  }

  async function configure(protocol?: FinalPartitionRequest) {
    if (!dataset) return;
    const valid = await perform("Validation de la configuration…", async () => {
      const configured = await api<{ reservation?: FinalPartition | null }>("/config", { session_id: dataset.session_id, dataset_fingerprint: dataset.dataset_fingerprint, mode: config.mode,
        target: config.mode === "supervised" ? config.target : null,
        task: config.mode === "supervised" ? config.task : "auto",
        ...(dataset.protected ? { final_protocol: protocol } : {}) });
      if (dataset.protected && (!protocol || !configured.reservation))
        throw new ApiError("Réservation finale absente après la configuration.", 502);
      if (configured.reservation) requireDatasetMatch(dataset.dataset_fingerprint, configured.reservation.dataset_fingerprint);
      resetResults(); setConfigured(true);
      setReservation(configured.reservation ?? null); setFinalProtocol(protocol ?? null);
    }, 0);
    if (valid) {
      // The next call loads EDA directly, after the server accepted the configuration.
      setStep(1);
      await perform("Calcul des statistiques et des distributions…", async () => {
        const data = await api<Eda>(`/eda/${dataset.session_id}`);
        setEda(data);
        const first = data.features.find(item => item.type === "numérique") ?? data.features[0];
        if (first) setFeature(await loadFeature(dataset.session_id, first.column, {}));
      }, 1);
    }
  }

  function compare(column: string, choice = resolvedChoice(choices, column)) {
    if (!dataset || lock.current) return;
    setSelected(column); setPreview(null);
    void perform("Calcul de la comparaison…", async () => {
      setPreview(await api("/preview", { session_id: dataset.session_id, dataset_fingerprint: dataset.dataset_fingerprint, column, choice, options: { ...options, test_size_pct: testSize } }));
    });
  }

  function choose(column: string, choice: Choice) {
    if (lock.current) return;
    const previous = resolvedChoice(choices, column);
    const previousForced = typeof previous === "string" ? previous.startsWith("type:FORCE_") : previous.type?.action.startsWith("FORCE_");
    const changesType = previousForced || (typeof choice === "string" ? choice.startsWith("type:FORCE_") : choice.type?.action.startsWith("FORCE_"));
    if (changesType && dataset) {
      void perform("Recalcul des opérations pour le type choisi…", async () => {
        const next = { ...choices, [column]: choice };
        const data = await api<{ features: Recommendation[]; sample_note?: string }>("/analyze", { session_id: dataset.session_id, dataset_fingerprint: dataset.dataset_fingerprint, options: { ...options, test_size_pct: testSize }, choices: next });
        const refreshedFeature = feature ? await loadFeature(dataset.session_id, feature.column, next) : null;
        setChoices(next); setRecommendations(data.features); setAnalysisNote(data.sample_note ?? ""); setPreview(null); setResult(null); setReport(null); setAfterEda(null); setEvaluation(null); setPipelineReviewed(false);
        setFeature(refreshedFeature);
      });
      return;
    }
    setChoices(previous => ({ ...previous, [column]: choice }));
    setResult(null); setReport(null); setPipelineReviewed(false); setPreview(null); setAfterEda(null); setEvaluation(null);
    if (step === 5) compare(column, choice);
  }

  function acceptAll() {
    if (lock.current) return;
    if (!dataset) return;
    void perform("Recalcul des recommandations initiales…", async () => {
      const data = await api<{ features: Recommendation[]; sample_note?: string }>("/analyze", { session_id: dataset.session_id, dataset_fingerprint: dataset.dataset_fingerprint, options: { ...options, test_size_pct: testSize } });
      const refreshedFeature = feature ? await loadFeature(dataset.session_id, feature.column, {}) : null;
      setChoices({}); setRecommendations(data.features); setAnalysisNote(data.sample_note ?? "");
      setFeature(refreshedFeature);
      setResult(null); setReport(null); setPipelineReviewed(false); setPreview(null); setAfterEda(null); setEvaluation(null);
    });
  }

  function changeTestSize(value: number) {
    if (lock.current) return;
    setTestSize(value);
    setPreview(null); setSelected(null); setEvaluation(null); setPipelineReviewed(false);
    setResult(null);
    setReport(null); setAfterEda(null);
  }
  function changeImbalance(next: Options) {
    if (lock.current) return;
    setOptions(current => ({ ...current, ...next }));
    setResult(null); setReport(null); setAfterEda(null);
  }

  function selectFeature(column: string) {
    if (!dataset) return;
    setFeature(null); setFeatureError("");
    void perform("Calcul de la distribution…", async () => {
      setFeature(await loadFeature(dataset.session_id, column, choices));
    });
  }

  async function run(testSize: number) {
    if (!dataset || lock.current) return;
    setResult(null); setReport(null); setAfterEda(null); setProcessing(true);
    try {
      await perform("Traitement dans le worker Python…", async () => {
        const generation = context.current;
        const next = await api<Result>(dataset.protected ? "/process-development" : "/preprocess", {
          session_id: dataset.session_id, dataset_fingerprint: dataset.dataset_fingerprint, choices, options: { ...options, test_size_pct: testSize },
        });
        if (generation !== context.current) return;
        requireDatasetMatch(dataset.dataset_fingerprint, next.dataset_fingerprint);
        setResult(next);
      }, 5);
    } finally {
      setProcessing(false);
    }
  }

  async function openExports() {
    if (!dataset || !result || !configured) return;
    setStep(6);
    if (!report) await perform("Chargement du rapport d’exécution…", async () => {
      setReport(await api(`/report/${dataset.session_id}`));
    }, 6);
  }

  async function applyOptions(next: Options) {
    if (!dataset) return false;
    return await perform("Recalcul des recommandations avec les réglages…", async () => {
      const data = await api<{ features: Recommendation[]; sample_note?: string }>("/analyze", { session_id: dataset.session_id, dataset_fingerprint: dataset.dataset_fingerprint, options: { ...next, test_size_pct: next.test_size_pct ?? testSize }, choices });
      setOptions(next); setRecommendations(data.features); setAnalysisNote(data.sample_note ?? ""); setPreview(null); setResult(null); setReport(null);
      setAfterEda(null); setEvaluation(null); setPipelineReviewed(false); setSelected(null);
      setTestSize(typeof next.test_size_pct === "number" ? next.test_size_pct : testSize);
    });
  }

  async function applyAdvisor(nextOptions: Options, nextChoices: Choices) {
    if (!dataset) return false;
    return await perform("Validation et recalcul du pipeline conseillé…", async () => {
      const data = await api<{ features: Recommendation[]; sample_note?: string }>("/analyze", {
        session_id: dataset.session_id, dataset_fingerprint: dataset.dataset_fingerprint,
        options: { ...nextOptions, test_size_pct: nextOptions.test_size_pct ?? testSize }, choices: nextChoices,
      });
      setOptions(nextOptions); setChoices(nextChoices); setRecommendations(data.features);
      setAnalysisNote(data.sample_note ?? ""); setPreview(null); setResult(null); setReport(null);
      setAfterEda(null); setEvaluation(null); setPipelineReviewed(false); setSelected(null);
      setTestSize(typeof nextOptions.test_size_pct === "number" ? nextOptions.test_size_pct : testSize);
    });
  }

  function changeFeatureEngineering(next: Options) {
    if (lock.current) return;
    setOptions(next);
    setPreview(null); setSelected(null); setEvaluation(null); setResult(null); setReport(null); setAfterEda(null);
  }

  async function evaluate(family: string, folds: number, timeColumn: string,
                          modelParams: Record<string, string | number> = {},
                          tracking?: { enabled: boolean; experiment_name: string }) {
    if (!dataset) return;
    await perform("Validation croisée dans le worker Python…", async () => {
      setEvaluation(null);
      const response = await api<EvaluationResult>("/evaluate", buildEvaluationRequest(
        dataset.session_id, dataset.dataset_fingerprint, { ...options, test_size_pct: testSize },
        family, folds, timeColumn, modelParams, tracking));
      requireDatasetMatch(dataset.dataset_fingerprint, response.contract?.dataset_fingerprint);
      setEvaluation(response);
    });
  }

  async function importConfiguration(file: File) {
    if (!dataset) return;
    await perform("Validation de la configuration importée…", async () => {
      if (file.size > 1024 * 1024) throw new Error("La configuration dépasse 1 Mio.");
      const imported = JSON.parse(await file.text());
      if (!imported || typeof imported !== "object" || Array.isArray(imported)
        || (imported.options !== undefined && (!imported.options || typeof imported.options !== "object" || Array.isArray(imported.options)))
        || (imported.choices !== undefined && (!imported.choices || typeof imported.choices !== "object" || Array.isArray(imported.choices)))) {
        throw new Error("La configuration doit contenir un objet JSON avec des options et des choix valides.");
      }
      if (imported.schema_version !== 1 || imported.mode !== config.mode || imported.target !== (config.mode === "supervised" ? config.target : null)
        || imported.task !== (config.mode === "supervised" ? config.task : "auto")) throw new Error("La version, le mode, la cible et la tâche doivent correspondre à la session courante.");
      const data = await api<{ features: Recommendation[]; sample_note?: string }>("/analyze", { session_id: dataset.session_id, options: imported.options, choices: imported.choices });
      const refreshedFeature = feature ? await loadFeature(dataset.session_id, feature.column, imported.choices ?? {}) : null;
      setOptions(imported.options ?? {}); setChoices(imported.choices ?? {}); setRecommendations(data.features); setAnalysisNote(data.sample_note ?? "");
      setFeature(refreshedFeature);
      setTestSize(imported.options?.test_size_pct ?? 20); setPreview(null); setSelected(null);
      setResult(null); setReport(null); setAfterEda(null); setEvaluation(null); setPipelineReviewed(false);
    });
  }

  async function inspectResults() {
    if (!dataset || !result || !configured) return;
    await perform("Analyse du tableau transformé…", async () => {
      setAfterEda(await api(`/results-eda/${dataset.session_id}`));
    });
  }

  async function prepareExcel() {
    if (!dataset || !result || !configured) return;
    await perform("Préparation du dataset Excel…", async () => {
      await api("/export-excel", { session_id: dataset.session_id, dataset_fingerprint: dataset.dataset_fingerprint });
      setResult(previous => previous ? { ...previous, downloads: [...new Set([...previous.downloads, "full_xlsx"])] } : previous);
    });
  }

  async function closeSession() {
    if (!dataset) return;
    await perform("Fermeture de la session…", async () => {
      await api(`/session/${dataset.session_id}`, undefined, "DELETE");
      resetResults(); setDataset(null); setConfigured(false); setConfig(initialConfig); setOptions({}); setTestSize(20); setStep(0);
    });
  }

  async function download(kind: string) {
    if (!dataset || !result || !configured || !result.downloads.includes(kind)) return;
    await perform("Téléchargement du fichier…", () => downloadFile(dataset.session_id, kind), 6);
  }

  const completed = [configured, !!eda, !!recommendations, pipelineReviewed, pipelineReviewed, !!result, !!report];
  const nodes: SceneNode[] = stages.map((stage, index) => ({
    label: stage.short,
    state: failedStep === index ? "error" : index === step ? "active"
      : completed[index] ? index === 6 && result?.warnings.length ? "warning" : "complete" : "pending",
    disabled: !!busy || (index > 0 && !configured) || (index === 6 && !result),
  }));

  return { step, dataset, config, configured, reservation, finalProtocol, protectedState, eda, feature, featureError, recommendations, choices, selected, preview, result, report,
    busy, processing, error, uploadProgress, testSize, pipelineReviewed, nodes, options, evaluation, afterEda, analysisNote,
    applyOptions, applyAdvisor, changeFeatureEngineering, evaluate, inspectResults, prepareExcel, importConfiguration, closeSession, download,
    changeTestSize, changeImbalance, setPipelineReviewed, navigate, importFile, changeConfig, configure, compare, choose,
    acceptAll, selectFeature, run, openExports,
  };
}
