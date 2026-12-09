"""Loopback FastAPI service with bounded uploads and isolated dataset workers."""

import asyncio
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import tempfile
from threading import Lock
import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from python_multipart import MultipartParser
from python_multipart.multipart import parse_options_header
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from isolated_processing import ProcessLimits, run_isolated
import web_processing as work
from web_contracts import AnalysisRequest, EncodingAssistantRequest, DiagnosisRequest, PipelineExplanationRequest, PipelineAdvisorRequest, Evaluation, NestedEvaluation, FinalEvaluation, Execute, Preview, SessionRequest, WebOptions, FinalPartitionRequest
from protocol_contracts import RECIPE_VERSION, PROTOCOL_VERSION
from experiment_tracking import track_completed
from encoding_assistant import check_connection, recommend
from dataset_diagnosis import Diagnosis, interpret
from pipeline_explainer import interpret as interpret_pipeline
from pipeline_advisor import interpret as interpret_advisor

LOG = logging.getLogger(__name__)
MIB = 1024 ** 2
SUFFIXES = {".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json", ".parquet"}
ORIGIN_DEV = "http://localhost:5173"
ORIGINS = {ORIGIN_DEV, "http://127.0.0.1:8000", "http://localhost:8000"}


class Configure(SessionRequest):
    """Describe the learning mode and optional supervised target."""
    mode: Literal["supervised", "unsupervised"]
    target: str | None = None
    task: Literal["auto", "classification", "regression"] = "auto"
    final_protocol: FinalPartitionRequest | None = None


@dataclass
class Session:
    """Keep only metadata and server-owned file references in the API process."""
    folder: Path
    path: Path
    name: str
    expires: float
    dataset_fingerprint: str = ""
    target: str | None = None
    task: str = "auto"
    configured: bool = False
    output: Path | None = None
    output_key: str | None = None
    analysis_key: str | None = None
    final_reservation: dict | None = None
    final_protocol: dict | None = None
    final_evaluated: bool = False
    final_tracking: dict | None = None
    protected: bool = False
    advisor_preview: dict | None = None
    evaluation_status: str = "NOT_STARTED"
    development_selection: dict | None = None
    frozen_configuration: dict | None = None
    processing_result: dict | None = None
    lock: Lock = field(default_factory=Lock)


class SessionStore:
    """Expire idle sessions and serialize work on each dataset."""

    def __init__(self, root, ttl):
        """Initialize the private directory and session registry."""
        self.root = root
        self.ttl = ttl
        self.sessions = {}
        self.lock = Lock()
        self.database = self.root / "sessions.sqlite3"
        self.root.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.database) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, state TEXT NOT NULL)")

    def persist(self, key, session):
        state = {"folder": str(session.folder), "path": str(session.path), "name": session.name,
            "expires_at": time.time() + max(0, session.expires - time.monotonic()),
            "dataset_fingerprint": session.dataset_fingerprint, "target": session.target,
            "task": session.task, "configured": session.configured,
            "output": str(session.output) if session.output else None, "output_key": session.output_key,
            "analysis_key": session.analysis_key, "final_reservation": session.final_reservation,
            "final_protocol": session.final_protocol, "final_evaluated": session.final_evaluated,
            "final_tracking": session.final_tracking, "protected": session.protected}
        state["evaluation_status"] = session.evaluation_status
        state["development_selection"] = session.development_selection
        state["frozen_configuration"] = session.frozen_configuration
        state["processing_result"] = session.processing_result
        with sqlite3.connect(self.database, timeout=30) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("INSERT INTO sessions(id,state) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET state=excluded.state",
                               (key, json.dumps(state, ensure_ascii=False)))
            connection.commit()

    def restore(self, key):
        with sqlite3.connect(self.database, timeout=30) as connection:
            row = connection.execute("SELECT state FROM sessions WHERE id=?", (key,)).fetchone()
        if row is None:
            return None
        state = json.loads(row[0])
        folder, path = Path(state["folder"]), Path(state["path"])
        if not folder.is_dir() or not path.is_file() or state["expires_at"] <= time.time():
            return None
        session = Session(folder, path, state["name"], time.monotonic() + state["expires_at"] - time.time(),
            state["dataset_fingerprint"], state["target"], state["task"], state["configured"],
            Path(state["output"]) if state["output"] else None, state["output_key"], state["analysis_key"],
            state["final_reservation"], state["final_protocol"], state["final_evaluated"],
            state["final_tracking"], state["protected"], evaluation_status=state.get("evaluation_status", "NOT_STARTED"))
        session.development_selection = state.get("development_selection")
        session.frozen_configuration = state.get("frozen_configuration")
        session.processing_result = state.get("processing_result")
        if session.output is not None and not session.output.is_dir():
            session.output, session.output_key = None, None
        return session

    def claim_final_evaluation(self, key, session):
        with sqlite3.connect(self.database, timeout=30) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT state FROM sessions WHERE id=?", (key,)).fetchone()
            state = json.loads(row[0]) if row else {}
            if state.get("evaluation_status", "NOT_STARTED") != "NOT_STARTED":
                connection.rollback()
                return False
            state["evaluation_status"] = "IN_PROGRESS"
            connection.execute("UPDATE sessions SET state=? WHERE id=?",
                               (json.dumps(state, ensure_ascii=False), key))
            connection.commit()
        session.evaluation_status = "IN_PROGRESS"
        return True

    def clean(self):
        """Remove expired directories when they have no active reader or writer."""
        with self.lock:
            expired = []
            for key, session in list(self.sessions.items()):
                if session.expires <= time.monotonic() and session.lock.acquire(blocking=False):
                    expired.append(self.sessions.pop(key))
        for session in expired:
            shutil.rmtree(session.folder, ignore_errors=True)

    @contextmanager
    def use(self, key, *, configured=True, expected_fingerprint=None):
        """Pin a session for the duration of an operation."""
        self.clean()
        with self.lock:
            session = self.sessions.get(key)
            if session is None:
                session = self.restore(key)
                if session is not None:
                    self.sessions[key] = session
            if session is None:
                raise HTTPException(404, "Session introuvable ou expirée. Importez à nouveau le fichier.")
            if not session.lock.acquire(blocking=False):
                raise HTTPException(409, "Une opération est déjà en cours pour cette session.")
        try:
            if configured and not session.configured:
                raise HTTPException(409, "Configurez la session avant de continuer.")
            if expected_fingerprint is not None and expected_fingerprint != session.dataset_fingerprint:
                raise HTTPException(409, "Le jeu de données a changé ; rechargez les résultats.")
            yield session
        finally:
            session.expires = time.monotonic() + self.ttl
            self.persist(key, session)
            session.lock.release()


def safe_name(value):
    """Sanitize the display name and validate its tabular extension."""
    name = (value or "").replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^\w. ()-]", "_", name)[:180] if len(name) <= 180 else (
        re.sub(r"[^\w. ()-]", "_", Path(name).stem)[:160] + Path(name).suffix[:16])
    suffix = Path(name).suffix.lower()
    if suffix not in SUFFIXES:
        raise HTTPException(415, "Format non pris en charge.")
    return name, suffix


async def stream_upload(request, folder, limit):
    """Stream exactly one multipart file into a server-generated filename."""
    media, params = parse_options_header(request.headers.get("content-type", ""))
    boundary = params.get(b"boundary", b"")
    if media != b"multipart/form-data" or not 1 <= len(boundary) <= 200:
        raise HTTPException(415, "Envoyez un fichier multipart dans le champ file.")
    total = size = 0
    header_name = bytearray()
    header_value = bytearray()
    headers = {}
    name = suffix = None
    finished = False

    def header_field(data, start, end):
        """Collect the current multipart header name."""
        header_name.extend(data[start:end])

    def header_data(data, start, end):
        """Collect the current multipart header value."""
        header_value.extend(data[start:end])

    def header_end():
        """Store one parsed multipart header."""
        headers[bytes(header_name).lower()] = bytes(header_value)
        header_name.clear()
        header_value.clear()

    def part_begin():
        """Reject additional multipart parts."""
        if name is not None:
            raise HTTPException(422, "Un seul fichier est autorisé.")

    def headers_finished():
        """Validate the multipart field name and sanitize the submitted filename."""
        nonlocal name, suffix
        disposition, fields = parse_options_header(headers.get(b"content-disposition", b""))
        if disposition != b"form-data" or fields.get(b"name") != b"file" or b"filename" not in fields:
            raise HTTPException(422, "Le champ file est obligatoire.")
        name, suffix = safe_name(fields[b"filename"].decode("utf-8", errors="replace"))

    def part_data(data, start, end):
        """Write a bounded chunk without buffering the dataset in the API."""
        nonlocal size
        size += end - start
        if size > limit:
            raise HTTPException(413, "Fichier trop volumineux pour la limite configurée.")
        handle.write(memoryview(data)[start:end])

    def end():
        """Record that the closing multipart boundary was parsed."""
        nonlocal finished
        finished = True

    raw = folder / "upload"
    try:
        with raw.open("wb") as handle:
            parser = MultipartParser(boundary, {
                "on_part_begin": part_begin, "on_header_field": header_field, "on_header_value": header_data,
                "on_header_end": header_end, "on_headers_finished": headers_finished, "on_part_data": part_data,
                "on_end": end,
            })
            async for chunk in request.stream():
                total += len(chunk)
                if total > limit + 64 * 1024:
                    raise HTTPException(413, "Fichier trop volumineux pour la limite configurée.")
                await run_in_threadpool(parser.write, chunk)
            parser.finalize()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, "Envoi de fichier incomplet ou illisible.") from exc
    if not finished or not size or name is None:
        raise HTTPException(422, "Fichier vide ou incomplet.")
    path = raw.rename(folder / ("dataset" + suffix))
    return path, name


def worker_call(function, args):
    """Return controlled input failures without leaking parser internals."""
    try:
        return function(*args), None
    except work.InputError as exc:
        return None, str(exc)


def isolated(function, *args, limits):
    """Run a trusted job and map worker failures to user-facing HTTP statuses."""
    try:
        (result, error), usage = run_isolated(worker_call, function, args, limits=limits, with_usage=True)
    except TimeoutError as exc:
        raise HTTPException(504, "Délai de traitement dépassé.") from exc
    except (MemoryError, RuntimeError, ValueError, OSError) as exc:
        message = str(exc)
        if re.search("mémoire|memory|allocat|budget", message, re.I):
            raise HTTPException(507, "Limite mémoire atteinte pendant le traitement.") from exc
        LOG.exception("Échec du traitement isolé (%s)", type(exc).__name__)
        raise HTTPException(422, "Traitement impossible pour ces données ou ces options.") from exc
    if error:
        raise HTTPException(422, error)
    return result, {"elapsed_seconds": round(usage.elapsed_seconds, 3), "peak_rss_bytes": usage.peak_rss_bytes}


def create_app(*, max_table_bytes=None, ttl=1800, limits=None, frontend=None, storage_root=None):
    """Build the local API with configurable storage and worker budgets."""
    limit = max_table_bytes if max_table_bytes is not None else int(os.getenv("AUTOPREP_MAX_TABLE_MB", "200")) * MIB
    limits = limits or ProcessLimits(int(os.getenv("AUTOPREP_WORKER_MB", "2048")) * MIB,
                                     float(os.getenv("AUTOPREP_TIMEOUT_SECONDS", "120")))
    if limit <= 0 or ttl <= 0:
        raise ValueError("Les limites d'import et de session doivent être positives.")

    durable_root = Path(storage_root or os.getenv("AUTOPREP_DATA_DIR", Path.cwd() / ".autoprepa-data"))

    @asynccontextmanager
    async def lifespan(app):
        """Own all dataset storage and run periodic expiry cleanup."""
        durable_root.mkdir(parents=True, exist_ok=True)
        app.state.store = SessionStore(durable_root, ttl)
        LOG.info("AutoPrépa PID %s — API chargée ; cache descriptif partagé ; délai worker %.0f s.",
                 os.getpid(), limits.timeout_seconds)

        async def sweep():
            """Remove idle uploads even when there is no incoming traffic."""
            while True:
                await asyncio.sleep(min(30, ttl))
                await run_in_threadpool(app.state.store.clean)

        task = asyncio.create_task(sweep())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="Auto-Préprocesseur local", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    app.add_middleware(CORSMiddleware, allow_origins=[ORIGIN_DEV], allow_methods=["GET", "POST", "DELETE"],
                       allow_headers=["Content-Type"], expose_headers=["Content-Disposition"])

    @app.middleware("http")
    async def local_origin(request, call_next):
        """Reject API access initiated by an unexpected browser origin."""
        origin = request.headers.get("origin")
        if (request.url.path.startswith("/api/") and origin and origin not in ORIGINS
                and origin != str(request.base_url).rstrip("/")):
            return JSONResponse({"detail": "Origine non autorisée."}, status_code=403)
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        """Return a readable validation error without echoing submitted data."""
        fields = ", ".join(".".join(str(p) for p in error["loc"][1:]) for error in exc.errors())
        return JSONResponse({"detail": f"Paramètres invalides : {fields or 'requête'}."}, status_code=422)

    @app.post("/api/upload")
    async def upload(request: Request):
        """Stream, validate and register a dataset in a random session."""
        store = app.state.store
        await run_in_threadpool(store.clean)
        protected = request.query_params.get("protected") == "1"
        key = secrets.token_urlsafe(24)
        folder = store.root / key
        folder.mkdir()
        try:
            path, name = await stream_upload(request, folder, limit)
            result, usage = await run_in_threadpool(lambda: isolated(work.upload_summary, path, limit, protected, limits=limits))
            with store.lock:
                session = Session(folder, path, name, time.monotonic() + ttl,
                                  result["dataset_fingerprint"], protected=protected)
                store.sessions[key] = session
                store.persist(key, session)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return {"session_id": key, "filename": name, **result, "protected": protected, "worker": usage}

    @app.post("/api/config")
    def configure(body: Configure):
        """Validate the requested configuration and discard stale results."""
        if (body.mode == "supervised") != bool(body.target):
            raise HTTPException(422, "Sélectionnez une cible uniquement en mode supervisé.")
        if body.mode == "unsupervised" and body.task != "auto":
            raise HTTPException(422, "La tâche doit être automatique en mode non supervisé.")
        with app.state.store.use(body.session_id, configured=False,
                                 expected_fingerprint=body.dataset_fingerprint) as session:
            if session.protected and (body.mode != "supervised" or body.task not in {"classification", "regression"}
                                      or body.final_protocol is None):
                raise HTTPException(422, "Le protocole protégé exige une cible, une tâche explicite et un découpage final.")
            if not session.protected and body.final_protocol is not None:
                raise HTTPException(422, "Ce fichier a été importé en mode standard ; réimportez-le en mode protégé.")
            if session.final_evaluated or session.evaluation_status != "NOT_STARTED":
                raise HTTPException(409, "Le test final a déjà été évalué ; importez à nouveau le fichier.")
            isolated(work.validate_config, session.path, limit, body.target, body.task, limits=limits)
            protocol = body.final_protocol.model_dump(exclude={"session_id", "dataset_fingerprint"}) if body.final_protocol else None
            if body.final_protocol and (body.final_protocol.session_id != body.session_id
                                        or body.final_protocol.dataset_fingerprint != session.dataset_fingerprint):
                raise HTTPException(409, "Protocole final lié à un autre fichier.")
            reservation = isolated(work.final_partition, session.path, limit, body.target, protocol,
                                   limits=limits)[0] if protocol else None
            changed = ((session.target, session.task) != (body.target, body.task)
                       or session.final_protocol != protocol)
            if changed:
                session.analysis_key = None
                (session.folder / "analysis.json").unlink(missing_ok=True)
                (session.folder / "analysis.joblib").unlink(missing_ok=True)
            if changed and session.output:
                shutil.rmtree(session.output, ignore_errors=True)
                session.output = None
                session.output_key = None
            session.final_protocol = protocol
            session.final_reservation = reservation
            session.target, session.task, session.configured = body.target, body.task, True
        return {"mode": body.mode, "target": body.target, "task": body.task,
                "dataset_fingerprint": session.dataset_fingerprint,
                "reservation": {**reservation, "dataset_fingerprint": session.dataset_fingerprint} if reservation else None}

    @app.get("/api/eda/{session_id}")
    def dataset_eda(session_id: str):
        """Return descriptive statistics and bounded association matrices."""
        with app.state.store.use(session_id) as session:
            return isolated(work.eda, session.path, limit, session.target, session.task,
                            session.final_reservation if session.protected else None, limits=limits)[0]

    @app.delete("/api/session/{session_id}")
    def close_session(session_id: str):
        with app.state.store.use(session_id, configured=False) as session:
            shutil.rmtree(session.folder)
            with app.state.store.lock:
                app.state.store.sessions.pop(session_id, None)
        return {"closed": True}

    @app.get("/api/eda/{session_id}/feature/{column:path}")
    def column_eda(session_id: str, column: str, display_type: Literal["AUTO", "FORCE_NUMERIC", "FORCE_CATEGORICAL", "FORCE_DATE", "FORCE_TEXT"] = "AUTO"):
        """Return distribution and boxplot data for one dataset column."""
        with app.state.store.use(session_id) as session:
            return isolated(work.feature_eda, session.path, limit, column, session.target, session.task, display_type,
                            session.final_reservation if session.protected else None, limits=limits)[0]

    @app.post("/api/analyze")
    def analyze(body: AnalysisRequest):
        """Return justified preprocessing recommendations."""
        with app.state.store.use(body.session_id, expected_fingerprint=body.dataset_fingerprint) as session:
            started = time.monotonic()
            payload = body.model_dump(exclude={"session_id", "dataset_fingerprint"})
            key = hashlib.sha256(json.dumps(
                [session.dataset_fingerprint, session.target, session.task,
                 session.final_reservation["protocol_fingerprint"] if session.protected else None, payload], sort_keys=True, ensure_ascii=False,
            ).encode("utf-8")).hexdigest()
            cached = session.folder / "analysis.json"
            if session.analysis_key == key and cached.is_file():
                if session.output is not None and session.output_key != key:
                    shutil.rmtree(session.output, ignore_errors=True)
                    session.output = None
                    session.output_key = None
                result = json.loads(cached.read_text(encoding="utf-8"))
                LOG.info("Recommandations en cache : %.3f s", time.monotonic() - started)
                return JSONResponse(result, headers={"X-Analysis-Cache": "HIT"})
            try:
                result, usage = isolated(work.analyze, session.path, limit, session.target, session.task,
                                         payload["options"], payload["choices"], session.folder / "analysis.joblib",
                                         session.final_reservation if session.protected else None, limits=limits)
            except HTTPException as exc:
                LOG.warning("Échec des recommandations après %.3f s (HTTP %s)",
                            time.monotonic() - started, exc.status_code)
                if exc.status_code == 504:
                    raise HTTPException(504, f"L’analyse des recommandations a dépassé la limite de {limits.timeout_seconds:g} s. "
                                        "Réessayez lorsque le serveur est moins sollicité ; aucun résultat n’a été enregistré.") from exc
                raise
            pending = session.folder / "analysis.tmp"
            pending.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            pending.replace(cached)
            if session.output is not None and session.output_key != key:
                shutil.rmtree(session.output, ignore_errors=True)
                session.output = None
                session.output_key = None
            session.analysis_key = key
            LOG.info("Recommandations calculées : %.3f s, worker %.3f s, pic %s octets",
                     time.monotonic() - started, usage["elapsed_seconds"], usage["peak_rss_bytes"])
            return JSONResponse(result, headers={"X-Analysis-Cache": "MISS"})

    @app.get("/api/encoding-assistant/check")
    def encoding_assistant_check():
        return check_connection()

    @app.post("/api/encoding-assistant/recommend")
    def encoding_assistant_recommend(body: EncodingAssistantRequest):
        with app.state.store.use(body.session_id, expected_fingerprint=body.dataset_fingerprint) as session:
            if not session.configured:
                raise HTTPException(409, "Configurez d'abord la tâche.")
            metadata = isolated(work.encoding_assistant_metadata, session.path, limit,
                                session.target, session.task, body.options.model_dump(),
                                body.model_dump()["choices"], body.features,
                                session.final_reservation if session.protected else None, limits=limits)[0]
            return recommend(metadata, session.task)

    @app.post("/api/dataset-diagnosis")
    def dataset_diagnosis(body: DiagnosisRequest):
        with app.state.store.use(body.session_id, expected_fingerprint=body.dataset_fingerprint) as session:
            payload = isolated(work.diagnose_dataset, session.path, limit, session.target, session.task,
                               body.options.model_dump(), body.model_dump()["choices"],
                               session.dataset_fingerprint,
                               session.final_reservation if session.protected else None, limits=limits)[0]
            report = Diagnosis.model_validate(payload).model_dump()
            return Diagnosis.model_validate(interpret(report) if body.interpret else report).model_dump()

    @app.post("/api/pipeline-explanation")
    def pipeline_explanation(body: PipelineExplanationRequest):
        with app.state.store.use(body.session_id, expected_fingerprint=body.dataset_fingerprint) as session:
            if not session.configured:
                raise HTTPException(409, "Configurez d'abord la tâche.")
            report = isolated(work.explain_pipeline, session.path, limit, session.target, session.task,
                              body.options.model_dump(), body.model_dump()["choices"],
                              session.dataset_fingerprint,
                              session.final_reservation if session.protected else None, limits=limits)[0]
            return interpret_pipeline(report) if body.interpret else report

    @app.post("/api/pipeline-advisor")
    def pipeline_advisor(body: PipelineAdvisorRequest):
        with app.state.store.use(body.session_id, expected_fingerprint=body.dataset_fingerprint) as session:
            if not session.configured:
                raise HTTPException(409, "Configurez d'abord la tâche.")
            if body.cancel:
                session.advisor_preview = None
                return {"status": "cancelled"}
            if body.confirmed and not body.recommendation_id:
                raise HTTPException(422, "Choisissez une recommandation à confirmer.")
            if body.confirmed and (session.advisor_preview is None or
                                   session.advisor_preview["recommendation_id"] != body.recommendation_id):
                raise HTTPException(409, "Prévisualisez la recommandation avant confirmation.")
            if body.ordinal_action == "analyze":
                from ordinal_advisor import analyze as analyze_ordinal
                if not body.share_category_labels:
                    return analyze_ordinal([], False)
                try:
                    metadata = isolated(work.ordinal_advisor_metadata, session.path, limit,
                        session.target, session.task, body.options.model_dump(), body.model_dump()["choices"],
                        body.ordinal_features, body.ordinal_max_categories, body.ordinal_max_label_length,
                        session.final_reservation if session.protected else None, limits=limits)[0]
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
                return analyze_ordinal(metadata, True)
            if body.ordinal_action == "preview":
                try:
                    result = isolated(work.ordinal_advisor_preview, session.path, limit,
                        session.target, session.task, body.options.model_dump(), body.model_dump()["choices"],
                        session.dataset_fingerprint, body.ordinal_column, body.ordinal_order,
                        body.ordinal_max_categories, body.ordinal_max_label_length,
                        session.final_reservation if session.protected else None, limits=limits)[0]
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
                if body.confirmed:
                    if result != session.advisor_preview:
                        session.advisor_preview = None
                        raise HTTPException(409, "La configuration a changé ; recommencez la revue.")
                    session.advisor_preview = None
                    return {"status": "confirmed", "preview": result}
                session.advisor_preview = result
                return result
            try:
                result = isolated(work.advise_pipeline, session.path, limit, session.target, session.task,
                                  body.options.model_dump(), body.model_dump()["choices"],
                                  session.dataset_fingerprint, body.recommendation_id,
                                  session.final_reservation if session.protected else None, limits=limits)[0]
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            if body.confirmed:
                if result != session.advisor_preview:
                    session.advisor_preview = None
                    raise HTTPException(409, "La configuration a changé ; recommencez la revue.")
                session.advisor_preview = None
                return {"status": "confirmed", "preview": result}
            session.advisor_preview = result if body.recommendation_id else None
            return result if body.recommendation_id else (interpret_advisor(result) if body.interpret else result)

    @app.post("/api/selection-preview")
    def selection_preview(body: AnalysisRequest):
        with app.state.store.use(body.session_id, expected_fingerprint=body.dataset_fingerprint) as session:
            return isolated(work.selection_preview, session.path, limit, session.target, session.task,
                            body.options.model_dump(), body.model_dump()["choices"],
                            session.final_reservation if session.protected else None, limits=limits)[0]

    @app.get("/api/capabilities")
    def capabilities():
        """Publish the actual validated settings rather than a second frontend catalog."""
        from importlib.util import find_spec
        evaluation = Evaluation.model_json_schema()
        families = evaluation["properties"]["family"]["enum"]
        evaluation["properties"]["family"]["enum"] = [family for family in families
            if family not in {"xgboost", "lightgbm"} or find_spec(family) is not None]
        nested_evaluation = NestedEvaluation.model_json_schema()
        nested_evaluation["properties"]["family"]["enum"] = evaluation["properties"]["family"]["enum"]
        return {"options": WebOptions.model_json_schema(), "defaults": WebOptions().model_dump(),
                "recipe_schema_version": RECIPE_VERSION, "protocol_version": PROTOCOL_VERSION,
                "final_partition": FinalPartitionRequest.model_json_schema(),
                "evaluation": evaluation,
                "nested_evaluation": nested_evaluation,
                "final_evaluation": FinalEvaluation.model_json_schema(),
                "formats": sorted(SUFFIXES), "session_ttl_seconds": ttl,
                "limits": {"upload_bytes": limit, "worker_bytes": limits.memory_bytes, "timeout_seconds": limits.timeout_seconds}}

    @app.post("/api/evaluate")
    def evaluate(body: Evaluation):
        with app.state.store.use(body.session_id, expected_fingerprint=body.dataset_fingerprint) as session:
            if session.final_protocol is not None:
                reserved = session.final_protocol
                if reserved["split"] == "group":
                    raise HTTPException(422, "La comparaison exploratoire ne prend pas en charge les plis groupés ; utilisez la Nested CV.")
                if reserved["split"] == "time" and body.time_column != reserved["time_column"]:
                    raise HTTPException(422, "Utilisez la colonne temporelle de la réservation.")
                if reserved["split"] == "time" and reserved["time_gap_rows"]:
                    raise HTTPException(422, "La comparaison exploratoire ne prend pas en charge le gap temporel ; utilisez la Nested CV.")
            result = isolated(work.evaluate, session.path, limit, session.target, session.task,
                            body.options.model_dump(), body.family, body.folds, body.time_column, body.candidates,
                            body.model_params, session.final_reservation, limits=limits)[0]
            result["tracking"] = track_completed("cv", result,
                {**body.model_dump(), "task": session.task}, body.tracking.model_dump())
            return result

    @app.post("/api/evaluate-nested")
    def evaluate_nested(body: NestedEvaluation):
        with app.state.store.use(body.session_id, expected_fingerprint=body.dataset_fingerprint) as session:
            if session.final_protocol is not None:
                reserved = session.final_protocol
                if (body.group_column != reserved["group_column"]
                        or body.time_column != reserved["time_column"]
                        or body.time_gap_rows != reserved["time_gap_rows"]):
                    raise HTTPException(422, "La stratégie Nested CV doit correspondre à la réservation finale.")
            result = isolated(work.evaluate_nested, session.path, limit, session.target, session.task,
                            body.options.model_dump(), body.family, body.outer_folds,
                            body.inner_folds, body.time_column, body.group_column,
                            body.selection_counts, body.scalers, body.model_params,
                            body.time_gap_rows, session.final_reservation, limits=limits)[0]
            result["tracking"] = track_completed("nested_cv", result,
                {**body.model_dump(), "task": session.task}, body.tracking.model_dump())
            return result

    def protected_evaluation_signature(body):
        payload = body.model_dump(exclude={"session_id", "dataset_fingerprint", "tracking", "protocol"})
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                         separators=(",", ":")).encode("utf-8")).hexdigest()

    @app.post("/api/protected/model-selection")
    def protected_model_selection(body: NestedEvaluation):
        with app.state.store.use(body.session_id, expected_fingerprint=body.dataset_fingerprint) as session:
            if session.frozen_configuration or session.evaluation_status != "NOT_STARTED":
                raise HTTPException(409, "La configuration est figée ou l’évaluation finale a commencé.")
            if not session.protected or session.final_reservation is None or session.output is None:
                raise HTTPException(409, "Terminez le traitement de développement après réservation avant la sélection du modèle.")
            reserved = session.final_protocol
            if (body.group_column != reserved["group_column"] or body.time_column != reserved["time_column"]
                    or body.time_gap_rows != reserved["time_gap_rows"]):
                raise HTTPException(422, "La validation doit respecter le protocole réservé.")
            result = isolated(work.evaluate_nested, session.path, limit, session.target, session.task,
                body.options.model_dump(), body.family, body.outer_folds, body.inner_folds,
                body.time_column, body.group_column, body.selection_counts, body.scalers,
                body.model_params, body.time_gap_rows, session.final_reservation, limits=limits)[0]
            signature = protected_evaluation_signature(body)
            session.development_selection = {"fingerprint": signature, "result": result,
                "request": body.model_dump(),
                "dataset_fingerprint": session.dataset_fingerprint,
                "protocol_fingerprint": session.final_reservation["protocol_fingerprint"]}
            session.frozen_configuration = None
            return {"status": "completed", "configuration_fingerprint": signature, "result": result}

    @app.post("/api/protected/freeze")
    def freeze_protected_configuration(body: NestedEvaluation):
        with app.state.store.use(body.session_id, expected_fingerprint=body.dataset_fingerprint) as session:
            signature = protected_evaluation_signature(body)
            selected = session.development_selection
            if (not session.protected or session.final_reservation is None or session.output is None
                    or not selected or selected["fingerprint"] != signature
                    or selected["dataset_fingerprint"] != session.dataset_fingerprint
                    or selected["protocol_fingerprint"] != session.final_reservation["protocol_fingerprint"]):
                raise HTTPException(409, "La sélection du modèle doit être terminée avec la configuration actuelle.")
            if session.frozen_configuration:
                if session.frozen_configuration.get("fingerprint") == signature:
                    return {"status": "frozen", "configuration_fingerprint": signature,
                            "integrity": session.frozen_configuration["integrity"]}
                raise HTTPException(409, "La configuration finale est déjà figée et ne peut pas être modifiée.")
            frozen = {"fingerprint": signature, "dataset_fingerprint": session.dataset_fingerprint,
                "protocol_fingerprint": session.final_reservation["protocol_fingerprint"],
                "target": session.target, "task": session.task,
                "selected_configuration": selected["result"]}
            frozen["integrity"] = hashlib.sha256(json.dumps(frozen, sort_keys=True,
                ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
            session.frozen_configuration = frozen
            return {"status": "frozen", "configuration_fingerprint": signature,
                    "integrity": frozen["integrity"]}

    @app.get("/api/protected/state/{session_id}")
    def protected_workflow_state(session_id: str):
        with app.state.store.use(session_id) as session:
            if not session.protected:
                raise HTTPException(409, "Cette route est réservée aux sessions protégées.")
            return {"processed": session.output is not None and session.output.is_dir(),
                    "selection": session.development_selection,
                    "frozen": session.frozen_configuration,
                    "processing_result": session.processing_result,
                    "reservation": session.final_reservation,
                    "protocol": session.final_protocol,
                    "target": session.target,
                    "task": session.task,
                    "evaluation_status": session.evaluation_status}

    @app.post("/api/evaluate-final")
    def evaluate_final(body: FinalEvaluation):
        with app.state.store.use(body.session_id, expected_fingerprint=body.dataset_fingerprint) as session:
            if session.final_evaluated or session.evaluation_status != "NOT_STARTED":
                raise HTTPException(409, "Le test final a déjà été évalué dans cette session. Importez à nouveau pour une nouvelle étude.")
            if session.final_reservation is None or session.final_protocol != body.protocol.model_dump(exclude={"session_id", "dataset_fingerprint"}):
                raise HTTPException(409, "Réservez le test final avec ce protocole avant le calcul.")
            if session.protected:
                frozen = session.frozen_configuration
                signature = protected_evaluation_signature(body)
                if not frozen or frozen.get("fingerprint") != signature:
                    raise HTTPException(409, "La configuration finale doit être sélectionnée et figée avant l’évaluation.")
                integrity_payload = {key: value for key, value in frozen.items() if key != "integrity"}
                integrity = hashlib.sha256(json.dumps(integrity_payload, sort_keys=True,
                    ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
                if (integrity != frozen.get("integrity") or frozen.get("dataset_fingerprint") != session.dataset_fingerprint
                        or frozen.get("protocol_fingerprint") != session.final_reservation["protocol_fingerprint"]
                        or frozen.get("target") != session.target or frozen.get("task") != session.task):
                    raise HTTPException(409, "L’intégrité de la configuration figée n’est plus valide.")
            if not app.state.store.claim_final_evaluation(body.session_id, session):
                raise HTTPException(409, "L’évaluation finale a déjà été démarrée ; une nouvelle tentative est interdite.")
            result = isolated(work.evaluate_final, session.path, limit, session.target, session.task,
                            body.options.model_dump(), body.family, body.outer_folds, body.inner_folds,
                            body.time_column, body.group_column, body.selection_counts, body.scalers,
                            body.model_params,
                            body.protocol.model_dump(exclude={"session_id", "dataset_fingerprint"}),
                            body.time_gap_rows, session.final_reservation, limits=limits)[0]
            pending = session.folder / "final_evaluation.tmp"
            pending.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            pending.replace(session.folder / "final_evaluation.json")
            session.final_evaluated = True
            session.evaluation_status = "COMPLETED"
            session.final_tracking = track_completed("final_holdout", result,
                {**body.model_dump(), "task": session.task}, body.tracking.model_dump())
            result["tracking"] = session.final_tracking
            return result

    @app.get("/api/final-result/{session_id}")
    def final_result(session_id: str):
        with app.state.store.use(session_id) as session:
            stored = session.folder / "final_evaluation.json"
            if not session.final_evaluated or not stored.is_file():
                raise HTTPException(404, "Le test final n'a pas été évalué.")
            result = json.loads(stored.read_text(encoding="utf-8"))
            if (result.get("dataset_fingerprint") != session.dataset_fingerprint
                    or result.get("target") != session.target or result.get("task") != session.task
                    or session.final_reservation is None
                    or result.get("protocol_fingerprint") != session.final_reservation["protocol_fingerprint"]):
                raise HTTPException(409, "Le résultat final ne correspond plus à la session configurée.")
            result["tracking"] = session.final_tracking or {"status": "disabled", "message": "", "run_id": None}
            return result

    @app.post("/api/final-partition")
    def final_partition(body: FinalPartitionRequest):
        """Reserve original rows only; M1 does not train or score a final model."""
        with app.state.store.use(body.session_id, expected_fingerprint=body.dataset_fingerprint) as session:
            if session.final_evaluated:
                raise HTTPException(409, "Le test final a déjà été évalué dans cette session.")
            protocol = body.model_dump(exclude={"session_id", "dataset_fingerprint"})
            if session.protected:
                if session.final_protocol != protocol or session.final_reservation is None:
                    raise HTTPException(409, "Modifiez le protocole à l'import et revalidez la configuration.")
                return {**session.final_reservation, "dataset_fingerprint": session.dataset_fingerprint}
            result = isolated(work.final_partition, session.path, limit, session.target,
                              protocol, limits=limits)[0]
            session.final_protocol = protocol
            session.final_reservation = result
            return {**result, "dataset_fingerprint": session.dataset_fingerprint}

    @app.get("/api/results-eda/{session_id}")
    def results_eda(session_id: str):
        with app.state.store.use(session_id) as session:
            if session.output is None:
                raise HTTPException(404, "Lancez le traitement avant l’analyse des résultats.")
            return isolated(work.result_eda, session.output, limits=limits)[0]

    @app.post("/api/export-excel")
    def export_excel(body: SessionRequest):
        with app.state.store.use(body.session_id, expected_fingerprint=body.dataset_fingerprint) as session:
            if session.output is None:
                raise HTTPException(404, "Lancez le traitement avant de préparer l’export Excel.")
            isolated(work.export_excel, session.output, limits=limits)
            return {"download": "full_xlsx"}

    @app.post("/api/preview")
    def preview(body: Preview):
        """Return the before/after preview for one selected transformation."""
        with app.state.store.use(body.session_id, expected_fingerprint=body.dataset_fingerprint) as session:
            return isolated(work.preview, session.path, limit, session.target, session.task, body.column, body.model_dump()["choice"], body.options.model_dump(),
                            session.folder / "analysis.joblib",
                            session.final_reservation if session.protected else None,
                            limits=limits)[0]

    @app.post("/api/preprocess")
    def preprocess(body: Execute):
        """Fit and atomically publish a new set of session exports."""
        with app.state.store.use(body.session_id, expected_fingerprint=body.dataset_fingerprint) as session:
            if session.protected:
                raise HTTPException(409, "L'export 20 % est un flux distinct ; ouvrez une session standard pour l'exécuter.")
            payload = body.model_dump(exclude={"session_id", "dataset_fingerprint"})
            key = hashlib.sha256(json.dumps([session.dataset_fingerprint, session.target,
                session.task, payload], sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
            output = Path(tempfile.mkdtemp(prefix="export-", dir=session.folder))
            try:
                result, usage = isolated(work.execute, session.path, limit, session.target, session.task,
                                         body.options.model_dump(), body.model_dump()["choices"], output, session.name,
                                         session.folder / "analysis.joblib", limits=limits)
            except BaseException:
                shutil.rmtree(output, ignore_errors=True)
                raise
            if session.output:
                shutil.rmtree(session.output, ignore_errors=True)
            session.output = output
            session.output_key = key
            LOG.info("Prétraitement terminé : worker %.3f s, pic %s octets ; étapes réelles %s",
                     usage["elapsed_seconds"], usage["peak_rss_bytes"], json.dumps(result.get("timings", {})))
            return {**result, "worker": usage}

    @app.post("/api/process-development")
    def process_development(body: Execute):
        """Process only reserved development rows for a protected session."""
        with app.state.store.use(body.session_id, expected_fingerprint=body.dataset_fingerprint) as session:
            if not session.protected or session.final_reservation is None:
                raise HTTPException(409, "Cette opération exige une réservation protégée valide.")
            payload = body.model_dump(exclude={"session_id", "dataset_fingerprint"})
            key = hashlib.sha256(json.dumps([session.dataset_fingerprint, session.target,
                session.task, payload, session.final_reservation["protocol_fingerprint"]],
                sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
            output = Path(tempfile.mkdtemp(prefix="development-export-", dir=session.folder))
            try:
                result, usage = isolated(work.execute_development, session.path, limit,
                    session.target, session.task, body.options.model_dump(),
                    body.model_dump()["choices"], output, session.name,
                    session.final_reservation, session.folder / "analysis.joblib", limits=limits)
            except BaseException:
                shutil.rmtree(output, ignore_errors=True)
                raise
            if session.output:
                shutil.rmtree(session.output, ignore_errors=True)
            session.output, session.output_key = output, key
            session.processing_result = {**result, "worker": usage}
            return session.processing_result

    @app.get("/api/report/{session_id}")
    def report(session_id: str):
        """Return the most recent transformation report."""
        with app.state.store.use(session_id) as session:
            if session.output is None:
                raise HTTPException(404, "Lancez le prétraitement pour générer le rapport.")
            return json.loads((session.output / "report.json").read_text(encoding="utf-8"))

    @app.get("/api/download/{session_id}/{kind}")
    def download(session_id: str, kind: Literal["train", "test", "full", "train_provenance", "report_xlsx", "full_xlsx", "report_json", "preprocessor"]):
        """Stream a fixed export name and keep the session pinned while reading."""
        lease = app.state.store.use(session_id)
        session = lease.__enter__()
        try:
            if session.output is None:
                raise HTTPException(404, "Aucun fichier exporté pour cette session.")
            filename = work.DOWNLOADS[kind]
            path = session.output / filename
            if not path.is_file():
                raise HTTPException(404, "Préparez cet export avant de le télécharger.")
            media = ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                     if kind in {"report_xlsx", "full_xlsx"} else "application/json" if kind == "report_json"
                     else "application/octet-stream" if kind == "preprocessor" else "text/csv")

            async def chunks():
                """Release the session even if the download disconnects."""
                try:
                    with path.open("rb") as handle:
                        while chunk := await run_in_threadpool(handle.read, MIB):
                            yield chunk
                finally:
                    lease.__exit__(None, None, None)

            return StreamingResponse(chunks(), media_type=media,
                                     headers={"Content-Disposition": f'attachment; filename="{filename}"'})
        except BaseException:
            lease.__exit__(None, None, None)
            raise

    dist = Path(frontend) if frontend is not None else Path(__file__).parent / "frontend" / "dist"
    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
