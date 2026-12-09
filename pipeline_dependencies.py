"""Read-only execution dependencies derived from the AutoPrépa call graph.

This describes the engine. It never constructs or executes an alternative engine.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


SOURCE = {
    "export": "app_preprocess.run_preprocessing; web_processing.execute",
    "cross_validation": "model_evaluation.compare_preprocessing; sklearn Pipeline/cross_val_score",
    "nested_cv": "nested_cv._pipeline; nested_cross_validate; TrainingResampledClassifier.fit",
}


class OperationNode(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    stage: str
    scope: str
    condition: str
    operation_ids: list[str] = Field(default_factory=list)


class DependencyRule(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    operation_id: str
    required_predecessors: list[str]
    required_successors: list[str]
    forbidden_before: list[str]
    conditional_on: str
    applicable_tasks: list[str]
    evidence: str
    severity: str


class OrderFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    kind: str
    severity: str
    operation_ids: list[str]
    evidence: dict[str, str | int | bool]
    explanation: str
    suggested_action: str


class ExecutionPath(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    source: str
    order: list[str]
    nodes: list[OperationNode]
    rules: list[DependencyRule]

    @model_validator(mode="after")
    def valid_graph(self):
        ids = [node.id for node in self.nodes]
        if len(ids) != len(set(ids)) or ids != self.order:
            raise ValueError("Execution path contains duplicate or unordered node IDs")
        known = set(ids)
        for rule in self.rules:
            if rule.operation_id not in known or not set(rule.required_predecessors + rule.required_successors + rule.forbidden_before) <= known:
                raise ValueError("Dependency references an unknown operation")
        return self


class DependencyReport(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: str
    paths: list[ExecutionPath]
    findings: list[OrderFinding]
    order_change: str


def _path(name, stages, operations, edges, task):
    """Attach M8.2 IDs to actual execution stages, preserving branch boundaries."""
    map_steps = {
        "raw_clean": {"nettoyage", "clean_missing_tokens", "clean_variants", "clean_numeric_text",
                      "clean_dates", "clean_impossible", "duplicates"},
        "type": {"type", "target"}, "outliers": {"outliers"}, "numeric_imputation": {"missing"},
        "numeric_distribution": {"distribution"}, "numeric_scaling": {"scaling"},
        "categorical_encoding": {"encoding"}, "dates": {"dates"}, "text": {"text"},
        "feature_engineering": {"feature_engineering"}, "selection": {"selection"},
    }
    nodes = [OperationNode(id=f"{name}:{stage}", stage=stage, scope=(
        "validation" if "validation" in stage or stage == "test_transform" else
        "train" if stage not in {"split", "fold_split", "inner_split", "outer_split"} else "boundary"),
        condition=("numeric columns" if stage in {"outliers", "numeric_imputation", "numeric_distribution", "numeric_scaling"}
                   else "categorical columns" if stage in {"categorical_imputation", "categorical_encoding"}
                   else "date columns" if stage == "dates" else "text columns" if stage == "text"
                   else "supervised target encoding or LOO encoding" if stage == "train_oof_encoding"
                   else "configured classification resampling" if stage == "resampling" else "always"),
        operation_ids=[op["id"] for op in operations if op["step"] in map_steps.get(stage, ())])
        for stage in stages]
    node_ids = {node.stage: node.id for node in nodes}
    incoming = {stage: [] for stage in stages}
    outgoing = {stage: [] for stage in stages}
    for before, after, _ in edges:
        if before not in node_ids or after not in node_ids:
            raise ValueError("Unknown stage in dependency edge")
        incoming[after].append(node_ids[before])
        outgoing[before].append(node_ids[after])
    rules = [DependencyRule(id=f"{name}:{stage}:dependency", operation_id=node_ids[stage],
        required_predecessors=incoming[stage], required_successors=outgoing[stage],
        forbidden_before=incoming[stage], conditional_on="; ".join(condition for before, after, condition in edges
                                                          if after == stage and condition) or "always",
        applicable_tasks=["classification"] if stage == "resampling" else ["classification", "regression", "auto"],
        evidence=SOURCE[name], severity="high" if stage in {"selection", "resampling", "validation", "test_transform"}
        else "medium") for stage in stages]
    return ExecutionPath(id=name, source=SOURCE[name], order=[node.id for node in nodes], nodes=nodes, rules=rules)


def analyze_order(path: ExecutionPath, order: list[str]):
    """Validate a supplied counterfactual order; no state or pipeline is changed."""
    if len(order) != len(path.order) or set(order) != set(path.order):
        raise ValueError("Order must contain every known operation exactly once")
    positions = {identifier: index for index, identifier in enumerate(order)}
    violations = []
    for rule in path.rules:
        for predecessor in rule.required_predecessors:
            if positions[predecessor] >= positions[rule.operation_id]:
                violations.append({"before": predecessor, "after": rule.operation_id,
                                   "rule_id": rule.id, "severity": rule.severity})
    return violations


def suggest_adjacent_swap(path: ExecutionPath, order: list[str]):
    """Offer a unique local correction only for one directly inverted dependency."""
    violations = analyze_order(path, order)
    if len(violations) != 1:
        return None
    pair = violations[0]
    left, right = order.index(pair["after"]), order.index(pair["before"])
    if right != left + 1:
        return None
    proposed = list(order)
    proposed[left], proposed[right] = proposed[right], proposed[left]
    if analyze_order(path, proposed):
        return None
    return {"before": order, "after": proposed, "affected_operations": [pair["before"], pair["after"]],
            "reason": "The required predecessor must execute before its dependent operation.",
            "applicable": False}


def build(options, choices, target, task, operations):
    """Describe actual export/CV/nested paths and detect configuration dependencies."""
    core = ["raw_clean", "type", "categorical_imputation", "outliers", "numeric_imputation",
            "numeric_distribution", "numeric_scaling", "categorical_encoding", "dates", "text",
            "train_oof_encoding", "feature_engineering", "selection"]
    core_edges = [("raw_clean", "type", "always"),
                  ("type", "categorical_imputation", "categorical columns"),
                  ("type", "outliers", "numeric columns"),
                  ("categorical_imputation", "outliers", "categorical KNN uses raw numeric predictors"),
                  ("outliers", "numeric_imputation", "numeric columns; numeric KNN internally scales train data"),
                  ("numeric_imputation", "numeric_distribution", "numeric columns"),
                  ("numeric_distribution", "numeric_scaling", "numeric columns"),
                  ("categorical_imputation", "categorical_encoding", "categorical columns"),
                  ("categorical_encoding", "train_oof_encoding", "supervised encoding on train"),
                  ("text", "train_oof_encoding", "train component matrix is complete"),
                  ("numeric_scaling", "feature_engineering", "numeric inputs"),
                  ("train_oof_encoding", "feature_engineering", "supervised encoded inputs use out-of-fold train values"),
                  ("dates", "feature_engineering", "derived date inputs"),
                  ("text", "feature_engineering", "derived text inputs"),
                  ("feature_engineering", "selection", "always")]
    export_stages = ["split", *core, "test_transform"]
    export_edges = [("split", "raw_clean", "train-only fit"), *core_edges,
                    ("selection", "test_transform", "fitted train state")]
    if options["imbalance_method"] != "none" and task == "classification":
        export_stages.append("resampling")
        export_edges.append(("test_transform", "resampling", "web export path"))
        export_edges.append(("selection", "resampling", "train features only"))
    cv_stages = ["fold_split", *core, "model_fit", "validation"]
    cv_edges = [("fold_split", "raw_clean", "fold-local fit"), *core_edges,
                ("selection", "model_fit", "train fold"), ("model_fit", "validation", "held-out fold")]
    nested_stages = ["inner_split", *core]
    nested_edges = [("inner_split", "raw_clean", "inner-train only"), *core_edges]
    if options["imbalance_method"] != "none" and task == "classification":
        nested_stages.append("resampling")
        nested_edges.append(("selection", "resampling", "inner-train only"))
        nested_edges.append(("resampling", "model_fit", "classification wrapper"))
    else:
        nested_edges.append(("selection", "model_fit", "inner-train only"))
    nested_stages += ["model_fit", "validation", "outer_refit", "outer_validation"]
    nested_edges += [("model_fit", "validation", "inner validation"),
                     ("validation", "outer_refit", "selected configuration only"),
                     ("outer_refit", "outer_validation", "outer train only")]
    paths = [_path("export", export_stages, operations, export_edges, task),
             _path("cross_validation", cv_stages, operations, cv_edges, task),
             _path("nested_cv", nested_stages, operations, nested_edges, task)]
    findings = []
    fe = options["feature_engineering"]["operations"]
    outputs = {op["output"]: op["id"] for op in fe}
    for index, operation in enumerate(fe):
        related = [op["id"] for op in operations if op["step"] == "feature_engineering"
                   and op["parameters"].get("operation_id") == operation["id"]]
        for source in operation["inputs"]:
            if source == target and target is not None:
                findings.append(OrderFinding(id=f"fe_target_input:{index}", kind="confirmed", severity="high",
                    operation_ids=related, evidence={"input_kind": "target"},
                    explanation="Feature engineering receives only X; the target is unavailable as an input.",
                    suggested_action="Choose an available numeric intermediate feature."))
            elif source in outputs:
                findings.append(OrderFinding(id=f"fe_derived_input:{index}", kind="confirmed", severity="high",
                    operation_ids=related, evidence={"input_kind": "generated_output"},
                    explanation="Every feature-engineering operation reads the same input matrix; list order cannot supply another operation's output.",
                    suggested_action="Use an existing numeric intermediate input or create this feature in a separate supported pipeline."))
    if options["imbalance_method"] != "none" and task != "classification":
        findings.append(OrderFinding(id="resampling_task", kind="confirmed", severity="high",
            operation_ids=[], evidence={"task": task},
            explanation="Resampling requires a classification target; the export and nested paths reject this configuration.",
            suggested_action="Disable imbalance handling for this task."))
    if options["imbalance_method"] != "none" and task == "classification" and options["sparse_output"]:
        findings.append(OrderFinding(id="nested_sparse_resampling", kind="confirmed", severity="high",
            operation_ids=["nested_cv:resampling"], evidence={"sparse_output": True},
            explanation="The nested pipeline rejects resampling when sparse output is configured.",
            suggested_action="Use dense output or disable resampling before nested evaluation."))
    if options["imbalance_method"] != "none" and task == "classification":
        findings.append(OrderFinding(id="ordinary_cv_resampling_scope", kind="contextual", severity="medium",
            operation_ids=["cross_validation:model_fit"], evidence={"resampling_configured": True},
            explanation="The ordinary CV comparison does not use the web imbalance setting; nested CV wraps resampling inside each training fold.",
            suggested_action="Use nested CV when comparing a pipeline that includes resampling."))
    if options["selection_method"] in {"rfecv", "forward", "backward"}:
        findings.append(OrderFinding(id="selector_fallback_scope", kind="contextual", severity="medium",
            operation_ids=["nested_cv:selection", "cross_validation:selection"],
            evidence={"selection_method": options["selection_method"]},
            explanation="Fold-safe selection is attempted; an unavailable wrapper can fall back to an optimistic internal score. Nested CV rejects that fallback.",
            suggested_action="Review the fit report and use outer-fold evaluation for performance claims."))
    result = DependencyReport(status="completed", paths=paths, findings=findings,
                              order_change="unavailable_fixed_engine_order")
    for path in result.paths:
        if analyze_order(path, path.order):
            raise ValueError("Declared engine order violates its dependency rules")
    return result.model_dump()
