"""Read-only annotation-to-raw-diff fidelity audit; no accounting certification.

JSON decimals are loaded exactly through artifact_audit.read_json. The audit
replays recorded leaf assignments, not the random injector, on a private copy of
the matched clean control. It never reads model predictions or an answer key.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import copy
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from src.analysis.artifact_audit import AuditError, index_rows, read_json, require_bool, sha256

VERSION = "1.1"
ROOT = Path(__file__).resolve().parents[2]
MISSING = object()
MAGNITUDE_TYPES = frozenset({
    "AE_ROW_SUM", "AE_COLUMN_SUM", "CL_NET_INCOME_TO_RE", "CL_NET_INCOME_TO_CFS",
    "CL_ENDING_CASH", "CL_DEPRECIATION", "YOY_OPENING_BALANCE", "YOY_COMPUTED_CHANGE",
    "MR_MINOR", "MR_MODERATE", "MR_SIGNIFICANT", "MR_EXTREME",
})


def numeric(value: Any) -> bool:
    return type(value) is int or (type(value) is Decimal and value.is_finite())


def value_kind(value: Any) -> str:
    if value is MISSING:
        return "missing"
    if numeric(value):
        return "number"
    return {bool: "boolean", str: "string", dict: "object", list: "array", type(None): "null"}.get(type(value), "unsupported")


def validate_exact_tree(value: Any, context: str) -> None:
    kind = value_kind(value)
    if kind in ("unsupported", "missing"):
        raise AuditError(f"{context}: unsupported/nonfinite value {type(value).__name__}; use the exact JSON loader, not Python floats")
    if kind == "object":
        for key, child in value.items():
            if not isinstance(key, str):
                raise AuditError(f"{context}: JSON object keys must be strings")
            validate_exact_tree(child, f"{context}.{key}")
    elif kind == "array":
        for index, child in enumerate(value):
            validate_exact_tree(child, f"{context}[{index}]")


def same_value(left: Any, right: Any) -> bool:
    """JSON-type-aware equality: true != 1; numeric 1 == Decimal('1.0')."""
    if value_kind(left) != value_kind(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_value(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(same_value(a, b) for a, b in zip(left, right))
    return left == right


def canonical_value(value: Any) -> Any:
    kind = value_kind(value)
    if kind == "number":
        number = Fraction(value)
        return [kind, str(number.numerator), str(number.denominator)]
    if kind == "object":
        return [kind, [[key, canonical_value(value[key])] for key in sorted(value)]]
    if kind == "array":
        return [kind, [canonical_value(child) for child in value]]
    return [kind] if value is MISSING else [kind, value]


def value_hash(value: Any) -> str:
    encoded = json.dumps(canonical_value(value), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def snapshot(value: Any) -> dict[str, Any]:
    kind = value_kind(value)
    if kind == "number":
        return {"json_type": kind, "exact_decimal": str(value)}
    if kind in ("object", "array"):
        return {"json_type": kind, "size": len(value), "value_sha256": value_hash(value)}
    return {"json_type": kind} if value is MISSING else {"json_type": kind, "value": value}


def pointer(tokens: tuple[str | int, ...]) -> str:
    return "".join("/" + str(token).replace("~", "~0").replace("/", "~1") for token in tokens)


def raw_diff(before: Any, after: Any, tokens: tuple[str | int, ...] = ()) -> list[dict[str, Any]]:
    """One event per changed leaf or added/removed/replaced subtree."""
    if type(before) is dict and type(after) is dict:
        result = []
        for key in sorted(before.keys() | after.keys()):
            result.extend(raw_diff(before.get(key, MISSING), after.get(key, MISSING), tokens + (key,)))
        return result
    if type(before) is list and type(after) is list:
        result = []
        for i in range(max(len(before), len(after))):
            result.extend(raw_diff(before[i] if i < len(before) else MISSING,
                                   after[i] if i < len(after) else MISSING, tokens + (i,)))
        return result
    if same_value(before, after):
        return []
    operation = "added" if before is MISSING else "removed" if after is MISSING else "type_changed" if value_kind(before) != value_kind(after) else "value_changed"
    return [{"pointer": pointer(tokens), "tokens": list(tokens), "operation": operation,
             "before": snapshot(before), "after": snapshot(after)}]


def path_tokens(location: Any) -> tuple[str, ...] | None:
    # Exactly the injector's dictionary-dot-path convention, not JSONPath or an
    # implicit conversion of numeric string components into array indices.
    if not isinstance(location, str) or not location or any(not part for part in location.split(".")):
        return None
    return tuple(location.split("."))


def at_path(raw: Any, tokens: tuple[str, ...] | None) -> Any:
    if tokens is None:
        return MISSING
    node = raw
    for key in tokens:
        if type(node) is not dict or key not in node:
            return MISSING
        node = node[key]
    return node


def set_existing_path(raw: dict[str, Any], tokens: tuple[str, ...], value: Any) -> None:
    node = raw
    for key in tokens[:-1]:
        node = node[key]
    node[tokens[-1]] = copy.deepcopy(value)


@dataclass(frozen=True)
class RendererContract:
    income_fields: tuple[str, ...]
    balance_fields: tuple[str, ...]
    cash_fields: tuple[str, ...]

    def selected(self, raw: dict[str, Any], tokens: tuple[str, ...] | None) -> bool | None:
        if tokens is None:
            return None
        if len(tokens) == 2 and tokens[0] in ("income_statement", "cash_flow_statement"):
            section = raw.get(tokens[0])
            if type(section) is not dict:
                return None
            fields = self.income_fields if tokens[0] == "income_statement" else self.cash_fields
            return tokens[1] in fields and tokens[1] in section
        if len(tokens) == 3 and tokens[0] == "balance_sheet" and tokens[1] in ("current_year", "prior_year"):
            balance = raw.get("balance_sheet", {})
            if type(balance) is not dict:
                return None
            current, prior = balance.get("current_year", {}), balance.get("prior_year", {})
            if type(current) is not dict or type(prior) is not dict:
                return None
            return tokens[2] in self.balance_fields and tokens[2] in current and (tokens[1] == "current_year" or tokens[2] in prior)
        # Only numeric statement-field selection is supported; header metadata
        # and an unknown container layout are not silently classified as hidden.
        return None


def load_renderer_contract(path: Path) -> RendererContract:
    """Extract literal field_order inventories without executing builder code."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    expected = ("format_income_statement", "format_balance_sheet", "format_cash_flow_statement")
    inventory = {}
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef) or function.name not in expected:
            continue
        matches = [statement for statement in function.body if isinstance(statement, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "field_order" for target in statement.targets)]
        if len(matches) != 1:
            raise AuditError(f"{function.name}: expected one literal field_order")
        try:
            order = ast.literal_eval(matches[0].value)
        except (ValueError, TypeError) as exc:
            raise AuditError(f"{function.name}: unsupported nonliteral field_order") from exc
        if not isinstance(order, list) or any(not isinstance(item, tuple) or len(item) != 2
                or not isinstance(item[0], str) or (item[1] is not None and not isinstance(item[1], str)) for item in order):
            raise AuditError(f"{function.name}: unsupported field_order schema")
        fields = tuple(key for _, key in order if key is not None)
        if len(set(fields)) != len(fields):
            raise AuditError(f"{function.name}: duplicate formatter field")
        inventory[function.name] = fields
    if set(inventory) != set(expected):
        raise AuditError("formatter source lacks the three expected field-order functions")
    return RendererContract(*(inventory[name] for name in expected))


def magnitude_check(annotation: dict[str, Any], tolerance: Decimal) -> dict[str, Any]:
    result = {"absolute_tolerance_percentage_points": str(tolerance),
              "definition": "100 * (modified - original) / abs(original), signed"}
    before, after, recorded = (annotation.get(key, MISSING) for key in ("original_value", "modified_value", "error_magnitude_pct"))
    error_type = annotation.get("error_type")
    if not isinstance(error_type, str) or error_type not in MAGNITUDE_TYPES:
        return {**result, "status": "unsupported_error_type"}
    if not numeric(before) or not numeric(after) or not numeric(recorded):
        return {**result, "status": "nonnumeric_or_missing_value"}
    if before == 0:
        return {**result, "status": "undefined_zero_baseline", "recorded": str(recorded),
                "note": "Injector stores requested magnitude for zero; it is not a measured percentage deviation."}
    exact = (Fraction(after) - Fraction(before)) / abs(Fraction(before)) * 100
    discrepancy = abs(exact - Fraction(recorded))
    with localcontext() as context:
        context.prec = 50
        approximate = str(Decimal(exact.numerator) / Decimal(exact.denominator))
    return {**result, "status": "within_rounding_tolerance" if discrepancy <= Fraction(tolerance) else "mismatch",
            "recorded": str(recorded), "computed_exact_fraction": [str(exact.numerator), str(exact.denominator)],
            "computed_decimal_approximation_50_digits": approximate,
            "absolute_discrepancy_exact_fraction": [str(discrepancy.numerator), str(discrepancy.denominator)]}


def annotation_steps(gt: dict[str, Any]) -> tuple[str, list[Any], list[str]]:
    if "errors" not in gt and "error_count" not in gt:
        return "single", [gt], []
    issues = []
    if any(gt.get(key) is not None for key in ("error_location", "original_value", "modified_value", "error_type")):
        issues.append("mixed_single_and_multi_annotation")
    errors = gt.get("errors")
    if not isinstance(errors, list) or not errors:
        return "multi", [], issues + ["multi_errors_missing_or_empty"]
    if type(gt.get("error_count")) is not int or gt["error_count"] != len(errors):
        issues.append("multi_error_count_mismatch_or_invalid")
    return "multi", errors, issues


def audit_positive(row: dict[str, Any], clean: dict[str, Any], renderer: RendererContract,
                   tolerance: Decimal) -> dict[str, Any]:
    before, after = clean["raw_statements"], row["raw_statements"]
    changes = raw_diff(before, after)
    schema, annotations, issues = annotation_steps(row["ground_truth"])
    issues = list(issues)
    unsupported = bool(issues)
    replay = copy.deepcopy(before)
    replay_complete = True
    tokens_list = [path_tokens(item.get("error_location")) if isinstance(item, dict) else None for item in annotations]
    last_writer = {tokens: i for i, tokens in enumerate(tokens_list) if tokens is not None}
    steps = []
    declared_targets = {pointer(tokens) for tokens in tokens_list if tokens is not None}
    for index, annotation in enumerate(annotations):
        step_issues = []
        if (not isinstance(annotation, dict) or "errors" in annotation or "error_count" in annotation
                or annotation.get("has_error") is not True):
            steps.append({"index": index, "status": "unsupported", "issues": ["unsupported_step_schema"]})
            issues.append(f"step_{index}:unsupported_step_schema")
            unsupported = True
            replay_complete = False
            continue
        tokens = tokens_list[index]
        error_type = annotation.get("error_type", MISSING)
        location = annotation.get("error_location", MISSING)
        metadata_supported = isinstance(error_type, str) and bool(error_type.strip())
        if not metadata_supported:
            step_issues.append("error_type_missing_or_not_nonempty_string")
        original = annotation.get("original_value", MISSING)
        modified = annotation.get("modified_value", MISSING)
        clean_value, replay_value, final_value = (at_path(raw, tokens) for raw in (before, replay, after))
        if tokens is None:
            step_issues.append("invalid_dictionary_dot_path")
        if clean_value is MISSING:
            step_issues.append("target_missing_in_clean_raw")
        if replay_value is MISSING:
            step_issues.append("target_missing_in_replay_raw")
        if final_value is MISSING:
            step_issues.append("target_missing_in_final_raw")
        for name, value in (("original", original), ("modified", modified), ("clean_target", clean_value), ("final_target", final_value)):
            if value is not MISSING and not numeric(value):
                step_issues.append(f"{name}_not_numeric")
        if original is MISSING:
            step_issues.append("missing_original_value")
        if modified is MISSING:
            step_issues.append("missing_modified_value")
        original_matches = same_value(original, replay_value) if original is not MISSING and replay_value is not MISSING and replay_complete else None
        if original_matches is False:
            step_issues.append("original_value_mismatch")
        is_last = tokens is not None and last_writer.get(tokens) == index
        final_matches = same_value(modified, final_value) if is_last and modified is not MISSING and final_value is not MISSING else None
        if final_matches is False:
            step_issues.append("modified_value_mismatch")
        magnitude = magnitude_check(annotation, tolerance)
        if magnitude["status"] == "mismatch":
            step_issues.append("recorded_magnitude_mismatch")
        supported = (metadata_supported and tokens is not None and replay_value is not MISSING
                     and numeric(original) and numeric(modified) and numeric(replay_value))
        step = {
            "index": index, "error_type": error_type if isinstance(error_type, str) else None,
            "location": location if isinstance(location, str) else None,
            "unsupported_metadata_snapshots": {name: snapshot(value)
                for name, value in (("error_type", error_type), ("error_location", location))
                if not isinstance(value, str)},
            "pointer": pointer(tokens) if tokens is not None else None,
            "status": "checked" if supported else "unsupported", "issues": step_issues,
            "original_value": snapshot(original), "modified_value": snapshot(modified),
            "clean_target": snapshot(clean_value), "replay_target_before_step": snapshot(replay_value), "final_raw_target": snapshot(final_value),
            "original_matches_clean": same_value(original, clean_value) if original is not MISSING and clean_value is not MISSING else None,
            "original_matches_sequential_replay": original_matches, "replay_complete_before_step": replay_complete,
            "modified_matches_final_raw": final_matches,
            "final_value_check": "last_write" if is_last else "overwritten_by_later_step" if tokens is not None else "unsupported_path",
            "annotated_noop": same_value(original, modified) if numeric(original) and numeric(modified) else None,
            "selected_by_current_formatter_inventory": renderer.selected(after, tokens),
            "magnitude": magnitude,
        }
        steps.append(step)
        issues.extend(f"step_{index}:{issue}" for issue in step_issues)
        if supported:
            set_existing_path(replay, tokens, modified)
        else:
            unsupported = True
            replay_complete = False
    residual = raw_diff(replay, after)
    unannotated = [change["pointer"] for change in changes if change["pointer"] not in declared_targets]
    if unannotated:
        issues.append("raw_changes_outside_annotated_targets")
    if residual and replay_complete:
        issues.append("replayed_annotation_does_not_match_final_raw")
    flags = []
    render_identical = row["formatted_statements"] == clean["formatted_statements"]
    if not changes:
        flags.append("raw_value_identical_positive")
    if render_identical:
        flags.append("archived_render_identical_positive")
    if any(step.get("annotated_noop") is True for step in steps):
        flags.append("contains_annotated_noop")
    if any(step.get("selected_by_current_formatter_inventory") is False for step in steps):
        flags.append("contains_unselected_target")
    if render_identical and any(step.get("selected_by_current_formatter_inventory") is True for step in steps):
        flags.append("selected_target_but_archived_render_identical")
    if not render_identical and not changes:
        flags.append("archived_render_changed_without_raw_value_change")
    if len(declared_targets) < len(annotations):
        flags.append("repeated_or_unresolved_annotation_target")
    return {
        "instance_id": row["instance_id"], "clean_control_id": clean["instance_id"],
        "company": row["company"], "period": row["period"], "annotation_schema": schema,
        "status": "unsupported_annotation" if unsupported else "inconsistent_recorded_trace" if issues else "consistent_recorded_trace",
        "issues": sorted(set(issues)), "flags": sorted(flags), "annotations": steps,
        "annotation_count": len(annotations), "distinct_resolvable_targets": len(declared_targets),
        "actual_changed_path_count": len(changes), "actual_changes": changes,
        "unannotated_changed_pointers": unannotated, "replay_complete": replay_complete,
        "replay_matches_final_raw": not residual if replay_complete else None,
        "unexplained_final_differences": residual,
        "archived_render_identical": render_identical,
        "clean_raw_value_sha256": value_hash(before), "final_raw_value_sha256": value_hash(after),
        "clean_render_utf8_sha256": hashlib.sha256(clean["formatted_statements"].encode()).hexdigest(),
        "final_render_utf8_sha256": hashlib.sha256(row["formatted_statements"].encode()).hexdigest(),
    }


def audit_rows(rows: Any, renderer: RendererContract, magnitude_tolerance: Decimal = Decimal("0.00005")) -> dict[str, Any]:
    if type(magnitude_tolerance) is not Decimal or not magnitude_tolerance.is_finite() or magnitude_tolerance < 0:
        raise AuditError("magnitude tolerance must be a finite nonnegative Decimal in percentage points")
    instances = index_rows(rows, "perturbation corpus")
    if not instances:
        raise AuditError("perturbation corpus is empty")
    clean = {}
    for instance_id, row in instances.items():
        validate_exact_tree(row, instance_id)
        for name in ("company", "period", "formatted_statements"):
            if not isinstance(row.get(name), str) or not row[name].strip():
                raise AuditError(f"{instance_id}: missing nonempty {name}")
        if not isinstance(row.get("raw_statements"), dict) or not isinstance(row.get("ground_truth"), dict):
            raise AuditError(f"{instance_id}: raw_statements and ground_truth must be objects")
        has_error = require_bool(row["ground_truth"].get("has_error"), f"{instance_id}.has_error")
        if not has_error:
            gt = row["ground_truth"]
            if any(gt.get(key) is not None for key in ("error_location", "original_value", "modified_value")) or gt.get("errors") not in (None, []):
                raise AuditError(f"{instance_id}: clean-labeled control contains perturbation annotations")
            if gt.get("error_count") is not None and (type(gt["error_count"]) is not int or gt["error_count"] != 0):
                raise AuditError(f"{instance_id}: clean-labeled control has invalid error_count")
            context = (row["company"], row["period"])
            if context in clean:
                raise AuditError(f"multiple clean controls for {context}")
            clean[context] = row
    records = []
    for instance_id in sorted(instances):
        row = instances[instance_id]
        if not row["ground_truth"]["has_error"]:
            continue
        context = (row["company"], row["period"])
        if context not in clean:
            raise AuditError(f"{instance_id}: no same-company/period clean control")
        records.append(audit_positive(row, clean[context], renderer, magnitude_tolerance))
    flag_ids = {flag: [record["instance_id"] for record in records if flag in record["flags"]]
                for flag in sorted({flag for record in records for flag in record["flags"]})}
    status_counts = Counter(record["status"] for record in records)
    summary = {
        "instances": len(instances), "clean_controls": len(clean), "positive_rows": len(records),
        "annotation_schema_counts": dict(sorted(Counter(record["annotation_schema"] for record in records).items())),
        "trace_status_counts": dict(sorted(status_counts.items())),
        "actual_changed_path_count_distribution": dict(sorted(Counter(str(record["actual_changed_path_count"]) for record in records).items())),
        "recorded_annotation_steps": sum(record["annotation_count"] for record in records),
        "magnitude_status_counts": dict(sorted(Counter(step["magnitude"]["status"] for record in records for step in record["annotations"] if "magnitude" in step).items())),
        "formatter_inventory_selection_counts": dict(sorted(Counter(
            "selected" if step.get("selected_by_current_formatter_inventory") is True else "unselected" if step.get("selected_by_current_formatter_inventory") is False else "unsupported"
            for record in records for step in record["annotations"]).items())),
        "render_raw_relation_counts": dict(sorted(Counter(
            ("render_identical" if record["archived_render_identical"] else "render_changed") + "_" + ("raw_changed" if record["actual_changed_path_count"] else "raw_identical")
            for record in records).items())),
        "flag_counts": {flag: len(ids) for flag, ids in flag_ids.items()},
        "flag_ids": flag_ids,
        "issue_row_ids": [record["instance_id"] for record in records if record["issues"]],
        "unsupported_row_ids": [record["instance_id"] for record in records if record["status"] == "unsupported_annotation"],
        "step_issue_counts": dict(sorted(Counter(issue for record in records for step in record["annotations"] for issue in step["issues"]).items())),
    }
    return {"schema_version": VERSION, "summary": summary,
            "clean_controls": [{"instance_id": row["instance_id"], "company": row["company"], "period": row["period"], "raw_value_sha256": value_hash(row["raw_statements"]), "status": "matched_control_not_accounting_certified"} for row in sorted(clean.values(), key=lambda row: row["instance_id"])],
            "records": records,
            "interpretation": "Recorded trace consistency, a nonzero raw change, and visible text change are different properties. None certifies accounting identities, original filing correctness, error-category validity, or economic detectability.",
            "policies": {"numeric_equality": "Exact rational value equality for int/Decimal; booleans and other JSON types remain distinct. Numeric spelling and signed zero are not treated as economic changes.",
                         "multi_error": "Ordered leaf-assignment replay; later originals are checked against intermediate state, and only the last write to a repeated target is compared with final raw. Unsupported schemas remain explicit.",
                         "magnitude": "Signed 100*(modified-original)/abs(original); exact rational tolerance comparison against the injector's four-decimal annotation, not an accounting materiality threshold.",
                         "magnitude_absolute_tolerance_percentage_points": str(magnitude_tolerance),
                         "renderer": "Archived strings are compared exactly. Literal field_order inventories and the current balance-sheet current/prior selection convention identify listed targets; no numeric formatter is rerun on Decimal values. Selection is not proof of rendered numeric fidelity or detectability.",
                         "raw_diff": "One event per changed leaf or added/removed/replaced subtree; JSON Pointer plus typed tokens avoid dot-path ambiguity.",
                         "not_performed": ["accounting identity validation", "original filing verification", "economic error certification", "model calls", "prediction scoring", "private answer-key access", "data mutation"]}}


def build_report(input_path: Path, renderer_source: Path, tolerance: Decimal = Decimal("0.00005")) -> dict[str, Any]:
    is_directory = input_path.is_dir()
    paths = sorted(input_path.glob("*.json")) if is_directory else [input_path]
    if not paths:
        raise AuditError("input directory has no JSON instance files")
    code_paths = [Path(__file__), ROOT / "src/analysis/artifact_audit.py", ROOT / "src/benchmark/error_injection.py", renderer_source]
    source_bindings = [(path, path.resolve()) for path in paths + code_paths]
    all_paths = sorted({resolved for _, resolved in source_bindings}, key=str)
    before_hashes = {path: sha256(path) for path in all_paths}
    rows = []
    for path in paths:
        document = read_json(path)
        if is_directory:
            if not isinstance(document, dict):
                raise AuditError(f"{path.name}: directory input expects one instance object per file")
            rows.append(document)
        else:
            rows = document
    report = audit_rows(rows, load_renderer_contract(renderer_source), tolerance)
    if any(sha256(path) != digest for path, digest in before_hashes.items()):
        raise AuditError("an input/source file changed during the audit; rerun against a stable snapshot")
    if input_path.is_dir() != is_directory or (is_directory and sorted(input_path.glob("*.json")) != paths):
        raise AuditError("input collection membership changed during the audit; rerun against a stable snapshot")
    if any(path.resolve() != resolved for path, resolved in source_bindings):
        raise AuditError("an input/source path changed target during the audit; rerun against a stable snapshot")
    def label(path: Path) -> str:
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return path.name
    report["provenance"] = {"input_collection": label(input_path.resolve()), "collection_mode": "individual_instance_directory" if is_directory else "benchmark_array",
                            "source_files": [{"path": label(path), "bytes": path.stat().st_size, "sha256": digest} for path, digest in before_hashes.items()],
                            "source_hashes_unchanged_after_audit": True, "exact_loader": "src.analysis.artifact_audit.read_json (parse_float=Decimal, duplicate/nonfinite rejection)",
                            "source_path_bindings_unchanged_after_audit": True,
                            "directory_membership_unchanged_after_audit": True if is_directory else None,
                            "input_members": [{"member": path.name, "source_path": label(path.resolve())} for path in paths],
                            "no_input_writes": True}
    return report


def markdown_report(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = ["# Perturbation-fidelity audit", "", "Read-only structural/annotation audit; **not accounting or economic-error certification**.", "",
             f"- Instances: {summary['instances']}; clean controls: {summary['clean_controls']}; positives: {summary['positive_rows']}.",
             f"- Recorded steps: {summary['recorded_annotation_steps']}.", f"- Trace statuses: `{json.dumps(summary['trace_status_counts'], sort_keys=True)}`.",
             f"- Net raw-change counts: `{json.dumps(summary['actual_changed_path_count_distribution'], sort_keys=True)}`.",
             f"- Magnitude statuses: `{json.dumps(summary['magnitude_status_counts'], sort_keys=True)}`.", "",
             "## Exact flagged IDs", "", "Flags overlap; never add them as disjoint exclusions.", ""]
    for flag, ids in summary["flag_ids"].items():
        lines.extend([f"### {flag} — {len(ids)}", "", *[f"- `{instance_id}`" for instance_id in ids], ""])
    lines.extend(["## Annotation issues", ""])
    issue_records = [record for record in report["records"] if record["issues"]]
    lines.extend([f"- `{record['instance_id']}`: {', '.join(record['issues'])}" for record in issue_records] or ["No recorded path/value/replay issues found under the implemented checks."])
    lines.extend(["", "## Limits", "", report["interpretation"], "", report["policies"]["renderer"], "", report["policies"]["multi_error"], "",
                  "The JSON report contains every positive record, exact numeric snapshots, changed pointers, sequential checks, magnitude fractions/tolerance, and source hashes. Archived instance-directory runs are separate collections, not extra rows to combine with the main benchmark.", ""])
    return "\n".join(lines)


def write_report_file(path: Path, content: str) -> None:
    """Replace an output entry atomically, never truncate an input via a hardlink."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".perturbation-audit-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/benchmark/benchmark.json")
    parser.add_argument("--renderer-source", type=Path, default=ROOT / "src/benchmark/dataset_builder.py")
    parser.add_argument("--magnitude-atol-pct", default="0.00005", help="absolute tolerance in percentage points; default is half of a four-decimal rounding unit")
    parser.add_argument("--output-dir", type=Path, help="write report.json and report.md to this explicit directory")
    parser.add_argument("--format", choices=("text", "json"), default="text", help="stdout format")
    parser.add_argument("--strict", action="store_true", help="exit 1 for inconsistent/unsupported traces; visibility/no-op flags remain descriptive")
    args = parser.parse_args(argv)
    try:
        if args.output_dir and args.input.is_dir() and (
                args.output_dir.resolve() == args.input.resolve()
                or (args.output_dir.exists() and args.output_dir.samefile(args.input))):
            raise AuditError("output directory must not be the input instance directory")
        report = build_report(args.input, args.renderer_source, Decimal(args.magnitude_atol_pct))
        payload = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        if args.output_dir:
            protected = {args.renderer_source.resolve(), args.input.resolve(), Path(__file__).resolve(), (ROOT / "src/analysis/artifact_audit.py").resolve(), (ROOT / "src/benchmark/error_injection.py").resolve()}
            if args.input.is_dir():
                protected.update(path.resolve() for path in args.input.glob("*.json"))
            if any((args.output_dir / name).resolve() in protected for name in ("report.json", "report.md")):
                raise AuditError("output would overwrite an input/source file")
            args.output_dir.mkdir(parents=True, exist_ok=True)
            write_report_file(args.output_dir / "report.json", payload)
            write_report_file(args.output_dir / "report.md", markdown_report(report))
        compact = {key: value for key, value in report["summary"].items() if not key.endswith("_ids")}
        print(payload if args.format == "json" else json.dumps(compact, indent=2, sort_keys=True), end="" if args.format == "json" else "\n")
        return 1 if args.strict and (report["summary"]["issue_row_ids"] or report["summary"]["unsupported_row_ids"]) else 0
    except (AuditError, OSError, ValueError, ArithmeticError, SyntaxError) as exc:
        parser.exit(2, f"perturbation audit: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
