"""Offline, fail-closed audit of archived FinVerBench data and predictions.

This does not call a model, validate accounting labels, or recreate absent runs.
It treats text-identical positives as unsuitable for binary evaluation and
keeps execution failures separate from valid negative model predictions.
"""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
from typing import Any


class AuditError(ValueError):
    """An input is ambiguous or cannot be safely scored."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise AuditError(f"{path.name}: duplicate JSON object key {key!r}")
            result[key] = value
        return result

    def reject_constant(value):
        raise AuditError(f"{path.name}: nonfinite JSON constant {value}")

    return json.loads(path.read_text(encoding="utf-8"),
                      object_pairs_hook=unique_object, parse_constant=reject_constant,
                      parse_float=Decimal)


def require_bool(value: Any, context: str) -> bool:
    if type(value) is not bool:
        raise AuditError(f"{context} must be a JSON boolean, not {type(value).__name__}")
    return value


def index_rows(rows: Any, context: str) -> dict[str, dict[str, Any]]:
    if not isinstance(rows, list):
        raise AuditError(f"{context} must be a JSON array")
    result = {}
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            raise AuditError(f"{context}[{position}] must be an object")
        instance_id = row.get("instance_id")
        if not isinstance(instance_id, str) or not instance_id.strip():
            raise AuditError(f"{context}[{position}] has no nonempty instance_id")
        if instance_id in result:
            raise AuditError(f"{context} has duplicate instance_id {instance_id}")
        result[instance_id] = row
    return result


def audit_corpus(rows: Any) -> dict[str, Any]:
    instances = index_rows(rows, "benchmark")
    if not instances:
        raise AuditError("benchmark is empty")
    clean_by_context = {}
    for instance_id, row in instances.items():
        gt = row.get("ground_truth")
        if not isinstance(gt, dict):
            raise AuditError(f"{instance_id}: missing ground_truth object")
        is_error = require_bool(gt.get("has_error"), f"{instance_id}.ground_truth.has_error")
        for key in ("company", "period", "formatted_statements"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise AuditError(f"{instance_id}: missing nonempty {key}")
        if not is_error:
            context = (row["company"], row["period"])
            if context in clean_by_context:
                raise AuditError(f"multiple clean controls for {context}")
            clean_by_context[context] = row

    exclusions = []
    for instance_id, row in instances.items():
        gt = row["ground_truth"]
        if not gt["has_error"]:
            continue
        context = (row["company"], row["period"])
        if context not in clean_by_context:
            raise AuditError(f"{instance_id}: no matched clean company/period control")
        reasons = []
        clean = clean_by_context[context]
        if row["formatted_statements"] == clean["formatted_statements"]:
            reasons.append("render_identical_to_clean_control")
        # This is an annotation check, not a claim to have validated the full
        # nested raw data or multi-error injection process.
        before, after = gt.get("original_value"), gt.get("modified_value")
        if before is not None and after is not None and before == after:
            reasons.append("annotated_perturbation_is_noop")
        if reasons:
            exclusions.append({
                "instance_id": instance_id,
                "clean_control_id": clean["instance_id"],
                "reasons": reasons,
                "error_location": gt.get("error_location"),
            })
    return {
        "instances": len(instances),
        "clean": len(clean_by_context),
        "positive": len(instances) - len(clean_by_context),
        "excluded_positive": len(exclusions),
        "retained_for_binary_audit": len(instances) - len(exclusions),
        "reason_counts": dict(sorted(Counter(r for e in exclusions for r in e["reasons"]).items())),
        "exclusions": sorted(exclusions, key=lambda e: e["instance_id"]),
        "interpretation": "Retained text differs from its clean control; that is necessary, not sufficient, for an observable accounting error. Original labels are not certified.",
    }


def wilson_interval(successes: int, trials: int) -> list[float] | None:
    """Two-sided 95% Wilson interval; descriptive, not cluster-adjusted."""
    if trials == 0:
        return None
    if not 0 <= successes <= trials:
        raise AuditError("invalid binomial counts")
    z = 1.959963984540054
    proportion = successes / trials
    denominator = 1 + z * z / trials
    center = (proportion + z * z / (2 * trials)) / denominator
    radius = z * math.sqrt(proportion * (1 - proportion) / trials + z * z / (4 * trials * trials)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def binary_metrics(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    counts = Counter()
    for truth, prediction in pairs:
        require_bool(truth, "truth")
        require_bool(prediction, "prediction")
        counts["tp" if truth and prediction else "fn" if truth else "fp" if prediction else "tn"] += 1
    tp, fp, tn, fn = (counts[key] for key in ("tp", "fp", "tn", "fn"))
    total = len(pairs)
    ratio = lambda a, b: a / b if b else None
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn, "total": total,
        "accuracy": ratio(tp + tn, total),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "fpr": ratio(fp, fp + tn),
        "recall_wilson95": wilson_interval(tp, tp + fn),
        "fpr_wilson95": wilson_interval(fp, fp + tn),
    }


def apply_id_aliases(document: Any, aliases: dict[str, str]) -> Any:
    """Apply an explicit ID map without changing source data or other fields."""
    if not isinstance(document, dict) or not isinstance(document.get("results"), list):
        return document
    rows = []
    for row in document["results"]:
        if not isinstance(row, dict):
            rows.append(row)
            continue
        copied = dict(row)
        old_id = row.get("instance_id")
        if isinstance(old_id, str) and old_id in aliases:
            copied["instance_id"] = aliases[old_id]
        rows.append(copied)
    return {**document, "results": rows}


def audit_render_variant(rows: Any, benchmark: dict[str, dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Audit a rendering-only variant, joining context through exact IDs."""
    indexed = index_rows(rows, "rendering variant")
    enriched = []
    for instance_id, row in indexed.items():
        if instance_id not in benchmark:
            raise AuditError(f"rendering variant contains unknown ID {instance_id}")
        base = benchmark[instance_id]
        gt = row.get("ground_truth")
        if not isinstance(gt, dict):
            raise AuditError(f"{instance_id}: variant missing ground truth")
        if require_bool(gt.get("has_error"), "variant.has_error") != base["ground_truth"]["has_error"]:
            raise AuditError(f"{instance_id}: variant label disagrees with base corpus")
        enriched.append({**base, "formatted_statements": row.get("formatted_statements"), "ground_truth": gt})
    return index_rows(enriched, "enriched variant"), audit_corpus(enriched)


def audit_run(document: Any, benchmark: dict[str, dict[str, Any]],
              expected_ids: set[str], excluded_ids: set[str]) -> dict[str, Any]:
    if not isinstance(document, dict):
        raise AuditError("result file must be an object")
    rows = index_rows(document.get("results"), "results")
    partial = require_bool(document.get("partial", False), "partial")
    for field in ("model", "model_id", "strategy", "backend", "ablation"):
        if document.get(field) is not None and not isinstance(document[field], str):
            raise AuditError(f"{field} must be a string or null")
    if not expected_ids:
        raise AuditError("reference sample is empty")
    if not expected_ids <= benchmark.keys():
        raise AuditError("reference sample contains unknown benchmark IDs")
    unknown = rows.keys() - benchmark.keys()
    if unknown:
        raise AuditError(f"unknown result IDs: {sorted(unknown)[:5]}")

    outside_reference = sorted(rows.keys() - expected_ids)
    eligible_ids = expected_ids - excluded_ids
    pairs, structured_pairs = [], []
    invalid_rows, parse_counts = [], Counter()
    methods, failures = {}, {}
    for instance_id, row in rows.items():
        raw_method = row.get("parse_method")
        if raw_method is None:
            methods[instance_id] = "unrecorded"
        elif not isinstance(raw_method, str) or not raw_method.strip():
            raise AuditError(f"{instance_id}: parse_method must be a nonempty string or null")
        else:
            methods[instance_id] = raw_method
        failures[instance_id] = bool(row.get("error")) or methods[instance_id] in {"error", "api_error", "parse_error", "failed"}
    for instance_id in sorted(rows):
        row = rows[instance_id]
        truth = benchmark[instance_id]["ground_truth"]["has_error"]
        if "has_error" in row:
            recorded_truth = require_bool(row["has_error"], f"{instance_id}.has_error")
            if recorded_truth != truth:
                raise AuditError(f"{instance_id}: archived label disagrees with benchmark")
        if instance_id not in eligible_ids:
            continue
        method = methods[instance_id]
        parse_counts[method] += 1
        if failures[instance_id]:
            invalid_rows.append({"instance_id": instance_id, "reason": "recorded_execution_or_parse_failure"})
            continue
        if type(row.get("detected")) is not bool:
            invalid_rows.append({"instance_id": instance_id, "reason": "missing_or_nonboolean_prediction"})
            continue
        pair = (truth, row["detected"])
        pairs.append(pair)
        if method in {"json_fenced", "json_inline", "json", "structured"}:
            structured_pairs.append(pair)
    missing = sorted(eligible_ids - rows.keys())
    # Wider or mismatched sample files are not promoted to a comparable complete
    # run merely because their intersection happens to contain usable rows.
    comparable = bool(eligible_ids) and not missing and not invalid_rows and not outside_reference and not partial
    all_failures = sum(failures.values())
    return {
        "model": document.get("model"), "model_id": document.get("model_id"),
        "strategy": document.get("strategy"), "backend": document.get("backend"),
        "ablation": document.get("ablation"),
        "archived_rows": len(rows), "reference_rows": len(expected_ids),
        "expected_binary_rows": len(eligible_ids),
        "excluded_rows_present": len(rows.keys() & expected_ids & excluded_ids),
        "all_archived_execution_or_parse_failures": all_failures,
        "status": "unscorable_reference" if not eligible_ids else "complete_for_reference" if comparable else "incomplete_or_noncomparable",
        "missing_eligible_ids": missing, "outside_reference_ids": outside_reference,
        "invalid_eligible_rows": invalid_rows,
        "eligible_parse_methods": dict(sorted(parse_counts.items())),
        "valid_response_metrics": binary_metrics(pairs),
        "structured_parse_only_metrics": binary_metrics(structured_pairs),
        "notes": "Metrics use archived predictions, not fresh model calls. Failure rows are not negative predictions. Structured-only rows form a selected subset, not a directly comparable rerun.",
    }


def build_report(root: Path, reference: Path, alias_file: Path | None = None) -> dict[str, Any]:
    benchmark_path = root / "data/benchmark/benchmark.json"
    corpus_rows = read_json(benchmark_path)
    corpus = audit_corpus(corpus_rows)
    benchmark = index_rows(corpus_rows, "benchmark")
    aliases = read_json(alias_file) if alias_file else {}
    if not isinstance(aliases, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in aliases.items()):
        raise AuditError("ID aliases must be an object mapping exact source strings to exact target strings")
    if any(target not in benchmark for target in aliases.values()):
        raise AuditError("an ID alias target does not exist in benchmark")
    if any(source in benchmark and source != target for source, target in aliases.items()):
        raise AuditError("ID aliases cannot remap an existing benchmark ID to another instance")
    reference_document = apply_id_aliases(read_json(reference), aliases)
    if not isinstance(reference_document, dict):
        raise AuditError("reference result file must be an object")
    reference_ids = set(index_rows(reference_document.get("results"), "reference results"))
    if not reference_ids or not reference_ids <= benchmark.keys():
        raise AuditError("reference sample is empty or contains unknown benchmark IDs; select a valid reference or supply an explicit reviewed ID alias file")
    excluded = {row["instance_id"] for row in corpus["exclusions"]}
    caveat_path = root / "metadata/artifact-caveats.json"
    caveats = read_json(caveat_path) if caveat_path.exists() else {}
    if not isinstance(caveats, dict) or any(not isinstance(v, list) or any(not isinstance(s, str) for s in v) for v in caveats.values()):
        raise AuditError("artifact caveats must map filenames to arrays of strings")
    runs, skipped = [], []
    for path in sorted((root / "results").glob("*.json")):
        entry = {"file": path.relative_to(root).as_posix(), "sha256": sha256(path)}
        try:
            document = read_json(path)
        except (AuditError, json.JSONDecodeError) as exc:
            entry.update({"status": "invalid_artifact", "error": str(exc)})
            runs.append(entry)
            continue
        if not isinstance(document, dict) or "results" not in document:
            skipped.append({"file": path.relative_to(root).as_posix(), "reason": "no supported per-instance results array"})
            continue
        applied = sorted({row.get("instance_id") for row in document["results"]
                          if isinstance(row, dict) and isinstance(row.get("instance_id"), str) and row["instance_id"] in aliases}) if isinstance(document["results"], list) else []
        entry["id_aliases_applied"] = {key: aliases[key] for key in applied}
        entry["provenance_caveats"] = caveats.get(entry["file"], [])
        try:
            effective_benchmark, effective_excluded = benchmark, excluded
            if "rounded" in path.name or document.get("ablation") == "rounded":
                rounded_path = root / "data/benchmark/benchmark_rounded.json"
                effective_benchmark, variant_audit = audit_render_variant(read_json(rounded_path), benchmark)
                effective_excluded = {e["instance_id"] for e in variant_audit["exclusions"]}
                entry["input_variant"] = {"name": "rounded", "status": "identified_from_archive_metadata_or_filename_and_runner_not_cryptographically_bound_to_historical_run",
                                          "file": "data/benchmark/benchmark_rounded.json", "sha256": sha256(rounded_path),
                                          "excluded_ids": sorted(effective_excluded),
                                          "retained_for_binary_audit": variant_audit["retained_for_binary_audit"]}
            else:
                entry["input_variant"] = {"name": "historical_unrounded_or_unspecified", "status": "not_cryptographically_bound_to_historical_run"}
            entry.update(audit_run(apply_id_aliases(document, aliases), effective_benchmark, reference_ids, effective_excluded))
        except (AuditError, OSError, json.JSONDecodeError) as exc:
            entry.update({"status": "invalid_artifact", "error": str(exc)})
        runs.append(entry)
    return {
        "schema_version": 1,
        "audit_kind": "offline archived-data recalculation, not a model rerun or label certification",
        "metric_units": "proportions in [0,1]; null means undefined denominator",
        "dataset": {"file": "data/benchmark/benchmark.json", "sha256": sha256(benchmark_path), **corpus},
        "reference": {"file": reference.relative_to(root).as_posix(), "sha256": sha256(reference),
                      "instance_ids": sorted(reference_ids), "excluded_ids": sorted(reference_ids & excluded)},
        "explicit_id_aliases": {"mapping": aliases, "sha256": sha256(alias_file) if alias_file else None},
        "caveat_manifest_sha256": sha256(caveat_path) if caveat_path.exists() else None,
        "runs": runs, "skipped_artifacts": skipped,
        "limitations": [
            "Text inequality does not establish accounting identifiability or label correctness.",
            "Models, prompts, access paths and renderings differ; do not rank all listed artifacts together.",
            "Archived predictions do not prove endpoint identity or full raw-response provenance.",
            "Wilson intervals are descriptive binomial intervals; multiple errors per company are clustered, so recall intervals are not cluster-adjusted inference.",
            "Missing archived runs cannot be reconstructed without their original data or new experiments.",
        ],
    }


def markdown_report(report: dict[str, Any]) -> str:
    dataset = report["dataset"]
    lines = ["# FinVerBench offline artifact audit", "", report["audit_kind"], "",
             f"Corpus: **{dataset['instances']}** instances, **{dataset['clean']}** clean controls, **{dataset['excluded_positive']}** flagged positive instances.",
             f"Dataset SHA-256: `{dataset['sha256']}`", "",
             "Flags are a conservative binary-evaluation exclusion proposal, not a replacement for author validation.",
             "", "## Archived run checks", "",
             "Rows below span different prompts, access paths and renderings. **This is not a leaderboard.**",
             "", "| Artifact | Status | Valid / expected | FPR | Recall | Recorded failures (all rows) |",
             "|---|---|---:|---:|---:|---:|"]
    pct = lambda value: "undefined" if value is None else f"{100 * value:.1f}%"
    for run in report["runs"]:
        if run["status"] == "invalid_artifact":
            lines.append(f"| `{run['file']}` | invalid artifact | — | — | — | — |")
            continue
        metrics = run["valid_response_metrics"]
        lines.append(f"| `{run['file']}` | {run['status']} | {metrics['total']} / {run['expected_binary_rows']} | {pct(metrics['fpr'])} | {pct(metrics['recall'])} | {run['all_archived_execution_or_parse_failures']} |")
    lines += ["", "## Interpretation limits", ""] + [f"- {item}" for item in report["limitations"]]
    caveated = [run for run in report["runs"] if run.get("provenance_caveats")]
    if caveated:
        lines.insert(4, "**Blinding warning:** the historical Sonnet preparation script exposes ground truth in agent batch files. Its archived counts are not verified blinded performance. See per-artifact caveats below.\n")
        lines += ["", "## Per-artifact provenance caveats", ""]
        for run in caveated:
            lines.append(f"### `{run['file']}`")
            lines += [f"- {item}" for item in run["provenance_caveats"]]
    invalid = [run for run in report["runs"] if run["status"] == "invalid_artifact"]
    if invalid:
        lines += ["", "## Invalid artifacts", ""] + [f"- `{run['file']}`: {run['error']}" for run in invalid]
    lines += ["", "See audit.json for per-instance exclusions, missing rows, parse-method sensitivity, confidence intervals and source hashes.", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--reference", default="results/openrouter_openai_gpt-4.1_cot_results.json")
    parser.add_argument("--id-aliases", type=Path, help="optional reviewed exact-ID mapping; no automatic fuzzy matching")
    parser.add_argument("--output-dir", type=Path, default=Path("audit-output"))
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        report = build_report(root, root / args.reference, args.id_aliases)
    except (AuditError, OSError, json.JSONDecodeError) as exc:
        parser.exit(2, f"Audit failed: {exc}\n")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output_dir / "audit.md").write_text(markdown_report(report), encoding="utf-8")
    print(f"Wrote {args.output_dir / 'audit.json'} and {args.output_dir / 'audit.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
