"""Prepare label-free evaluator inputs and separately stored private answer keys.

Offline preparation only. Directory separation is NOT a security boundary:
run the evaluator in an environment with access only to the input bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
from typing import Any

from .artifact_audit import (AuditError, apply_id_aliases, audit_corpus,
                             binary_metrics, index_rows, read_json, require_bool, sha256)


PROTOCOL = "finverbench-label-free-preparation-v1"
INSTRUCTIONS = (
    "Review the supplied financial statements using only information in those statements. "
    "Return a JSON response for each opaque case ID. Do not infer a missing accounting "
    "component is zero. Use status 'ok' with Boolean has_error for a supported decision, "
    "'abstain' when information is insufficient, or 'failed' for execution failure. "
    "Keep abstentions and failures separate from no-error decisions. "
    "These instructions define a new prospective protocol, not a historical-paper reproduction."
)


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def validate_public_bundle(public: Any) -> None:
    expected = {"schema_version", "protocol", "evaluation_id", "instructions", "questions"}
    if not isinstance(public, dict) or set(public) != expected:
        raise AuditError("public bundle must contain only the documented label-free fields")
    if type(public["schema_version"]) is not int or public["schema_version"] != 1 or public["protocol"] != PROTOCOL:
        raise AuditError("unsupported public bundle schema/protocol")
    if public["instructions"] != INSTRUCTIONS:
        raise AuditError("public instructions do not match this prospective protocol")
    questions = public["questions"]
    if not isinstance(questions, list) or not questions:
        raise AuditError("public questions must be a nonempty array")
    seen = set()
    for question in questions:
        if not isinstance(question, dict) or set(question) != {"id", "statements"}:
            raise AuditError("public question contains missing or extra fields")
        case_id = question["id"]
        if not isinstance(case_id, str) or len(case_id) != 69 or not case_id.startswith("case_") or any(c not in "0123456789abcdef" for c in case_id[5:]):
            raise AuditError("public question ID must be opaque HMAC-SHA256 hex")
        if case_id in seen:
            raise AuditError("duplicate public question ID")
        seen.add(case_id)
        if not isinstance(question["statements"], str) or not question["statements"].strip():
            raise AuditError("public statement text must be nonempty")
    actual = hashlib.sha256(canonical_json({"protocol": public["protocol"], "instructions": public["instructions"], "questions": questions})).hexdigest()
    if public["evaluation_id"] != actual:
        raise AuditError("public evaluation_id does not match actual input contents")


def validate_bundle_pair(public: Any, private: Any) -> None:
    validate_public_bundle(public)
    if not isinstance(private, dict) or private.get("protocol") != PROTOCOL:
        raise AuditError("unsupported private bundle protocol")
    if type(private.get("schema_version")) is not int or private["schema_version"] != 1:
        raise AuditError("unsupported private bundle schema")
    if private.get("evaluation_id") != public["evaluation_id"]:
        raise AuditError("public/private evaluation identifiers differ")
    expected_hash = hashlib.sha256(canonical_json(public)).hexdigest()
    if private.get("input_sha256") != expected_hash:
        raise AuditError("private input_sha256 does not match public input contents")
    answers = private.get("answers")
    if not isinstance(answers, dict) or set(answers) != {q["id"] for q in public["questions"]}:
        raise AuditError("public questions and private answers must have identical ID sets")
    try:
        key = bytes.fromhex(private["private_hmac_key_hex"])
    except (KeyError, TypeError, ValueError) as exc:
        raise AuditError("invalid private HMAC key encoding") from exc
    if len(key) < 32:
        raise AuditError("private HMAC key must contain at least 32 bytes")
    for case_id, answer in answers.items():
        if not isinstance(answer, dict) or not isinstance(answer.get("original_instance_id"), str):
            raise AuditError("malformed private answer entry")
        require_bool(answer.get("has_error"), "private answer label")
        expected_id = "case_" + hmac.new(key, answer["original_instance_id"].encode("utf-8"), hashlib.sha256).hexdigest()
        if case_id != expected_id:
            raise AuditError("opaque ID does not match private original-ID mapping")


def build_bundle(corpus_rows: Any, reference_document: Any, *, key: bytes,
                 aliases: dict[str, str] | None = None) -> tuple[dict, dict]:
    if not isinstance(key, bytes) or len(key) < 32:
        raise AuditError("private HMAC key must contain at least 32 bytes")
    corpus = audit_corpus(corpus_rows)
    benchmark = index_rows(corpus_rows, "benchmark")
    aliases = {} if aliases is None else aliases
    if not isinstance(aliases, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in aliases.items()):
        raise AuditError("aliases must map exact ID strings to exact ID strings")
    if any(v not in benchmark or (k in benchmark and k != v) for k, v in aliases.items()):
        raise AuditError("invalid alias source or target")
    reference = apply_id_aliases(reference_document, aliases or {})
    if not isinstance(reference, dict):
        raise AuditError("reference must be an object with results")
    selected = set(index_rows(reference.get("results"), "reference"))
    if not selected or not selected <= benchmark.keys():
        raise AuditError("reference is empty or has unknown benchmark IDs")
    excluded = {item["instance_id"] for item in corpus["exclusions"]}
    eligible = selected - excluded
    if not eligible:
        raise AuditError("no eligible instances remain")
    questions, answers = [], {}
    for instance_id in sorted(eligible):
        row = benchmark[instance_id]
        opaque_id = "case_" + hmac.new(key, instance_id.encode("utf-8"), hashlib.sha256).hexdigest()
        if opaque_id in answers:
            raise AuditError("opaque-ID collision")
        questions.append({"id": opaque_id, "statements": row["formatted_statements"]})
        answers[opaque_id] = {"original_instance_id": instance_id,
                              "has_error": row["ground_truth"]["has_error"]}
    # A secret-key-derived ordering avoids preserving corpus label/stratum order.
    questions.sort(key=lambda item: item["id"])
    evaluation_id = hashlib.sha256(canonical_json({"protocol": PROTOCOL, "instructions": INSTRUCTIONS,
                                                 "questions": questions})).hexdigest()
    public = {"schema_version": 1, "protocol": PROTOCOL, "evaluation_id": evaluation_id,
              "instructions": INSTRUCTIONS, "questions": questions}
    private = {"schema_version": 1, "protocol": PROTOCOL, "evaluation_id": evaluation_id,
               "input_sha256": hashlib.sha256(canonical_json(public)).hexdigest(),
               "private_hmac_key_hex": key.hex(), "answers": answers,
               "excluded_reference_ids": sorted(selected & excluded),
               "corpus_audit_summary": {k: corpus[k] for k in ("instances", "clean", "excluded_positive")},
               "warning": "PRIVATE ANSWER KEY. Never mount this file, the HMAC key, or the original labeled corpus into the evaluator environment."}
    return public, private


def disjoint_directories(input_dir: Path, key_dir: Path) -> tuple[Path, Path]:
    left, right = input_dir.resolve(), key_dir.resolve()
    if left == right or left in right.parents or right in left.parents:
        raise AuditError("input and private-key directories must be disjoint, not equal or nested")
    return left, right


def exclusive_write(path: Path, content: bytes, mode: int) -> None:
    # O_EXCL also rejects an existing symlink. Never replace an answer key.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def write_bundle(public: dict, private: dict, input_dir: Path, key_dir: Path) -> tuple[Path, Path]:
    validate_bundle_pair(public, private)
    input_dir, key_dir = disjoint_directories(input_dir, key_dir)
    input_path, key_path = input_dir / "inputs.json", key_dir / "answer-key.json"
    if input_path.exists() or key_path.exists() or input_path.is_symlink() or key_path.is_symlink():
        raise AuditError("bundle destination already exists; choose new directories")
    input_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Do not chmod a pre-existing user directory. The private file itself is 0600.
    exclusive_write(key_path, canonical_json(private), 0o600)
    try:
        exclusive_write(input_path, canonical_json(public), 0o644)
    except BaseException:
        key_path.unlink(missing_ok=True)
        raise
    return input_path, key_path


def score_responses(document: Any, private: Any, public: Any) -> dict[str, Any]:
    validate_bundle_pair(public, private)
    if not isinstance(private, dict) or not isinstance(private.get("answers"), dict) or not private["answers"]:
        raise AuditError("private answer key must contain a nonempty answers object")
    evaluation_id = private.get("evaluation_id")
    if not isinstance(evaluation_id, str) or len(evaluation_id) != 64 or any(c not in "0123456789abcdef" for c in evaluation_id):
        raise AuditError("answer key evaluation_id must be a SHA-256 hex string")
    if private.get("protocol") != PROTOCOL:
        raise AuditError("unsupported answer-key protocol")
    for case_id, answer in private["answers"].items():
        if not isinstance(case_id, str) or not case_id.startswith("case_") or not isinstance(answer, dict):
            raise AuditError("malformed private answer entry")
        require_bool(answer.get("has_error"), "answer label")
    if not isinstance(document, dict) or document.get("evaluation_id") != private.get("evaluation_id"):
        raise AuditError("response evaluation_id does not match answer key")
    rows = document.get("responses")
    if not isinstance(rows, list):
        raise AuditError("responses must be an array")
    seen, pairs, abstained, failed = set(), [], [], []
    answers = private["answers"]
    for row in rows:
        if not isinstance(row, dict):
            raise AuditError("each response must be an object")
        case_id = row.get("id")
        if not isinstance(case_id, str) or case_id not in answers:
            raise AuditError("unknown response ID")
        if case_id in seen:
            raise AuditError("duplicate response ID")
        seen.add(case_id)
        status = row.get("status")
        if status not in ("ok", "abstain", "failed"):
            raise AuditError("response status must be ok, abstain, or failed")
        if row.get("error") is not None and not isinstance(row["error"], str):
            raise AuditError("response error must be a string or null")
        if status == "abstain" and row.get("error"):
            raise AuditError("abstention cannot also contain an execution error; use failed")
        if status == "ok":
            if row.get("error"):
                raise AuditError("ok response cannot also contain an execution error")
            pairs.append((require_bool(answers[case_id].get("has_error"), "answer label"),
                          require_bool(row.get("has_error"), "response.has_error")))
        else:
            if row.get("has_error") is not None:
                raise AuditError("abstained/failed response must not carry a Boolean decision")
            (abstained if status == "abstain" else failed).append(case_id)
    missing = sorted(set(answers) - seen)
    return {
        "protocol": PROTOCOL, "evaluation_id": private["evaluation_id"],
        "expected": len(answers), "received": len(rows), "decisions": len(pairs),
        "decision_coverage": len(pairs) / len(answers),
        "status": "complete_decisions" if not missing and not abstained and not failed else "incomplete_decisions",
        "input_integrity": "verified_against_provided_bundle",
        "verified_input_canonical_sha256": hashlib.sha256(canonical_json(public)).hexdigest(),
        "abstained_ids": sorted(abstained), "failed_ids": sorted(failed), "missing_ids": missing,
        "conditional_decision_metrics": binary_metrics(pairs),
        "caveat": "Metrics are conditional on decided cases. Abstentions/failures can change sample composition. This scorer does not verify model identity, evaluator isolation, accounting labels, or absence of training contamination.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--benchmark", type=Path, default=Path("data/benchmark/benchmark.json"))
    export.add_argument("--reference", type=Path, default=Path("results/openrouter_openai_gpt-4.1_cot_results.json"))
    export.add_argument("--id-aliases", type=Path)
    export.add_argument("--input-dir", type=Path, required=True)
    export.add_argument("--private-key-dir", type=Path, required=True)
    score = commands.add_parser("score")
    score.add_argument("--responses", type=Path, required=True)
    score.add_argument("--private-key", type=Path, required=True)
    score.add_argument("--inputs", type=Path, required=True,
                       help="verify actual label-free input contents against evaluation ID and private input hash")
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "export":
            aliases = read_json(args.id_aliases) if args.id_aliases else None
            public, private = build_bundle(read_json(args.benchmark), read_json(args.reference),
                                           key=secrets.token_bytes(32), aliases=aliases)
            private["source_files"] = {"benchmark_sha256": sha256(args.benchmark), "reference_sha256": sha256(args.reference)}
            inputs, keyfile = write_bundle(public, private, args.input_dir, args.private_key_dir)
            print(f"Prepared {len(public['questions'])} label-free cases: {inputs}")
            print(f"Private answer key (DO NOT expose to evaluator): {keyfile}")
            print("No model evaluation was run. Directory separation alone is not evaluator isolation.")
        else:
            result = score_responses(read_json(args.responses), read_json(args.private_key), read_json(args.inputs))
            result["source_file_sha256"] = {
                "inputs": sha256(args.inputs), "responses": sha256(args.responses),
                "private_answer_key": sha256(args.private_key),
            }
            exclusive_write(args.output, canonical_json(result), 0o600)
            print(f"Wrote score report: {args.output}")
    except (AuditError, OSError, json.JSONDecodeError) as exc:
        parser.exit(2, f"Preparation/scoring failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
