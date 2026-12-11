import copy
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

from src.analysis.artifact_audit import AuditError
from src.analysis.blinded_export import (
    build_bundle, canonical_json, disjoint_directories, score_responses, validate_bundle_pair, validate_public_bundle, write_bundle,
)
from tests.test_artifact_audit import fixture, result


def bundle(key=b"A" * 32):
    reference = {"results": [result("clean", False, False), result("visible", True, True), result("hidden", True, True)]}
    return build_bundle(fixture(), reference, key=key)


class BundleTests(unittest.TestCase):
    def test_public_content_change_rejected(self):
        public, private = bundle()
        public["questions"][0]["statements"] += " modified"
        with self.assertRaisesRegex(AuditError, "actual input contents"):
            validate_bundle_pair(public, private)

    def test_public_answer_fields_rejected(self):
        public, _ = bundle()
        public["questions"][0]["has_error"] = False
        with self.assertRaisesRegex(AuditError, "extra fields"):
            validate_public_bundle(public)

    def test_private_stale_input_hash_rejected(self):
        public, private = bundle()
        private["input_sha256"] = "0" * 64
        with self.assertRaisesRegex(AuditError, "input_sha256"):
            validate_bundle_pair(public, private)

    def test_private_mapping_change_rejected(self):
        public, private = bundle()
        first = next(iter(private["answers"]))
        private["answers"][first]["original_instance_id"] = "wrong"
        with self.assertRaisesRegex(AuditError, "original-ID mapping"):
            validate_bundle_pair(public, private)

    def test_only_label_free_question_fields(self):
        public, private = bundle()
        self.assertEqual(len(public["questions"]), 2)
        self.assertEqual(private["excluded_reference_ids"], ["hidden"])
        for question in public["questions"]:
            self.assertEqual(set(question), {"id", "statements"})
            self.assertTrue(question["id"].startswith("case_"))
            self.assertNotIn(question["id"], {"clean", "visible", "hidden"})
        self.assertNotIn("private_hmac_key_hex", public)
        self.assertNotIn("answers", public)
        self.assertNotIn("ground_truth", canonical_json(public).decode())

    def test_same_private_key_replays_exactly(self):
        self.assertEqual(bundle(), bundle())

    def test_new_private_key_changes_ids_and_order_binding(self):
        first, _ = bundle()
        second, _ = bundle(b"B" * 32)
        self.assertNotEqual(first["evaluation_id"], second["evaluation_id"])
        self.assertFalse({x["id"] for x in first["questions"]} & {x["id"] for x in second["questions"]})

    def test_short_key_rejected(self):
        with self.assertRaisesRegex(AuditError, "32 bytes"):
            bundle(b"short")

    def test_labels_affect_private_key_not_public_question_fields(self):
        public, private = bundle()
        self.assertEqual(set(a["has_error"] for a in private["answers"].values()), {True, False})
        self.assertTrue(all("has_error" not in q for q in public["questions"]))

    def test_disjoint_paths_required(self):
        for left, right in [("/tmp/x", "/tmp/x"), ("/tmp/x", "/tmp/x/y"), ("/tmp/x/y", "/tmp/x")]:
            with self.subTest(left=left, right=right), self.assertRaisesRegex(AuditError, "disjoint"):
                disjoint_directories(Path(left), Path(right))

    def test_write_protects_answer_key_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public, private = bundle()
            inputs, keyfile = write_bundle(public, private, root / "inputs", root / "private")
            self.assertEqual(stat.S_IMODE(keyfile.stat().st_mode), 0o600)
            self.assertEqual(json.loads(inputs.read_text()), public)
            before = keyfile.read_bytes()
            with self.assertRaisesRegex(AuditError, "already exists"):
                write_bundle(public, private, root / "inputs", root / "private")
            self.assertEqual(keyfile.read_bytes(), before)

    def test_symlink_alias_directories_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "actual").mkdir()
            (root / "alias").symlink_to(root / "actual", target_is_directory=True)
            with self.assertRaisesRegex(AuditError, "disjoint"):
                disjoint_directories(root / "alias", root / "actual/keys")

    def test_existing_answer_symlink_not_followed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "private").mkdir()
            target = root / "target"
            target.write_text("preserve")
            (root / "private/answer-key.json").symlink_to(target)
            with self.assertRaisesRegex(AuditError, "already exists"):
                write_bundle(*bundle(), root / "inputs", root / "private")
            self.assertEqual(target.read_text(), "preserve")


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.public, self.private = bundle()
        self.document = {"evaluation_id": self.public["evaluation_id"], "responses": [
            {"id": case_id, "status": "ok", "has_error": answer["has_error"]}
            for case_id, answer in self.private["answers"].items()]}

    def test_complete_fixture_scores_exactly(self):
        report = score_responses(self.document, self.private, self.public)
        self.assertEqual(report["status"], "complete_decisions")
        self.assertEqual(report["conditional_decision_metrics"]["accuracy"], 1)
        self.assertEqual(report["decision_coverage"], 1)
        self.assertEqual(report["input_integrity"], "verified_against_provided_bundle")

    def test_verified_public_input_binding(self):
        report = score_responses(self.document, self.private, self.public)
        self.assertEqual(report["input_integrity"], "verified_against_provided_bundle")

    def test_scoring_changed_input_rejected(self):
        self.public["questions"][0]["statements"] = "changed content"
        with self.assertRaisesRegex(AuditError, "actual input contents"):
            score_responses(self.document, self.private, self.public)

    def test_abstention_with_execution_error_rejected(self):
        self.document["responses"][0].update(status="abstain", has_error=None, error="connection timeout")
        with self.assertRaisesRegex(AuditError, "abstention"):
            score_responses(self.document, self.private, self.public)

    def test_missing_response_changes_coverage(self):
        self.document["responses"].pop()
        report = score_responses(self.document, self.private, self.public)
        self.assertEqual(report["decision_coverage"], 0.5)
        self.assertEqual(len(report["missing_ids"]), 1)

    def test_abstention_and_failure_not_negative_decisions(self):
        for index, status in enumerate(("abstain", "failed")):
            self.document["responses"][index].update(status=status, has_error=None)
        report = score_responses(self.document, self.private, self.public)
        self.assertEqual(report["decisions"], 0)
        self.assertEqual(report["conditional_decision_metrics"]["tn"], 0)
        self.assertIsNone(report["conditional_decision_metrics"]["accuracy"])

    def test_failed_response_with_decision_rejected(self):
        self.document["responses"][0]["status"] = "failed"
        with self.assertRaisesRegex(AuditError, "must not carry"):
            score_responses(self.document, self.private, self.public)

    def test_ok_with_error_rejected(self):
        self.document["responses"][0]["error"] = "timeout"
        with self.assertRaisesRegex(AuditError, "execution error"):
            score_responses(self.document, self.private, self.public)

    def test_mismatched_evaluation_rejected(self):
        self.document["evaluation_id"] = "0" * 64
        with self.assertRaisesRegex(AuditError, "does not match"):
            score_responses(self.document, self.private, self.public)

    def test_missing_binding_rejected(self):
        del self.document["evaluation_id"]
        del self.private["evaluation_id"]
        with self.assertRaises(AuditError):
            score_responses(self.document, self.private, self.public)

    def test_duplicate_response_rejected(self):
        self.document["responses"].append(copy.deepcopy(self.document["responses"][0]))
        with self.assertRaisesRegex(AuditError, "duplicate"):
            score_responses(self.document, self.private, self.public)

    def test_unknown_response_rejected(self):
        self.document["responses"][0]["id"] = "case_unknown"
        with self.assertRaisesRegex(AuditError, "unknown"):
            score_responses(self.document, self.private, self.public)

    def test_nonboolean_decision_rejected(self):
        self.document["responses"][0]["has_error"] = "false"
        with self.assertRaisesRegex(AuditError, "JSON boolean"):
            score_responses(self.document, self.private, self.public)

    def test_bad_private_label_rejected_even_if_missing_response(self):
        key = self.document["responses"].pop()["id"]
        self.private["answers"][key]["has_error"] = "false"
        with self.assertRaisesRegex(AuditError, "JSON boolean"):
            score_responses(self.document, self.private, self.public)


if __name__ == "__main__":
    unittest.main()
