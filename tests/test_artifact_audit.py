"""Offline regression tests. No API keys, network calls or third-party packages."""

import copy
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest

from src.analysis.artifact_audit import (
    AuditError, apply_id_aliases, audit_corpus, audit_render_variant, audit_run, binary_metrics, build_report,
    index_rows, markdown_report, read_json, require_bool, sha256, wilson_interval,
)


def instance(instance_id, has_error, text, before=None, after=None, **kwargs):
    return {
        "instance_id": instance_id, "company": "Example Corp", "period": "FY2025",
        "formatted_statements": text,
        "ground_truth": {"has_error": has_error, "original_value": before,
                         "modified_value": after, "error_location": "balance_sheet.assets"},
        **kwargs,
    }


def fixture():
    return [instance("clean", False, "assets 10"),
            instance("visible", True, "assets 11", 10, 11),
            instance("hidden", True, "assets 10", 10, 12)]


def result(instance_id, truth, detected, **kwargs):
    return {"instance_id": instance_id, "has_error": truth, "detected": detected,
            "parse_method": "json_inline", **kwargs}


class CorpusTests(unittest.TestCase):
    def test_render_identical_positive_is_flagged(self):
        audit = audit_corpus(fixture())
        self.assertEqual(audit["excluded_positive"], 1)
        self.assertEqual(audit["exclusions"][0]["instance_id"], "hidden")
        self.assertEqual(audit["retained_for_binary_audit"], 2)

    def test_noop_and_render_identity_are_separate_reasons(self):
        rows = fixture()
        rows[2]["ground_truth"]["modified_value"] = 10
        audit = audit_corpus(rows)
        self.assertEqual(len(audit["exclusions"][0]["reasons"]), 2)
        self.assertEqual(audit["excluded_positive"], 1)

    def test_noop_with_different_render_is_still_flagged(self):
        rows = fixture()
        rows[1]["ground_truth"]["modified_value"] = 10
        self.assertEqual(audit_corpus(rows)["excluded_positive"], 2)

    def test_clean_period_must_match(self):
        rows = fixture()
        rows[1]["period"] = "FY2024"
        with self.assertRaisesRegex(AuditError, "no matched clean"):
            audit_corpus(rows)

    def test_duplicate_clean_context_rejected(self):
        rows = fixture() + [instance("clean2", False, "assets 10")]
        with self.assertRaisesRegex(AuditError, "multiple clean"):
            audit_corpus(rows)

    def test_multiple_periods_supported(self):
        rows = fixture() + [instance("clean2024", False, "assets 9", period="FY2024")]
        self.assertEqual(audit_corpus(rows)["clean"], 2)

    def test_duplicate_id_rejected(self):
        with self.assertRaisesRegex(AuditError, "duplicate"):
            audit_corpus(fixture() + [fixture()[0]])

    def test_string_boolean_rejected(self):
        rows = fixture()
        rows[0]["ground_truth"]["has_error"] = "false"
        with self.assertRaisesRegex(AuditError, "JSON boolean"):
            audit_corpus(rows)

    def test_missing_text_rejected(self):
        rows = fixture()
        rows[1]["formatted_statements"] = ""
        with self.assertRaisesRegex(AuditError, "formatted_statements"):
            audit_corpus(rows)

    def test_empty_corpus_rejected(self):
        with self.assertRaisesRegex(AuditError, "empty"):
            audit_corpus([])


class MetricsTests(unittest.TestCase):
    def test_confusion_counts(self):
        metrics = binary_metrics([(True, True), (False, True), (False, False), (True, False)])
        self.assertEqual([metrics[k] for k in ("tp", "fp", "tn", "fn")], [1, 1, 1, 1])
        for key in ("accuracy", "precision", "recall", "f1", "fpr"):
            self.assertEqual(metrics[key], 0.5)

    def test_empty_denominators_are_not_zero_performance(self):
        metrics = binary_metrics([])
        self.assertIsNone(metrics["accuracy"])
        self.assertIsNone(metrics["fpr"])
        self.assertIsNone(metrics["fpr_wilson95"])

    def test_positive_only_fpr_undefined(self):
        self.assertIsNone(binary_metrics([(True, True)])["fpr"])

    def test_zero_observed_fpr_has_nonzero_uncertainty(self):
        low, high = wilson_interval(0, 43)
        self.assertAlmostEqual(low, 0)
        self.assertGreater(high, 0.08)
        self.assertLess(high, 0.09)

    def test_wilson_complement_symmetry(self):
        left, right = wilson_interval(13, 43), wilson_interval(30, 43)
        self.assertAlmostEqual(left[0], 1 - right[1])
        self.assertAlmostEqual(left[1], 1 - right[0])

    def test_truthy_nonbooleans_rejected(self):
        for value in (1, 0, "true", "false", None, [], {}):
            with self.subTest(value=value), self.assertRaises(AuditError):
                require_bool(value, "test")


class RunTests(unittest.TestCase):
    def setUp(self):
        self.benchmark = index_rows(fixture(), "test")
        self.expected = {"clean", "visible", "hidden"}
        self.excluded = {"hidden"}
        self.document = {"model": "fixture", "results": [
            result("clean", False, False), result("visible", True, True),
            result("hidden", True, True)]}

    def audit(self, document=None):
        return audit_run(document or self.document, self.benchmark, self.expected, self.excluded)

    def test_hidden_positive_excluded_not_scored_as_miss(self):
        self.document["results"][2]["detected"] = False
        audit = self.audit()
        self.assertEqual(audit["status"], "complete_for_reference")
        self.assertEqual(audit["valid_response_metrics"]["total"], 2)
        self.assertEqual(audit["valid_response_metrics"]["recall"], 1)

    def test_failure_is_not_true_negative(self):
        self.document["results"][0].update(error="gateway", parse_method="error")
        audit = self.audit()
        self.assertEqual(audit["status"], "incomplete_or_noncomparable")
        self.assertEqual(audit["valid_response_metrics"]["tn"], 0)
        self.assertIsNone(audit["valid_response_metrics"]["fpr"])
        self.assertEqual(audit["all_archived_execution_or_parse_failures"], 1)

    def test_error_method_alone_excludes_prediction(self):
        self.document["results"][1]["parse_method"] = "error"
        self.assertEqual(self.audit()["valid_response_metrics"]["total"], 1)

    def test_missing_prediction_is_not_negative(self):
        del self.document["results"][1]["detected"]
        audit = self.audit()
        self.assertEqual(audit["valid_response_metrics"]["fn"], 0)
        self.assertEqual(len(audit["invalid_eligible_rows"]), 1)

    def test_string_false_is_invalid_not_truthy(self):
        self.document["results"][0]["detected"] = "false"
        self.assertEqual(self.audit()["valid_response_metrics"]["fp"], 0)
        self.assertEqual(len(self.audit()["invalid_eligible_rows"]), 1)

    def test_disagreeing_labels_fail_closed(self):
        self.document["results"][0]["has_error"] = True
        with self.assertRaisesRegex(AuditError, "disagrees"):
            self.audit()

    def test_duplicate_prediction_fails_closed(self):
        self.document["results"].append(copy.deepcopy(self.document["results"][0]))
        with self.assertRaisesRegex(AuditError, "duplicate"):
            self.audit()

    def test_unknown_id_fails_closed(self):
        self.document["results"].append(result("unknown", False, False))
        with self.assertRaisesRegex(AuditError, "unknown"):
            self.audit()

    def test_missing_excluded_row_does_not_invalidate_binary_sample(self):
        self.document["results"].pop()
        self.assertEqual(self.audit()["status"], "complete_for_reference")

    def test_missing_eligible_row_marks_incomplete(self):
        self.document["results"].pop(1)
        audit = self.audit()
        self.assertEqual(audit["missing_eligible_ids"], ["visible"])
        self.assertEqual(audit["status"], "incomplete_or_noncomparable")

    def test_partial_checkpoint_not_complete(self):
        self.document["partial"] = True
        self.assertEqual(self.audit()["status"], "incomplete_or_noncomparable")

    def test_nonboolean_partial_rejected(self):
        for value in (0, 1, "false", [], None):
            self.document["partial"] = value
            with self.subTest(value=value), self.assertRaises(AuditError):
                self.audit()

    def test_malformed_parse_method_rejected_even_on_excluded_row(self):
        for value in (False, 0, [], {}, ""):
            self.document["results"][2]["parse_method"] = value
            with self.subTest(value=value), self.assertRaises(AuditError):
                self.audit()

    def test_all_excluded_sample_unscorable(self):
        doc = {"results": [result("hidden", True, True)]}
        audit = audit_run(doc, self.benchmark, {"hidden"}, {"hidden"})
        self.assertEqual(audit["status"], "unscorable_reference")

    def test_heuristic_sensitivity_is_explicit(self):
        self.document["results"][1]["parse_method"] = "heuristic"
        audit = self.audit()
        self.assertEqual(audit["valid_response_metrics"]["total"], 2)
        self.assertEqual(audit["structured_parse_only_metrics"]["total"], 1)

    def test_unrecorded_parse_not_misrepresented_as_structured(self):
        del self.document["results"][1]["parse_method"]
        audit = self.audit()
        self.assertEqual(audit["eligible_parse_methods"]["unrecorded"], 1)
        self.assertEqual(audit["structured_parse_only_metrics"]["total"], 1)

    def test_empty_reference_rejected(self):
        with self.assertRaisesRegex(AuditError, "empty"):
            audit_run(self.document, self.benchmark, set(), set())


class IntegrationTests(unittest.TestCase):
    def test_large_finite_numbers_preserve_distinctions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.json"
            path.write_text('{"original_value": 1e309, "modified_value": 2e309}')
            data = read_json(path)
            self.assertIsInstance(data["original_value"], Decimal)
            self.assertTrue(data["original_value"].is_finite())
            self.assertNotEqual(data["original_value"], data["modified_value"])

    def test_close_decimal_annotations_remain_distinct(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.json"
            path.write_text('{"original_value": 1.0000000000000001, "modified_value": 1.0000000000000002}')
            data = read_json(path)
            self.assertNotEqual(data["original_value"], data["modified_value"])

    def test_variant_recomputes_text_exclusions(self):
        benchmark = index_rows(fixture(), "base")
        variant = [{"instance_id": r["instance_id"], "formatted_statements": r["formatted_statements"], "ground_truth": r["ground_truth"]} for r in fixture()]
        variant[1]["formatted_statements"] = "assets 10"
        enriched, audit = audit_render_variant(variant, benchmark)
        self.assertEqual(audit["excluded_positive"], 2)
        self.assertEqual(enriched["visible"]["company"], "Example Corp")

    def test_variant_label_change_rejected(self):
        variant = fixture()
        variant[1]["ground_truth"]["has_error"] = False
        with self.assertRaisesRegex(AuditError, "variant label disagrees"):
            audit_render_variant(variant, index_rows(fixture(), "base"))

    def test_duplicate_json_keys_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.json"
            path.write_text('{"detected": true, "detected": false}')
            with self.assertRaisesRegex(AuditError, "duplicate JSON"):
                read_json(path)

    def test_nonfinite_json_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.json"
            for value in ("NaN", "Infinity", "-Infinity"):
                path.write_text('{"value": ' + value + '}')
                with self.subTest(value=value), self.assertRaisesRegex(AuditError, "nonfinite"):
                    read_json(path)

    def test_alias_is_explicit_and_does_not_mutate_input(self):
        original = {"results": [result("ascii", False, False)]}
        normalized = apply_id_aliases(original, {"ascii": "curly"})
        self.assertEqual(original["results"][0]["instance_id"], "ascii")
        self.assertEqual(normalized["results"][0]["instance_id"], "curly")

    def test_alias_collision_rejected(self):
        original = {"results": [result("ascii", False, False), result("curly", False, False)]}
        normalized = apply_id_aliases(original, {"ascii": "curly"})
        with self.assertRaisesRegex(AuditError, "duplicate"):
            index_rows(normalized["results"], "normalized")

    def test_deterministic_report_and_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data/benchmark").mkdir(parents=True)
            (root / "results").mkdir()
            (root / "data/benchmark/benchmark.json").write_text(json.dumps(fixture()))
            ref = root / "results/reference.json"
            ref.write_text(json.dumps({"results": [result("clean", False, False), result("visible", True, True), result("hidden", True, True)]}))
            (root / "results/summary.json").write_text('{"metrics": {}}')
            first = build_report(root, ref)
            self.assertEqual(first, build_report(root, ref))
            self.assertEqual(first["reference"]["sha256"], sha256(ref))
            self.assertEqual(len(first["skipped_artifacts"]), 1)
            self.assertIn("not a leaderboard", markdown_report(first))
            self.assertIn("not a model rerun", markdown_report(first))
            json.dumps(first, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
