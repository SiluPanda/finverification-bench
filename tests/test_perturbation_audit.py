"""Synthetic read-only negative controls; no network/model calls or answer key."""

import copy
from decimal import Decimal, localcontext
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from src.analysis.artifact_audit import AuditError, read_json, sha256
from src.analysis.perturbation_audit import (
    ROOT, RendererContract, audit_rows, build_report, load_renderer_contract,
    magnitude_check, raw_diff, same_value, value_hash,
)

CONTRACT = RendererContract(("revenue",), ("total_assets",), ("net_income",))


def annotation(path="income_statement.revenue", before=10, after=11, magnitude=10):
    return {"has_error": True, "error_type": "MR_MODERATE", "error_location": path,
            "original_value": before, "modified_value": after, "error_magnitude_pct": magnitude}


def row(identifier, truth, raw, text, gt=None, company="Fixture Corp", period="FY2025"):
    return {"instance_id": identifier, "company": company, "period": period,
            "raw_statements": raw, "formatted_statements": text,
            "ground_truth": gt or {"has_error": truth}}


def fixture(before=10, after=11, magnitude=10, clean_text="Revenue 10", changed_text="Revenue 11"):
    raw = {"income_statement": {"revenue": before, "unlisted": 3}, "cash_flow_statement": {"net_income": 3}}
    modified = copy.deepcopy(raw)
    modified["income_statement"]["revenue"] = after
    return [row("clean", False, raw, clean_text),
            row("changed", True, modified, changed_text, annotation(before=before, after=after, magnitude=magnitude))]


def multi(steps, final, text="changed"):
    rows = fixture()
    rows[1]["raw_statements"]["income_statement"]["revenue"] = final
    rows[1]["formatted_statements"] = text
    rows[1]["ground_truth"] = {"has_error": True, "error_count": len(steps), "errors": steps}
    return rows


def record(rows):
    return audit_rows(rows, CONTRACT)["records"][0]


class ExactValueTests(unittest.TestCase):
    def test_boolean_is_not_a_number_or_noop_alias(self):
        self.assertFalse(same_value(True, 1))
        change = raw_diff({"x": True}, {"x": 1})
        self.assertEqual(change[0]["operation"], "type_changed")
        rows = fixture(before=True, after=1, magnitude=0)
        result = record(rows)
        self.assertEqual(result["actual_changed_path_count"], 1)
        self.assertEqual(result["status"], "unsupported_annotation")
        self.assertIn("step_0:original_not_numeric", result["issues"])

    def test_numeric_spelling_and_signed_zero_do_not_create_value_changes(self):
        self.assertTrue(same_value(1, Decimal("1.00")))
        self.assertTrue(same_value(Decimal("-0.00"), 0))
        self.assertEqual(value_hash(1), value_hash(Decimal("1.00")))
        self.assertEqual(raw_diff({"x": 1}, {"x": Decimal("1.00")}), [])

    def test_exact_large_decimal_change_survives_low_decimal_context_precision(self):
        before = Decimal("1000000000000000000000000000000.00")
        after = Decimal("1000000000000000000000000000000.01")
        with localcontext() as context:
            context.prec = 6
            result = record(fixture(before, after, 0))
        self.assertEqual(result["actual_changed_path_count"], 1)
        self.assertEqual(result["status"], "consistent_recorded_trace")
        magnitude = result["annotations"][0]["magnitude"]
        self.assertNotEqual(magnitude["computed_exact_fraction"][0], "0")

    def test_programmatic_floats_and_nonfinite_decimals_fail_closed(self):
        for value in (1.1, Decimal("NaN"), Decimal("Infinity")):
            with self.subTest(value=value), self.assertRaises(AuditError):
                audit_rows(fixture(value, 2), CONTRACT)

    def test_string_numeric_value_is_not_silently_coerced(self):
        result = record(fixture(10, "11"))
        self.assertEqual(result["actual_changes"][0]["operation"], "type_changed")
        self.assertEqual(result["status"], "unsupported_annotation")
        self.assertIn("step_0:modified_not_numeric", result["issues"])

    def test_json_pointers_escape_keys_without_losing_typed_paths(self):
        changes = raw_diff({"a/b": {"x~y": [1]}}, {"a/b": {"x~y": [2]}})
        self.assertEqual(changes[0]["pointer"], "/a~1b/x~0y/0")
        self.assertEqual(changes[0]["tokens"], ["a/b", "x~y", 0])

    def test_added_subtree_is_one_explicit_structural_event(self):
        changes = raw_diff({}, {"section": {"x": 1, "y": 2}})
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["operation"], "added")
        self.assertEqual(changes[0]["after"]["json_type"], "object")


class SingleTraceTests(unittest.TestCase):
    def test_valid_single_trace_has_one_target_change(self):
        result = record(fixture())
        self.assertEqual(result["status"], "consistent_recorded_trace")
        self.assertEqual(result["actual_changed_path_count"], 1)
        self.assertTrue(result["replay_matches_final_raw"])
        self.assertTrue(result["annotations"][0]["modified_matches_final_raw"])

    def test_wrong_original_is_not_certified_by_a_matching_final_value(self):
        rows = fixture()
        rows[1]["ground_truth"]["original_value"] = 9
        result = record(rows)
        self.assertEqual(result["status"], "inconsistent_recorded_trace")
        self.assertIn("step_0:original_value_mismatch", result["issues"])
        self.assertTrue(result["replay_matches_final_raw"])

    def test_wrong_modified_value_is_reported_even_when_target_path_changed(self):
        rows = fixture()
        rows[1]["ground_truth"]["modified_value"] = 12
        rows[1]["ground_truth"]["error_magnitude_pct"] = 20
        result = record(rows)
        self.assertIn("step_0:modified_value_mismatch", result["issues"])
        self.assertFalse(result["replay_matches_final_raw"])
        self.assertEqual(result["unannotated_changed_pointers"], [])

    def test_extra_changed_field_is_not_hidden_by_correct_target_metadata(self):
        rows = fixture()
        rows[1]["raw_statements"]["income_statement"]["unlisted"] = 4
        result = record(rows)
        self.assertEqual(result["actual_changed_path_count"], 2)
        self.assertEqual(result["unannotated_changed_pointers"], ["/income_statement/unlisted"])
        self.assertEqual(result["status"], "inconsistent_recorded_trace")

    def test_missing_target_is_explicitly_unsupported(self):
        rows = fixture()
        rows[1]["ground_truth"]["error_location"] = "income_statement.absent"
        result = record(rows)
        self.assertEqual(result["status"], "unsupported_annotation")
        self.assertIn("step_0:target_missing_in_clean_raw", result["issues"])
        self.assertIsNone(result["replay_matches_final_raw"])

    def test_missing_modified_annotation_is_not_null_or_a_silent_noop(self):
        rows = fixture()
        del rows[1]["ground_truth"]["modified_value"]
        result = record(rows)
        self.assertIn("step_0:missing_modified_value", result["issues"])
        self.assertEqual(result["annotations"][0]["modified_value"], {"json_type": "missing"})

    def test_deleted_final_target_has_a_removed_path_and_mismatch(self):
        rows = fixture()
        del rows[1]["raw_statements"]["income_statement"]["revenue"]
        result = record(rows)
        self.assertEqual(result["actual_changes"][0]["operation"], "removed")
        self.assertIn("step_0:target_missing_in_final_raw", result["issues"])

    def test_array_indices_are_not_guessed_from_injector_dot_paths(self):
        rows = fixture()
        for row_ in rows:
            row_["raw_statements"] = {"income_statement": {"revenue": [10]}}
        rows[1]["raw_statements"]["income_statement"]["revenue"][0] = 11
        rows[1]["ground_truth"]["error_location"] = "income_statement.revenue.0"
        result = record(rows)
        self.assertEqual(result["status"], "unsupported_annotation")
        self.assertEqual(result["actual_changes"][0]["pointer"], "/income_statement/revenue/0")

    def test_audit_does_not_mutate_input_rows(self):
        rows = fixture()
        before = copy.deepcopy(rows)
        audit_rows(rows, CONTRACT)
        self.assertEqual(rows, before)


class MagnitudeAndRenderingTests(unittest.TestCase):
    def test_negative_original_uses_absolute_denominator_and_signed_change(self):
        good = magnitude_check(annotation(before=-100, after=-95, magnitude=5), Decimal("0.00005"))
        bad = magnitude_check(annotation(before=-100, after=-95, magnitude=-5), Decimal("0.00005"))
        self.assertEqual(good["status"], "within_rounding_tolerance")
        self.assertEqual(good["computed_exact_fraction"], ["5", "1"])
        self.assertEqual(bad["status"], "mismatch")

    def test_rounding_tolerance_boundary_is_exact_not_float_comparison(self):
        tolerance = Decimal("0.00005")
        within = annotation(before=100, after=Decimal("100.00005"), magnitude=0)
        outside = annotation(before=100, after=Decimal("100.000050000001"), magnitude=0)
        self.assertEqual(magnitude_check(within, tolerance)["status"], "within_rounding_tolerance")
        self.assertEqual(magnitude_check(outside, tolerance)["status"], "mismatch")

    def test_zero_original_magnitude_is_undefined_not_a_mismatch(self):
        result = record(fixture(0, 0, 5, clean_text="Revenue 0", changed_text="Revenue 0"))
        self.assertEqual(result["annotations"][0]["magnitude"]["status"], "undefined_zero_baseline")
        self.assertIn("raw_value_identical_positive", result["flags"])
        self.assertIn("contains_annotated_noop", result["flags"])
        self.assertEqual(result["issues"], [])

    def test_rounding_noop_can_have_nonzero_original(self):
        rows = fixture(Decimal("-0.18"), Decimal("-0.18"), Decimal("-0.0"), "same", "same")
        result = record(rows)
        self.assertTrue(result["annotations"][0]["annotated_noop"])
        self.assertEqual(result["annotations"][0]["magnitude"]["status"], "within_rounding_tolerance")

    def test_selected_changed_value_can_have_identical_archived_render(self):
        rows = fixture(Decimal("10.001"), Decimal("10.002"), Decimal("0.01"), "Revenue 10.00", "Revenue 10.00")
        result = record(rows)
        self.assertEqual(result["actual_changed_path_count"], 1)
        self.assertIn("selected_target_but_archived_render_identical", result["flags"])
        self.assertNotIn("raw_value_identical_positive", result["flags"])

    def test_omitted_field_and_identical_text_are_separate_properties(self):
        rows = fixture()
        for item in rows:
            item["raw_statements"]["income_statement"]["unlisted"] = 10
        rows[1]["raw_statements"]["income_statement"]["revenue"] = 10
        rows[1]["raw_statements"]["income_statement"]["unlisted"] = 11
        rows[1]["ground_truth"]["error_location"] = "income_statement.unlisted"
        rows[1]["formatted_statements"] = rows[0]["formatted_statements"]
        result = record(rows)
        self.assertIn("contains_unselected_target", result["flags"])
        self.assertIn("archived_render_identical_positive", result["flags"])
        self.assertEqual(result["actual_changed_path_count"], 1)

    def test_changed_text_does_not_certify_a_nonzero_raw_change(self):
        result = record(fixture(10, 10, 0, "Revenue 10", "Revenue 10 reformatted"))
        self.assertIn("archived_render_changed_without_raw_value_change", result["flags"])
        self.assertFalse(result["archived_render_identical"])

    def test_unknown_error_type_does_not_receive_an_assumed_magnitude_definition(self):
        value = annotation()
        value["error_type"] = "UNKNOWN"
        self.assertEqual(magnitude_check(value, Decimal("0.00005"))["status"], "unsupported_error_type")
        value["error_type"] = ["not-a-string"]
        self.assertEqual(magnitude_check(value, Decimal("0.00005"))["status"], "unsupported_error_type")

    def test_summary_separates_render_identity_raw_identity_and_inventory(self):
        rows = fixture(10, 10, 0, "same", "same")
        summary = audit_rows(rows, CONTRACT)["summary"]
        self.assertEqual(summary["render_raw_relation_counts"], {"render_identical_raw_identical": 1})
        self.assertEqual(summary["formatter_inventory_selection_counts"], {"selected": 1})

    def test_tolerance_must_be_finite_nonnegative_decimal(self):
        for value in (Decimal("-1"), Decimal("NaN"), 0.00005):
            with self.subTest(value=value), self.assertRaises(AuditError):
                audit_rows(fixture(), CONTRACT, value)


class MultiErrorTests(unittest.TestCase):
    def test_two_distinct_targets_replay_in_order(self):
        steps = [annotation(), annotation("cash_flow_statement.net_income", 3, 4, Decimal("33.3333"))]
        rows = multi(steps, 11)
        rows[1]["raw_statements"]["cash_flow_statement"]["net_income"] = 4
        result = record(rows)
        self.assertEqual(result["annotation_schema"], "multi")
        self.assertEqual(result["status"], "consistent_recorded_trace")
        self.assertEqual(result["actual_changed_path_count"], 2)

    def test_repeated_target_checks_intermediate_original_and_last_write(self):
        rows = multi([annotation(), annotation(before=11, after=12, magnitude=Decimal("9.0909"))], 12)
        result = record(rows)
        self.assertEqual(result["status"], "consistent_recorded_trace")
        self.assertEqual(result["actual_changed_path_count"], 1)
        self.assertEqual(result["distinct_resolvable_targets"], 1)
        self.assertIsNone(result["annotations"][0]["modified_matches_final_raw"])
        self.assertFalse(result["annotations"][1]["original_matches_clean"])
        self.assertTrue(result["annotations"][1]["original_matches_sequential_replay"])

    def test_sequential_cancellation_is_net_noop_not_two_step_noops(self):
        rows = multi([annotation(), annotation(before=11, after=10, magnitude=Decimal("-9.0909"))], 10, "Revenue 10")
        result = record(rows)
        self.assertEqual(result["status"], "consistent_recorded_trace")
        self.assertIn("raw_value_identical_positive", result["flags"])
        self.assertNotIn("contains_annotated_noop", result["flags"])

    def test_multi_count_mismatch_is_explicitly_unsupported(self):
        rows = multi([annotation()], 11)
        rows[1]["ground_truth"]["error_count"] = True
        result = record(rows)
        self.assertEqual(result["status"], "unsupported_annotation")
        self.assertIn("multi_error_count_mismatch_or_invalid", result["issues"])

    def test_nested_multi_or_missing_error_list_is_not_silently_flattened(self):
        rows = multi([{"has_error": True, "errors": [annotation()]}], 11)
        self.assertEqual(record(rows)["status"], "unsupported_annotation")
        rows[1]["ground_truth"] = {"has_error": True, "error_count": 2}
        self.assertEqual(record(rows)["status"], "unsupported_annotation")

    def test_mixed_single_multi_schema_is_reported(self):
        rows = multi([annotation()], 11)
        rows[1]["ground_truth"]["error_location"] = "income_statement.revenue"
        self.assertIn("mixed_single_and_multi_annotation", record(rows)["issues"])

    def test_nested_count_discriminator_is_not_silently_treated_as_single(self):
        for count in (None, 0, 1, 2, True):
            with self.subTest(count=count):
                nested = annotation()
                nested["error_count"] = count
                result = record(multi([nested], 11))
                self.assertEqual(result["status"], "unsupported_annotation")
                self.assertIn("step_0:unsupported_step_schema", result["issues"])
                self.assertFalse(result["replay_complete"])
                self.assertIsNone(result["replay_matches_final_raw"])


class SchemaAndIoTests(unittest.TestCase):
    def test_invalid_text_metadata_uses_typed_snapshots_not_decimal_objects(self):
        for field in ("error_type", "error_location"):
            for value, kind in ((Decimal("1.5"), "number"), ({"code": Decimal("1.5")}, "object"),
                                ([Decimal("1.5")], "array"), (True, "boolean"), (None, "null")):
                with self.subTest(field=field, value=value):
                    rows = fixture()
                    rows[1]["ground_truth"][field] = value
                    report = audit_rows(rows, CONTRACT)
                    encoded = json.dumps(report)  # No lossy default=str fallback.
                    result = json.loads(encoded)["records"][0]
                    self.assertEqual(result["status"], "unsupported_annotation")
                    checked = result["annotations"][0]
                    self.assertEqual(checked["unsupported_metadata_snapshots"][field]["json_type"], kind)
                    if kind == "number":
                        self.assertEqual(checked["unsupported_metadata_snapshots"][field]["exact_decimal"], "1.5")

    def test_missing_error_type_is_explicit_and_valid_string_fields_stay_strings(self):
        rows = fixture()
        del rows[1]["ground_truth"]["error_type"]
        result = record(rows)
        self.assertEqual(result["status"], "unsupported_annotation")
        self.assertIn("step_0:error_type_missing_or_not_nonempty_string", result["issues"])
        self.assertEqual(result["annotations"][0]["unsupported_metadata_snapshots"]["error_type"], {"json_type": "missing"})
        valid = record(fixture())["annotations"][0]
        self.assertEqual(valid["error_type"], "MR_MODERATE")
        self.assertEqual(valid["location"], "income_statement.revenue")
        self.assertEqual(valid["unsupported_metadata_snapshots"], {})

    def test_fractional_metadata_cli_returns_structured_unsupported_report(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            for field in ("error_type", "error_location"):
                rows = fixture()
                rows[1]["ground_truth"][field] = 1.5  # Exact JSON loader yields Decimal.
                path.write_text(json.dumps(rows))
                outcome = subprocess.run([sys.executable, "-m", "src.analysis.perturbation_audit", "--input", str(path), "--strict", "--format", "json"], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(outcome.returncode, 1, outcome.stderr)
                self.assertEqual(outcome.stderr, "")
                self.assertEqual(json.loads(outcome.stdout)["summary"]["unsupported_row_ids"], ["changed"])

    def test_duplicate_id_missing_control_and_duplicate_context_fail_closed(self):
        cases = [fixture() + [fixture()[0]], fixture()[1:], fixture() + [{**fixture()[0], "instance_id": "another-clean"}]]
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(AuditError):
                audit_rows(rows, CONTRACT)

    def test_control_requires_same_company_and_period(self):
        for field in ("company", "period"):
            rows = fixture()
            rows[1][field] = "different"
            with self.assertRaises(AuditError):
                audit_rows(rows, CONTRACT)

    def test_label_must_be_json_boolean_and_raw_must_exist(self):
        rows = fixture()
        rows[1]["ground_truth"]["has_error"] = 1
        with self.assertRaises(AuditError):
            audit_rows(rows, CONTRACT)
        rows = fixture()
        del rows[1]["raw_statements"]
        with self.assertRaises(AuditError):
            audit_rows(rows, CONTRACT)

    def test_clean_control_with_a_recorded_perturbation_is_not_used_as_baseline(self):
        rows = fixture()
        rows[0]["ground_truth"]["original_value"] = 10
        with self.assertRaisesRegex(AuditError, "clean-labeled"):
            audit_rows(rows, CONTRACT)
        rows = fixture()
        rows[0]["ground_truth"]["error_count"] = False
        with self.assertRaisesRegex(AuditError, "clean-labeled"):
            audit_rows(rows, CONTRACT)

    def test_renderer_inventory_parsing_does_not_execute_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "formatter.py"
            path.write_text("raise RuntimeError('must never execute')\n" + "\n".join(
                f"def {name}(data):\n    field_order = [('Label', 'revenue')]\n"
                for name in ("format_income_statement", "format_balance_sheet", "format_cash_flow_statement")))
            parsed = load_renderer_contract(path)
            self.assertEqual(parsed.income_fields, ("revenue",))
            path.write_text("def format_income_statement(data):\n    field_order = make_fields()\n")
            with self.assertRaises(AuditError):
                load_renderer_contract(path)

    def test_prior_year_selection_requires_current_year_row(self):
        raw = {"balance_sheet": {"current_year": {}, "prior_year": {"total_assets": 5}}}
        self.assertFalse(CONTRACT.selected(raw, ("balance_sheet", "prior_year", "total_assets")))
        raw["balance_sheet"]["current_year"]["total_assets"] = 6
        self.assertTrue(CONTRACT.selected(raw, ("balance_sheet", "prior_year", "total_assets")))

    def test_exact_loader_preserves_large_lexical_decimal_difference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            rows = fixture("BIG", "BIGGER", 0)
            payload = json.dumps(rows).replace('"BIG"', '1000000000000000000000000000000.00').replace('"BIGGER"', '1000000000000000000000000000000.01')
            path.write_text(payload)
            report = audit_rows(read_json(path), CONTRACT)
            self.assertEqual(report["records"][0]["actual_changed_path_count"], 1)

    def test_duplicate_json_keys_and_nonfinite_constants_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            for payload in ('{"x":1,"x":2}', '{"x":NaN}'):
                path.write_text(payload)
                with self.assertRaises(AuditError):
                    read_json(path)

    def test_build_report_tracks_hashes_and_leaves_input_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            path.write_text(json.dumps(fixture()))
            digest = sha256(path)
            report = build_report(path, ROOT / "src/benchmark/dataset_builder.py")
            self.assertEqual(sha256(path), digest)
            self.assertTrue(report["provenance"]["source_hashes_unchanged_after_audit"])
            self.assertIn(digest, [entry["sha256"] for entry in report["provenance"]["source_files"]])

    def test_concurrent_source_change_is_a_fatal_audit_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            path.write_text(json.dumps(fixture()))
            calls = 0
            def fake_hash(candidate):
                nonlocal calls
                if candidate.resolve() == path.resolve():
                    calls += 1
                    if calls > 1:
                        return "changed"
                return sha256(candidate)
            with mock.patch("src.analysis.perturbation_audit.sha256", side_effect=fake_hash):
                with self.assertRaisesRegex(AuditError, "changed during"):
                    build_report(path, ROOT / "src/benchmark/dataset_builder.py")

    def test_directory_member_added_after_reading_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for item in fixture():
                (path / f"{item['instance_id']}.json").write_text(json.dumps(item))
            original_audit = audit_rows
            def add_after_audit(*args, **kwargs):
                result = original_audit(*args, **kwargs)
                extra = fixture()[1]
                extra["instance_id"] = "added-during-audit"
                (path / "added.json").write_text(json.dumps(extra))
                return result
            with mock.patch("src.analysis.perturbation_audit.audit_rows", side_effect=add_after_audit):
                with self.assertRaisesRegex(AuditError, "collection membership changed"):
                    build_report(path, ROOT / "src/benchmark/dataset_builder.py")

    def test_directory_member_removed_or_renamed_after_reading_is_rejected(self):
        for action in ("remove", "rename"):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / "instances"
                path.mkdir()
                for item in fixture():
                    target = root / f"{item['instance_id']}.source"
                    target.write_text(json.dumps(item))
                    (path / f"{item['instance_id']}.json").symlink_to(target)
                original_audit = audit_rows
                def mutate_after_audit(*args, **kwargs):
                    result = original_audit(*args, **kwargs)
                    member = path / "changed.json"
                    if action == "remove":
                        member.unlink()
                    else:
                        member.rename(path / "renamed.json")
                    return result
                with mock.patch("src.analysis.perturbation_audit.audit_rows", side_effect=mutate_after_audit):
                    with self.assertRaisesRegex(AuditError, "collection membership changed"):
                        build_report(path, ROOT / "src/benchmark/dataset_builder.py")

    def test_input_symlink_retarget_is_rejected_even_with_identical_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second, alias = (root / name for name in ("first.json", "second.json", "input.json"))
            for target in (first, second):
                target.write_text(json.dumps(fixture()))
            alias.symlink_to(first)
            original_audit = audit_rows
            def retarget_after_audit(*args, **kwargs):
                result = original_audit(*args, **kwargs)
                alias.unlink()
                alias.symlink_to(second)
                return result
            with mock.patch("src.analysis.perturbation_audit.audit_rows", side_effect=retarget_after_audit):
                with self.assertRaisesRegex(AuditError, "path changed target"):
                    build_report(alias, ROOT / "src/benchmark/dataset_builder.py")

    def test_cli_json_replay_is_deterministic_and_does_not_overwrite_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "input.json"
            path.write_text(json.dumps(fixture()))
            command = [sys.executable, "-m", "src.analysis.perturbation_audit", "--input", str(path), "--format", "json", "--output-dir", str(root / "reports")]
            first = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
            second = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
            self.assertEqual(first.stdout, second.stdout)
            self.assertEqual(json.loads(first.stdout)["summary"]["positive_rows"], 1)
            self.assertEqual((root / "reports/report.json").read_text(), first.stdout)
            protected = root / "report.json"
            protected.write_text(json.dumps(fixture()))
            digest = sha256(protected)
            result = subprocess.run([sys.executable, "-m", "src.analysis.perturbation_audit", "--input", str(protected), "--output-dir", str(root)], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(sha256(protected), digest)

    def test_directory_collection_is_separate_and_supports_multiple_instances(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for item in fixture():
                (path / f"{item['instance_id']}.json").write_text(json.dumps(item))
            report = build_report(path, ROOT / "src/benchmark/dataset_builder.py")
            self.assertEqual(report["summary"]["instances"], 2)
            self.assertEqual(report["provenance"]["collection_mode"], "individual_instance_directory")
            self.assertTrue(report["provenance"]["directory_membership_unchanged_after_audit"])
            self.assertTrue(report["provenance"]["source_path_bindings_unchanged_after_audit"])
            self.assertEqual([entry["member"] for entry in report["provenance"]["input_members"]], ["changed.json", "clean.json"])

    def test_output_cannot_be_input_collection_or_a_symlink_alias(self):
        for use_alias in (False, True):
            with self.subTest(use_alias=use_alias), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "instances"
                source.mkdir()
                for item in fixture():
                    (source / f"{item['instance_id']}.json").write_text(json.dumps(item))
                original = {p.name: p.read_bytes() for p in source.iterdir()}
                output = source
                if use_alias:
                    output = root / "alias"
                    output.symlink_to(source, target_is_directory=True)
                outcome = subprocess.run([sys.executable, "-m", "src.analysis.perturbation_audit", "--input", str(source), "--output-dir", str(output)], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(outcome.returncode, 2)
                self.assertIn("output directory must not be the input instance directory", outcome.stderr)
                self.assertEqual({p.name: p.read_bytes() for p in source.iterdir()}, original)

    def test_output_child_directory_is_not_recursively_added_to_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            for item in fixture():
                (source / f"{item['instance_id']}.json").write_text(json.dumps(item))
            command = [sys.executable, "-m", "src.analysis.perturbation_audit", "--input", str(source), "--output-dir", str(source / "audit-output"), "--format", "json"]
            first = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
            second = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(first.stdout)["summary"]["instances"], 2)
            self.assertEqual(first.stdout, second.stdout)
            self.assertEqual(len(list(source.glob("*.json"))), 2)

    def test_output_hardlink_cannot_truncate_source_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.json"
            source.write_text(json.dumps(fixture()))
            digest = sha256(source)
            output = root / "reports"
            output.mkdir()
            (output / "report.json").hardlink_to(source)
            result = subprocess.run([sys.executable, "-m", "src.analysis.perturbation_audit", "--input", str(source), "--output-dir", str(output)], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(sha256(source), digest)
            self.assertEqual(json.loads((output / "report.json").read_text())["summary"]["positive_rows"], 1)

    def test_cli_strict_reports_trace_inconsistency_but_does_not_relabel_noops(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            rows = fixture()
            rows[1]["ground_truth"]["original_value"] = 9
            path.write_text(json.dumps(rows))
            command = [sys.executable, "-m", "src.analysis.perturbation_audit", "--input", str(path), "--strict", "--format", "json"]
            bad = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(bad.returncode, 1)
            self.assertEqual(json.loads(bad.stdout)["summary"]["issue_row_ids"], ["changed"])
            path.write_text(json.dumps(fixture(10, 10, 0, "same", "same")))
            noop = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(noop.returncode, 0)
            self.assertEqual(json.loads(noop.stdout)["summary"]["flag_counts"]["raw_value_identical_positive"], 1)


if __name__ == "__main__":
    unittest.main()
