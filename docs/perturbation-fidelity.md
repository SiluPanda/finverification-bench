# Perturbation-fidelity audit

**Read-only local audit, not a corrected dataset, model experiment, accounting opinion, or certification of the original filings.** This utility checks whether the archived annotations describe the archived raw changes. It does not turn a changed number into proof of a detectable economic error.

## Run offline

From the repository root, using standard-library Python only:

```bash
python3 -m src.analysis.perturbation_audit \
  --input data/benchmark/benchmark.json \
  --output-dir /path/to/perturbation-audit/main

# Separate historical example collection; do not merge its rows with the main corpus.
python3 -m src.analysis.perturbation_audit \
  --input data/benchmark/instances \
  --output-dir /path/to/perturbation-audit/archived-instances

python3 -m unittest tests.test_perturbation_audit -v
```

`--format json` emits the full machine-readable report to stdout. An explicit output directory receives `report.json` and `report.md`; reports contain exact IDs, not just totals. For an instance-directory input, the output directory must not be that same directory or an alias of it: a report is not a benchmark instance. A separate child directory is allowed because input enumeration is nonrecursive. `--strict` exits 1 for inconsistent or unsupported **recorded traces**. It does not treat no-op/visibility flags as a new automatic eligibility policy. Invalid or ambiguous input structure exits 2. Exit 0 **does not mean every positive is a usable accounting-error example**.

The module depends on the earlier `src.analysis.artifact_audit` addition for its exact, duplicate-key-rejecting JSON loader. No model, network, private answer key, archived prediction file, or external account is accessed.

## Checks performed

1. Validate unique instance IDs, literal JSON boolean labels, required raw/text/context fields, unique clean controls, and a same-company/**same-period** clean match for every positive. This matches the wrapper metadata; it does not verify the underlying issuer/CIK identity or the dates and periods of the original filing facts. A clean-labeled control carrying an actual perturbation annotation is rejected rather than silently used as a baseline.
2. Compare every raw field, including metadata and container structure. Report every changed JSON Pointer and its before/after JSON types/values. An added, removed, or replaced subtree is one structural event, not an invented number of numeric leaf edits.
3. Resolve annotation locations using the injector's **dictionary dot-path convention**. Missing paths, non-object intermediates, missing metadata, and nonnumeric/boolean targets remain explicit. Array indices are not guessed from numeric path components.
4. Check recorded originals against the relevant pre-step value and recorded modified values against the final raw target when applicable. Extra unannotated raw changes and a replay that differs from final raw are reported.
5. Separate annotated no-op steps, net raw-identical positives, archived text identity, and formatter field selection. These properties overlap; they must not be summed as disjoint exclusions.
6. Check recorded signed magnitude against the implementation's definition, where that definition is supported, using an explicit rounding tolerance.

### Exact numbers and types

The existing loader uses `parse_float=Decimal`; integer JSON numbers remain integers. Equality is exact by numeric value: `1` and `1.00` agree, while `true`, `1`, and `"1"` are distinct. Signed zero and alternate numeric spelling do not create economic changes. Programmatic binary floats and nonfinite values are rejected instead of silently weakening the audit's precision.

Report numeric snapshots are decimal **strings** inside typed objects, avoiding precision loss when JSON is later opened by a binary-floating-point consumer. Value hashes use canonical typed rational values; source-file hashes separately preserve byte-level provenance. Magnitude comparison uses exact rational arithmetic even under a low ambient Decimal precision. A 50-digit decimal ratio is included only as a labeled approximation; decisions use exact fractions.

Schema version **1.1** requires each single annotation's `error_type` to be a nonempty string and its location to resolve under the supported string path convention. Malformed text metadata is explicitly unsupported; non-string or missing metadata is represented in `unsupported_metadata_snapshots` using typed values/hashes. Even a fractional JSON number or a container containing Decimal values therefore produces a serializable diagnostic, not a traceback or a lossy blanket string conversion. Unknown but well-formed error-type strings can still have a consistent assignment trace while their magnitude semantics remain unverified.

### Magnitude semantics — not a finance rule

The inspected single-error injectors record:

```text
100 × (modified_value − original_value) / abs(original_value)
```

The result is signed and rounded to four decimal places. The audit's default absolute tolerance is **0.00005 percentage points**, half one four-decimal unit. `--magnitude-atol-pct` changes that explicit comparison tolerance; it is not an accounting materiality threshold. The audit does not infer requested magnitude from an instance ID or description, rerun the random generator, certify subtype bucket assignments, or change the magnitude definition to divide by a signed original.

For an original value of zero, the injector stores the requested magnitude rather than an observed percentage deviation. The audit reports **`undefined_zero_baseline`**, not a divide-by-zero result or an automatic mismatch. Unknown error types and missing/nonnumeric magnitude fields are explicitly unverified. A consistent leaf-assignment trace can therefore coexist with an undefined/unverified magnitude or an unchanged raw value.

## Multi-error semantics

`MultiInjectionResult` documents sequential application. The audit supports its flat ordered `errors` list plus integer `error_count`:

- Start from a deep copy of the matched clean raw object.
- Check each original against the current intermediate value, then apply the recorded modified value to that copy.
- For repeated targets, earlier modified values are marked **overwritten by a later step**; only the last write is compared directly with final raw.
- Compare the full replayed object with final raw, including unannotated differences.

Two steps can legitimately affect one final raw path, or cancel so that no net change remains. The report does not mistake either case for two independent final errors. Nested/unknown/mixed annotation schemas, invalid error counts, and unsupported steps stay explicit rather than being guessed or silently flattened. A step inside the flat list may contain neither `errors` nor `error_count`: either discriminator indicates an unsupported nested schema, including a count without an accompanying list. A correct replay does **not** prove that the RNG, requested percentage, category description, or accounting relationship was correct.

## Rendering visibility and the 119 / 120 distinction

The audit directly compares the archived `formatted_statements` strings with their matched clean strings. Separately, it parses literal `field_order` inventories from the repository's current formatter **without executing that module** and applies its current/prior balance-sheet row-selection convention.

That inventory is not a full historical rendering re-execution. In particular, the formatter's numeric path expects Python int/float; blindly passing the exact Decimal loader's values to it would change formatting behavior. The audit therefore does not rerender numbers, search for potentially duplicated numeric tokens, or assume a specific cause whenever a selected field has identical archived text. Identical text can reflect an omitted target, a no-op, rounding, or another representation issue; a text difference alone is not an accounting error.

### Observed main-corpus results, September 26, 2026

The implementation computes these from the files; none of these counts is hard-coded as a required outcome.

| Property | Main `benchmark.json` |
|---|---:|
| Total rows / matched clean controls / positive rows | 1,985 / 43 / 1,942 |
| Positive rows with exactly one changed raw path | 1,940 |
| Positive rows with no raw-value change | 2 |
| Recorded path/value/sequential-replay inconsistencies found | 0 |
| Archived render-identical positives | 120 |
| Positive target paths not selected by the current formatter inventory | 119 |
| Selected target but render-identical positive | 1 |
| Render-identical positives with a nonzero raw change | 118 |
| Nonzero-baseline magnitudes within the stated rounding tolerance | 1,941 |
| Zero-baseline magnitudes explicitly undefined | 1 |

The two no-op IDs are:

- `honeywell_international_inc__MR_MODERATE_2.0pct_49`: `income_statement.eps_diluted`, **−0.18 → −0.18**. This target is absent from the formatter inventory and is included in the 119 target-selection count.
- `visa_inc__AE_ROW_SUM_5.0pct_3`: `cash_flow_statement.debt_repayment`, **0 → 0**. This target is selected by the formatter but its raw value and archived text do not change.

Thus the **119 unselected-target definition and 120 archived-render-identity definition are distinct**, not interchangeable corrections to one another. This audit does not overwrite the paper's 119 definition or alter any scoring policy/data. It provides the additional intersection counts and exact IDs for a human correction review.

### Separate historical instance directory

The public `data/benchmark/instances` directory contains **80 rows** with **5 controls, 75 positives, and 90 annotation steps**, including **10 multi-error rows**. In that separate collection, 65 positives have one changed path, five have two, and five have three. The inspected recorded traces all match final raw under these checks. Eight rows are render-identical; 11 rows contain an unselected target (12 individual annotation steps are unselected).

These are historical example files, **not 80 additional main-benchmark rows**. The rendering-only `benchmark_rounded.json` lacks raw statements and is not accepted as an independent input to this fidelity audit; the earlier artifact audit handles that rendering variant separately.

## Reports and provenance

The JSON report includes each positive's matched control ID, schema status, annotation checks, exact changed pointers, sequential replay state, final residual differences, visibility/no-op flags, magnitude fractions/tolerance, logical raw hashes and archived render hashes. Summary ID lists are exact and sorted.

Source hashes cover the input corpus/files, this audit module, the exact loader, the injection implementation, and formatter source. Hashes, source-path bindings and directory membership are rechecked after computation. A persistent added, removed, renamed or retargeted JSON member is rejected rather than silently omitted from collection provenance. The report lists the initial input member names and resolved source labels. These before/after checks are not an atomic OS snapshot or protection against every transient/adversarial filesystem race; run against a stable, trusted local snapshot.

Inputs are never opened for writing. An output directory equal to or aliasing the instance directory is rejected before an audit report is created, so `report.json` cannot contaminate that input glob. Output paths that resolve to an input/source file are rejected, and report files are atomically replaced rather than truncated in place, protecting an input that shares a hardlink with an output entry.

The status **`consistent_recorded_trace` means only that the archived assignments and final raw object agree under the stated checks**. It is not a verdict on clean-control validity, accounting identities, internal economic consistency, financial materiality, correct issuer/CIK attribution, coherence of source-fact dates, original SEC filings, model detectability, or benchmark-label correctness. Original-filing provenance requires a separate review even when this structural audit passes.

## Verification and release status

**55 synthetic tests pass**, including wrong-original/modified metadata, extra raw changes, missing paths, boolean/type aliases, exact large decimals, zero and rounding boundaries, hidden/selected-but-identical renders, repeated/cancelling multi-error paths, schema ambiguity, nonmutation, source-hash changes, deterministic CLI replay, and output hardlink safety. The added hardening controls cover output/collection aliases, added/removed/renamed members, source-symlink retargeting, nested count-only schema, and serializable invalid Decimal metadata. Fixtures intentionally exercise bad annotations; no historical data is rewritten to make the tests pass.

The report is an AI-assisted local audit draft. No paper, historical data, root-owned audit/blinding implementation, private answer key, public repository, or model result was modified. The separate patch contains only this module, its tests, and this document; integration depends on the prior exact-loader artifact-audit work.
