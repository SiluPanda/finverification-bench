# Reproducibility and interpretation

## Three different operations

1. **Archive audit/recalculation:** inspect checked-in inputs and recompute metrics
   from recorded predictions. This is what the new tool does, offline.
2. **Experimental reproduction:** execute a recorded model/access-path/prompt
   configuration against an exact dataset. This requires the original artifacts,
   dependencies and access; a live alias may not reproduce a historical endpoint.
3. **Replication/generalization:** use an independent sample or method. Neither
   a recalculation nor a successful script run establishes external validity.

Do not describe the first operation as the second or third.

## Snapshot examined

- Upstream Git commit: `8aef2f48befdab5c57cc383a521711fe11c2df98`.
- Repository: https://github.com/SiluPanda/finverification-bench
- Checked: September 26, 2026.
- Published comparison reference: https://arxiv.org/html/2605.29586v1
- Benchmark SHA-256:
  `f6fa3ed75ecf260bbc1e57f1105d9eb8c7e3af22606e25c13473fd696d20d64f`.

The audit output hashes all scored source files. No archived file is rewritten.
Generated output has no wall-clock timestamp so identical inputs produce
byte-identical reports. Preserve the repository commit and execution log along
with the report when archiving an evidence bundle.

## Offline commands

Run from the repository root with Python 3.10+:

```bash
python3 -m unittest discover -s tests -v
python3 -m src.analysis.artifact_audit --output-dir audit-output/strict
python3 -m src.analysis.artifact_audit \
  --id-aliases metadata/id-aliases.json \
  --output-dir audit-output/with-reviewed-alias
```

No network client, provider SDK, environment-key lookup or paid endpoint is
imported by the audit. It loads only the files specified by its arguments.

The reference ID set defaults to the archived GPT-4.1 result file, not because
that model is a preferred baseline, but because the file carries the complete
108-row diagnostic sample with native dataset IDs. The evaluated label always
comes from `benchmark.json`, not from a model's own output. If a recorded label
is also present, it must agree exactly.

## Exact-ID alias: optional and visible

`claude_cot_results.json` contains `mcdonald's corporation__clean`, while the
benchmark uses `mcdonald’s corporation__clean` (curly apostrophe and a nonbreaking
space). The sole clean McDonald's record in the corpus is FY2025. The explicit
map in `metadata/id-aliases.json` links those two strings.

This is a documented identity reconciliation, not fuzzy matching or proof of
the historical endpoint response. Strict mode leaves that run invalid. Alias
mode records the map hash and every applied source/target pair. Collisions
after aliasing still fail. Human review of the mapping is required before a
formal artifact release.

The anonymous `clean_0`, `error_0`, etc. IDs in the historical MiniMax zero-shot
file are **not** guessed or aligned by array position. That artifact remains
unscored until its actual mapping is recovered.

## Corpus flags and proposed exclusions

Each error instance is matched to the clean control with the same exact company
and period. Two independent checks are recorded:

- **Render-identical:** `formatted_statements` is byte-for-byte identical to the
  matched clean control. The model cannot distinguish those paired inputs from
  the displayed statements alone. This does not assert that the source statement
  is economically error-free.
- **Annotated no-op:** non-null `original_value == modified_value`. This checks
  injection metadata, not all nested raw fields or multi-error semantics.

The source snapshot contains 120 render-identical positives, including two
annotated no-ops. The paper reports 119 hidden-field positives. These concepts
are not identical: the extra visible-field no-op is documented in the gap report.
The tool does **not** silently replace the paper's full-corpus number.

All three flagged instances in the shared 108-row diagnostic sample are
excluded by this audit, leaving 43 clean and 62 positive rows. The remaining
1,865 full-corpus rows are called **retained for binary audit**, not a newly
certified observable dataset. Further accounting/label validation is necessary.

## Predictions, failures and completeness

### Blinding risk in the historical direct-Claude path

`src/evaluation/claude_direct_eval.py` writes full ground truth into batches
intended for agent processing, and original IDs disclose clean/error categories.
Its analysis function writes `results/claude_cot_results.json`. The audit preserves
the arithmetic but adds a prominent per-artifact warning: **blinded evaluation is
unverified**. Actual invocation logs could clarify what the evaluator saw.
The code path alone does not prove label consultation or fabricated responses.
Avoid capability conclusions from that run until the evaluation boundary is
established. Future evaluations must isolate label-free inputs with opaque IDs
from the private answer key and original corpus, including filesystem access.

### Rendering provenance

Rounded-condition files retain their `ablation` metadata, a hash of the identified
rounded input file, and freshly recomputed exclusions for that rendering. Exact
ID joins recover company/period context; the variant's Boolean labels must match
the base corpus. The current variant has the same three diagnostic exclusions.
Filename/runner identification is not a cryptographic binding to the historical
invocation, and the report states that limitation. A new variant with extra
identical renderings would receive its own exclusions rather than inheriting
the unrounded set.

A valid prediction must have an actual JSON boolean `detected`. An `error`
field or known failure `parse_method` excludes a row rather than turning it
into a false negative or true negative. Missing or malformed predictions are
also excluded and enumerated.

JSON decimal literals use exact `Decimal` parsing for annotation comparisons.
This prevents large finite values such as `1e309` and `2e309` from collapsing
to the same floating-point infinity, or close decimal values from becoming a
false no-op. Explicit nonfinite constants and duplicate object keys are rejected.
Metric calculations still use ordinary finite floating-point proportions derived
from integer confusion counts.

The report distinguishes all archived failures from failures on eligible rows.
For example, the Gemini archive has 40 failures in 108 rows; after excluding
three flagged positives, 67 successful eligible rows remain. Its conditional
metrics are **not** a complete-run estimate and it remains noncomparable.

`complete_for_reference` means every retained reference ID has a valid recorded
prediction, there are no unrelated IDs, and the file is not marked partial.
It does not mean the experiment is comparable across models, the output is
factually correct, the API identity is verified, or the paper is reproducible.

Heuristic parses remain in the historical valid-response calculation but are
counted explicitly. A second calculation restricts to recorded structured-JSON
methods. That selected subset can differ in class/instance composition, so its
metrics are a sensitivity diagnostic, not evidence of better model performance.
An absent parse method is labeled `unrecorded`, never assumed structured.

## Metric definitions and uncertainty

Positive means error-present according to the archived label:

- Precision = TP / (TP + FP).
- Recall = TP / (TP + FN).
- False-positive rate = FP / (FP + TN).
- F1 = 2TP / (2TP + FP + FN).

All report metrics are proportions in `[0, 1]`; Markdown shows percentages.
An undefined denominator produces JSON `null`, not zero. Confusion counts and
denominators are always retained.

The tool supplies two-sided 95% Wilson intervals for recall and FPR. With zero
false positives in 43 clean examples the upper endpoint is roughly 8.2%, not
zero. These are descriptive binomial intervals. Multiple perturbed examples
share companies; the recall interval is not cluster-adjusted and should not be
used to establish independent-sample significance or general performance.

## What still prevents complete reproduction

See [the gap report](docs/artifact-gap-report.md). Highest priorities are the
versioned paper source, missing original runs, rounded-condition provenance,
explicit sampling/observability manifests, full responses where shareable,
validated injection labels, pinned dependencies, and rights-reviewed licensing.
Do not manufacture any missing artifact from a manuscript number.
