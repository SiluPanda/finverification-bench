# FinVerBench

Research artifacts for evaluating **financial-statement verification** under
incomplete observability and realistic numerical rendering.

**Paper:** Silu Panda, [*FinVerBench: Benchmark Validity and Calibration in Large
Language Model Financial Statement Verification*](https://arxiv.org/abs/2605.29586),
arXiv:2605.29586v1, May 28, 2026. This is a **preprint**, not a claim of peer review.

## Start here: offline artifact audit

The public repository snapshot predates parts of the arXiv manuscript. The new
audit below helps identify exactly what is and is not reproducible from the
checked-in data. **It does not rerun any LLM or certify benchmark labels.**

```bash
# Python 3.10 or later. Standard library only; no API key or installation needed.
python3 -m unittest discover -s tests -v
python3 -m src.analysis.artifact_audit --output-dir audit-output/strict

# Optional: explicitly reconcile one documented punctuation-only ID discrepancy.
python3 -m src.analysis.artifact_audit \
  --id-aliases metadata/id-aliases.json \
  --output-dir audit-output/with-reviewed-alias
```

Read `audit.md` for the summary and `audit.json` for exact input hashes, sample
IDs, flagged instances, missing responses, parse-method sensitivity, and
descriptive confidence intervals. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md)
and the [artifact gap report](docs/artifact-gap-report.md) before citing numbers.

**Important provenance warning:** the historical direct-Claude preparation
script writes ground-truth labels into agent batch inputs. That establishes a
label-exposed preparation path, not proof any particular evaluator used labels.
Until actual invocation/isolation logs establish blinding, treat the corresponding
perfect diagnostic counts as archived-label agreement, not validated capability.

The audit is intentionally conservative:

- A recorded API failure is **not** treated as a correct negative prediction.
- Strings such as `"false"` are not silently converted to `True`.
- Duplicate and unknown instance IDs do not silently enter metrics.
- Duplicate JSON keys, nonfinite constants and malformed status fields fail closed.
- A positive instance that renders identically to its clean control is flagged.
- A no-op perturbation is flagged separately from hidden-field rendering.
- Undefined metrics are `null`, not fabricated zeroes.
- Incomplete runs and checkpoints remain explicitly incomplete.
- Different prompts, renderings and access paths are **not** one leaderboard.

For a future experiment, the [label-free preparation workflow](docs/blinding-protocol.md)
exports opaque IDs and statement text separately from a private answer key.
It includes a coverage-aware scorer and a deliberately weak constant-negative
sanity check. Separate directories alone do not establish evaluator isolation.

## Repository map

| Path | Contents |
|---|---|
| `data/benchmark/benchmark.json` | Archived generated corpus, 1,985 instances |
| `data/benchmark/benchmark_rounded.json` | Archived 108-instance rounded sample |
| `results/` | Archived result summaries, predictions, checkpoints and logs |
| `src/benchmark/` | Historical dataset construction and error injection |
| `src/evaluation/` | Historical model runners, prompts, metrics and rule baseline |
| `src/analysis/artifact_audit.py` | New offline integrity and recalculation tool |
| `tests/` | Standard-library audit regression tests |
| `paper/` | **Older** repository manuscript and figures; not the arXiv v1 source |

## Scope and limitations

The generated corpus is not the shared LLM evaluation sample. The arXiv main
comparison uses a 105-instance observable diagnostic subset after exclusions.
Changing a displayed number is not by itself proof that an accounting error is
identifiable. Source extraction, missing fields, prompts, parser heuristics,
model access paths, and company-level dependence all affect interpretation.

The checked-in manuscript, metadata, and result files need reconciliation with
the published preprint. Some paper runs and ablation artifacts are not present
in this snapshot; an audit must not invent them. A reported 0/43 false-positive
count is not evidence of zero population risk.

This is a research artifact, **not an accounting audit, investment tool, or
production-certified financial verifier**. No deployment recommendation is made.

## Historical pipeline: paid calls are not part of the quick start

`run_pipeline.sh` defaults to `all`, including data downloads and model calls.
Do **not** run it casually. Historical runner dependencies and provider settings
are not fully pinned in this snapshot; `requirements.txt` alone is not a complete
environment for every runner or figure script. The offline audit requires none
of those services or credentials.

## Citation, rights and contribution provenance

Use [CITATION.cff](CITATION.cff) for the paper citation. A DOI does not imply peer
review. No new license has been assigned: code, paper and source-data licensing
require separate author/rights-holder review before redistribution or a release.

The September 26, 2026 audit additions were AI-assisted and are **local review
drafts**. See [AI_ASSISTANCE.md](AI_ASSISTANCE.md). No author attestation,
publication, release or external submission has been performed by these changes.
