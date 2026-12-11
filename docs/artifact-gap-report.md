# Artifact gap report — September 26, 2026

Local research audit of upstream commit
`8aef2f48befdab5c57cc383a521711fe11c2df98` against
[arXiv v1](https://arxiv.org/html/2605.29586v1). This is a remediation checklist,
not a misconduct allegation or a new experimental result.

| Finding | Direct check | Remediation |
|---|---|---|
| Blinding is unverified for the perfect direct-Claude artifact | `claude_direct_eval.py:71–77` puts full `ground_truth` plus label-bearing IDs in agent batch inputs. Its `analyze()` writes `claude_cot_results.json`. | Recover actual prompts, visible-file boundaries and tool logs. This proves a label-exposed preparation path, not label consultation. Do not treat archived perfect counts as validated capability. A future blinded export must strip labels AND original IDs and isolate the evaluator from the private answer mapping. |
| Repository manuscript differs from published v1 | `paper/main.tex` is titled “Evaluating Large Language Models on Financial Statement Verification,” dated March 2026, and describes twelve models and 108-row results; arXiv v1 has the revised validity/calibration title, fourteen complete runs and 105 observable diagnostic rows. | Recover and version the exact accepted arXiv source; do not overwrite the historical source without a version note. |
| Three Codex-CLI GPT runs described in arXiv are absent here | Appendix B names GPT-5.5, GPT-5.4 and GPT-5.2. No matching per-instance JSON or runner exists in this commit's tracked file tree. | Recover original logs/predictions with source hashes and exact evaluation settings. Absence in this snapshot is not proof the runs never happened. |
| Published rounded Sonnet result cannot be recalculated here | arXiv reports 79.0% recall on the rounded 105-row condition; archived rounded per-instance files here cover Qwen and Llama, not that Sonnet condition. | Recover the actual rounded Sonnet result file. Never derive model predictions from the headline percentage. |
| One diagnostic sample ID differs in Unicode/punctuation | Original Sonnet file has ASCII McDonald's ID; corpus has curly apostrophe/nonbreaking-space ID. | Review the explicit one-entry alias; preserve both original artifacts and mapping. |
| Full-corpus exclusion count requires reconciliation | 120 positive texts are identical to clean controls versus the paper's 119 hidden-field positives. | Separate non-rendered-field cases from no-op injection cases and reconcile with the paper's original observability metadata. |
| Visible-field no-op in corpus | `visa_inc__AE_ROW_SUM_5.0pct_3`: `cash_flow_statement.debt_repayment`, `original_value=0.0`, `modified_value=0.0`; “Debt Repayment 0” remains rendered. | Exclude from positive binary metrics or correct/rebuild the instance under a new dataset version, then recompute affected results. This case is not in the shared 108-row diagnostic sample. |
| Second annotated no-op in diagnostic sample | `honeywell_international_inc__MR_MODERATE_2.0pct_49`: `income_statement.eps_diluted`, `-0.18 → -0.18`, annotated magnitude 0.0. | Preserve as invalid/no-op rather than a detectable perturbation; it is among the three diagnostic exclusions. |
| Failure rows were historically scored as negative decisions in some summaries | Gemini file declares `partial=false` despite 40 rows with failure evidence. The new audit recomputes failure-aware conditional metrics and marks the run incomplete. | Keep task execution status separate from classification output and report coverage. |
| Parser heuristics influence interpretation | Recorded heuristic counts include MiniMax CoT 73/108, DeepSeek R1 64/108, Scout 1/108. | Preserve full raw responses where rights/privacy allow, audit parsing independently, and report sensitivity without treating a selected subset as a rerun. |
| Anonymous-ID historical file lacks safe alignment | MiniMax zero-shot uses `clean_0`, etc., absent from corpus IDs. | Recover original ID map; do not join by position. |
| Environment and rights are incomplete | Only `requests` is listed in `requirements.txt`; other historical scripts import additional packages. No root license exists. | Build separate pinned offline-analysis and paid-evaluation environments; obtain rights-holder-approved licenses per artifact. |

## Three excluded diagnostic IDs

1. `honeywell_international_inc__YOY_OPENING_BALANCE_10.0pct_40`
2. `honeywell_international_inc__MR_MODERATE_2.0pct_49`
3. `unitedhealth_group_incorporated__MR_EXTREME_25.0pct_51`

The new offline auditor obtains these from equality with matched clean rendered
statements, not from hand-copying the paper's expected count. All archived data,
model predictions and original labels remain unchanged.

## Safe next release gate

Author reviews findings and ID map → recovers missing original artifacts →
separates historical and revised versions → resolves licensing and disclosure →
independent reviewer runs offline checks → only then publishes a versioned
research artifact. No claim of independent adoption or scholarly peer review
follows merely from completing that workflow.
