# What was cut from arXiv:2605.29586v1 for the KDD 2027 D&B version

Every change to the paper text is a deletion: no sentence was reworded and no new prose was added. Template plumbing (document class, `acks` environment, starred floats, column widths, `\url`, bibliography style) and two floats moved verbatim into the appendix are the only non-deletions. Check it yourself with

```bash
git diff --no-index --word-diff paper/arxiv-2605.29586v1/main.tex paper/kdd2027-db/main.tex
```

## Totals (abstract through acknowledgments, appendix excluded)

| | arXiv v1 | KDD version |
|---|---:|---:|
| Words of running text, floats excluded (approx.) | 9,897 | 4,955 |
| Tables, figures, algorithms in the body | 21 | 8 |
| Figures in the body | 9 | 0 |

100 cuts in total, 11 of them whole figures or tables; 2 floats moved to the appendix. Word counts below are approximate (LaTeX commands stripped, citations counted as one word).

## Moved to the appendix (unchanged)

- `alg:injection`: Algorithm 1 "Error Injection for FinVerBench", now printed in Appendix C. The body still cites it.
- `tab:mcnemar`: Table "McNemar's test: Claude Sonnet 4 vs. GPT-4.1" (2x2 contingency table with the chi-square and exact p-values), now Table 9 in Appendix B. The body still cites it.

## Cuts, in paper order within each pass

Section numbers are those of arXiv v1; table numbers are those of the KDD PDF. 
IDs give the pass: R/T/X/I/M/S/B/D/F/L/A/P/Q = pass 1, N = 2, G = 3, H = 4, J = 5, K = 6, M1–M4 = 7, O = 8.

| ID | Where and what | Kind | Words | Starts with |
|---|---|---|---:|---|
| R1 | 2.1 Financial NLP Benchmarks: FinanceBench paragraph | text | 36 | `FinanceBench~\citep{islam2023financebench} scaled to 10,231 questions about publ` |
| R2 | 2.1: FinBen / FinanceReasoning / DocMath-Eval / FinanceMATH paragraph | text | 110 | `The most comprehensive effort to date is FinBen~\citep{xie2024finben}, which agg` |
| R3 | 2.1: DocFinQA / SECQUE / Fin-RATE / FinSheet-Bench paragraph | text | 69 | `More recently, specialized benchmarks have targeted specific gaps: DocFinQA~\cit` |
| R4 | 2.2 LLMs for Financial Analysis: BloombergGPT / FinGPT paragraph | text | 43 | `Domain-specific financial LLMs, including BloombergGPT~\citep{wu2023bloomberggpt` |
| R5 | 2.2: regulatory-compliance sentence (compliance2025) | text | 15 | `\citet{compliance2025} evaluated LLMs for regulatory compliance verification, fi` |
| R6 | 2.3 LLM Hallucination and Numerical Reliability (whole subsection) | text | 142 | `\subsection{LLM Hallucination and Numerical Reliability} \label{sec:related:hall` |
| T1 | 3.1 Task Formulation: "three-tiered formulation" sentence | text | 23 | `This three-tiered formulation captures increasing levels of verification capabil` |
| X1 | 3.3 Error Taxonomy: the four per-category paragraphs (Table 2 and appendix Table 11 carry the same definitions) | text | 303 | `\paragraph{Category 1: Arithmetic Errors (AE).} These errors violate within-stat` |
| I1 | 3.4 Error Injection: "Single-error injection" paragraph (restated under Limitations) | text | 31 | `\paragraph{Single-error injection.} We inject exactly one error per instance to ` |
| M1 | 3.6 Evaluation Metrics: "Explanation quality" and "Magnitude sensitivity curve" paragraphs (neither is reported in the results) | text | 110 | `\paragraph{Explanation quality.} For qualitative analysis, we define a 3-point s` |
| S1 | 4: lone subsection heading "Baselines and Models" (4.2 is cut) | text | 4 | `\subsection{Baselines and Models} \label{sec:models}` |
| S2 | 4 Setup: MiniMax zero-/few-shot pilot sentence (kept in Finding 4) | text | 28 | `Supplementary zero-shot and few-shot runs for MiniMax M2.5 produce the same qual` |
| S3 | 4 Setup: response-parsing sentence (kept in Appendix B) | text | 19 | `Responses are parsed with a multi-stage pipeline: JSON extraction from code fenc` |
| S4 | 4.2 Implementation (whole subsection; cost and IDs kept in Appendix B) | text | 149 | `\subsection{Implementation} \label{sec:implementation} All experiments are imple` |
| B1 | 5.1: pointer sentence to the per-category table and threshold figure | text | 8 | `\Cref{tab:per_category} and \Cref{fig:threshold} present these results in detail` |
| B2 | 5.1: Table "Rule-based verifier detection rate by error category" (numbers are in the 5.1 text) | float | 63 | `\begin{table}[t] \centering \small \caption{Rule-based verifier detection rate b` |
| B3 | 5.1: Figure "Detection performance of the rule-based verifier vs. threshold" (same data as Table 4) | float | 51 | `\begin{figure*}[t] \centering \includegraphics[width=0.95\textwidth]{figures/fig` |
| D1 | 5.3 Dataset Analysis: Figure "Dataset composition" (same counts as Table 3) | float | 29 | `\begin{figure*}[t] \centering \includegraphics[width=0.9\textwidth]{figures/figu` |
| D2 | 5.3: pointer sentence to the composition figure | text | 11 | `\Cref{fig:dataset_composition} shows the distribution of instances across error ` |
| D3 | 5.3: Figure "Heatmap of instances by error type x magnitude" | float | 34 | `\begin{figure}[t] \centering \includegraphics[width=\columnwidth]{figures/figure` |
| D4 | 5.3: sentence on the heatmap | text | 15 | `The error type $\times$ magnitude grid (\Cref{fig:taxonomy_heatmap}) confirms un` |
| F1 | 5.5 Framework for LLM Evaluation (whole subsection; prompts are in Appendix A) | text | 108 | `\subsection{Framework for LLM Evaluation} \label{sec:results:framework} \benchma` |
| L1 | 5.6: Figure "Heatmap comparison of complete verification systems" (same data as Table 5) | float | 32 | `\begin{figure}[t] \centering \includegraphics[width=\columnwidth]{figures/figure` |
| L2 | 5.6 Finding 1: pointer sentence to the precision-recall and heatmap figures | text | 7 | `\Cref{fig:precision_recall} and \Cref{fig:model_comparison} visualize this calib` |
| L3 | 5.6: Figure "Detection sensitivity by error magnitude" (same data as the magnitude table, itself cut as N16) | float | 26 | `\begin{figure}[t] \centering \includegraphics[width=\columnwidth]{figures/figure` |
| L4 | 5.6: Figure "Error-category recall" (same data as Table 6) | float | 29 | `\begin{figure*}[t] \centering \includegraphics[width=0.98\textwidth]{figures/fig` |
| L5 | 5.6: Figure "Specificity on the 43 clean statements" (same data as Table 6, bottom row) | float | 35 | `\begin{figure*}[t] \centering \includegraphics[width=0.98\textwidth]{figures/fig` |
| A1 | 6.1 What Makes Financial Verification Hard? (whole subsection) | text | 258 | `\subsection{What Makes Financial Verification Hard?} \label{sec:analysis:hard} O` |
| A2 | 6.2 The Precision-Recall Spectrum (whole subsection; restates Finding 1) | text | 312 | `\subsection{The Precision-Recall Spectrum in Financial Verification} \label{sec:` |
| A3 | 6.6 Relationship to Existing Benchmarks (whole subsection) | text | 137 | `\subsection{Relationship to Existing Benchmarks} \label{sec:analysis:comparison}` |
| P1 | 7.1 Implications: lead-in, "Verification as a safety check" and "Materiality thresholds" | text | 233 | `Our benchmark design and baseline analysis have direct implications for the depl` |
| P2 | 7.1: "The incomplete-model problem" paragraph | text | 92 | `\paragraph{The incomplete-model problem.} Our noise floor analysis reveals that ` |
| Q1 | 7.2 External validity: MiniMax zero-/few-shot sentence (kept in Finding 4) | text | 45 | `In supplementary experiments, we also evaluated MiniMax under zero-shot and few-` |
| Q2 | 7.2 External validity: earlier DeepSeek R1 gateway attempt | text | 32 | `We note that an earlier attempt to evaluate DeepSeek R1 via a third-party API ga` |
| Q3 | 7.2: "Statistical validity" paragraph (Wilson bound and balanced split stated earlier) | text | 80 | `\paragraph{Statistical validity.} The clean split remains small: with 43 clean i` |
| Q4 | 7.2: "Robustness across these limitations" paragraph | text | 77 | `\paragraph{Robustness across these limitations.} Despite the caveats above, the ` |
| Q5 | 7.3 Future Work (whole subsection) | text | 210 | `\subsection{Future Work} \label{sec:future} Several extensions would strengthen ` |
| Q6 | 7.4 Ethics: "Environmental impact" paragraph | text | 21 | `\paragraph{Environmental impact.} Our evaluation requires approximately 10--15 m` |
| N1 | 1 Introduction: "We treat verification and generation as distinct tasks" paragraph | text | 59 | `We treat \emph{verification} and \emph{generation} as distinct tasks that warran` |
| N2 | 3.1 Task Formulation: formal output definitions for localization and explanation (explanations are not scored) | text | 53 | `For localization, the model must output a set of line-item identifiers $\hat{L} ` |
| N3 | 4 Setup / Sampling: Codex CLI sentence (in Appendix B) | text | 14 | `The later Codex CLI GPT evaluations were run directly on this 105-instance obser` |
| N4 | 4 Setup / Sampling: not-enough-information labelling sentence (stated in 3.5 and 5.4) | text | 16 | `The removed instances are labeled not-enough-information in the release metadata` |
| N5 | 4 Setup / Protocol: Codex CLI no-tools preamble sentence (in Appendix B) | text | 39 | `For Codex CLI rows, this same verification prompt is preceded by a short access-` |
| N6 | 4 Setup / Protocol: "fixed-prompt diagnostic condition" sentence (restates the previous one) | text | 26 | `The cross-model table therefore reports a fixed-prompt diagnostic condition, not` |
| N7 | 5.1 Rule-Based Baseline: "An important corollary" paragraph (threshold vs. magnitude) | text | 76 | `An important corollary: at tight thresholds, detection depends on \emph{which fi` |
| N8 | 5.2 Verification Gap: closing "important implications" paragraph | text | 56 | `This analysis has important implications. The verification gap quantifies the va` |
| N9 | 5.3 Dataset Analysis: Figure "Revenue vs. total assets / injection coverage" (the ranges and coverage are in the text) | float | 45 | `\begin{figure*}[t] \centering \includegraphics[width=0.85\textwidth]{figures/fig` |
| N10 | 5.3: figure reference after the sector counts | text | 1 | `(\Cref{fig:diversity})` |
| N11 | 5.3: figure reference after "checkable accounting relationships per company" | text | 1 | `(\Cref{fig:diversity})` |
| N12 | 5.3: CL-D&A exclusion sentence (third statement of it) | text | 26 | `The twelfth defined subtype, CL-D\&A, is excluded from the main benchmark becaus` |
| N13 | 5.6 LLM Evaluation: sentence restating how the 105-instance subset was formed | text | 21 | `This subset is the shared 108-instance LLM sample after relabeling three hidden-` |
| N14 | 5.6: sentence on the excluded Gemini run (stated in 4 and Appendix B) | text | 21 | `The attempted Gemini 2.5 Pro run is omitted from the main table because 40/108 c` |
| N15 | 5.6 Finding 3: pointer sentence to the magnitude table | text | 10 | `\Cref{tab:magnitude_results} presents detection rates by magnitude after excludi` |
| N16 | 5.6 Finding 3: Table "Detection rate by error magnitude" (the finding is stated in the text) | float | 59 | `\begin{table}[t] \centering \small \caption{Detection rate (\%) by error magnitu` |
| N17 | 5.6: "Implications and caveats" paragraph (6.3 makes the same paired comparison) | text | 101 | `\paragraph{Implications and caveats.} These results reveal that financial verifi` |
| N18 | 6.3 Significance: two sentences repeating the discordant-pair breakdown | text | 37 | `On the 43 clean instances, all 41 discordant pairs favor Claude; on the 62 obser` |
| N19 | 6.5 Rounded Benchmark: "Arithmetic verification" and "Anomaly detection via decimal patterns" paragraphs (summarised in the section opening) | text | 125 | `\paragraph{Arithmetic verification.} For cross-statement linkage errors (CL), Cl` |
| N20 | 7.1 Implications: "The calibration challenge" paragraph (restates 5.6 and 6.4) | text | 164 | `\paragraph{The calibration challenge.} Under the original guided-checklist promp` |
| N21 | 7.2 Construct validity: rounding sentences (6.5 reports the same numbers) | text | 79 | `Additionally, unrounded error injection produces fractional values (e.g., \$534.` |
| G1 | 2.1 Financial NLP Benchmarks: FinQA / TAT-QA / ConvFinQA sentences (the introduction names the same benchmarks; FinQA stays in Table 1) | text | 44 | `FinQA~\citep{chen2021finqa} introduced 8,281 question-answer pairs over 2,789 ea` |
| G2 | 2.4 Positioning: subsection heading and the three-item list (the same three dimensions are Table 1's columns); the pointer sentence to Table 1 is kept | text | 59 | `\subsection{Positioning of \benchmark{}} \label{sec:related:positioning} \benchm` |
| G3 | 3.5 Benchmark Statistics: sentence on the 7 excluded companies (stated in 3.2) | text | 21 | `Seven companies from the initial 50 were excluded due to non-standard reporting ` |
| G4 | 3.5: "magnitude distribution is approximately uniform" sentence (Table 3 gives the bins) | text | 16 | `The magnitude distribution is approximately uniform across the four ranges, enab` |
| G5 | 5.1: pointer sentence to the precision-recall figure | text | 17 | `\Cref{fig:precision_recall} provides a precision-recall visualization that conte` |
| G6 | 5.1: Figure "Precision-recall trade-off across verification systems" (every point is a row of Table 5) | float | 47 | `\begin{figure}[t] \centering \includegraphics[width=\columnwidth]{figures/figure` |
| G7 | 5.2 Verification Gap: "This gap arises from two sources:" lead-in | text | 6 | `This gap arises from two sources:` |
| G8 | 5.2: "Implicit constraints" paragraph | text | 47 | `\paragraph{Implicit constraints.} Some consistency checks require domain knowled` |
| G9 | 5.3 Dataset Analysis: opening sentence restating per-company coverage (3.5 gives it) | text | 33 | `The benchmark provides systematic coverage across all four error categories (\Cr` |
| G10 | 6.3 Pairwise analysis: closing caveat sentence (made in 4 and 6.3 already) | text | 22 | `We report these tests as paired diagnostics for one prompt/rendering condition, ` |
| G11 | 6.4 Anatomy of False Positives: Amazon example (the Cisco example is kept) | text | 29 | `Similarly, on Amazon's clean instance, GPT-4.1 computes $\text{IBT} - \text{Tax}` |
| G12 | 7.1 Implications for Financial AI Deployment (whole subsection, i.e. the "Intra-family calibration gap" and "Tool-augmented verification" paragraphs left after pass 2) | text | 222 | `\subsection{Implications for Financial AI Deployment} \paragraph{Intra-family ca` |
| G13 | 7.2 External validity: sentence on all runs sharing one prompt family (stated in 4) | text | 24 | `All complete runs are evaluated under the same original CoT prompting family on ` |
| G14 | 8 Conclusion: opening summary paragraph (restates the abstract) | text | 68 | `We introduced \benchmark{}, a benchmark validity study for financial statement v` |
| H1 | 3.2 Data Source: the lead-in and the three lists of extracted Balance Sheet / Income Statement / Cash Flow line items | text | 87 | `For each company, we extract the following financial statement components: \para` |
| H2 | 3.3 Error Taxonomy: "designed to span the space of numerical inconsistencies" sentence | text | 27 | `The instantiated taxonomy is designed to span the space of numerical inconsisten` |
| H3 | 3.6 Metrics: why Wilson rather than Wald intervals | text | 24 | `The Wilson interval is preferred over the Wald interval for proportions near 0 o` |
| H4 | 4 Setup / Protocol: rounding-tolerance sentence (the prompt text in Appendix A contains it) | text | 28 | `The reported CoT prompt also includes the same rounding-tolerance instruction fo` |
| H5 | 4 Setup / Protocol: JSON response-format sentence (visible in the Appendix A prompts) | text | 18 | `All strategies instruct the model to respond in structured JSON format with dete` |
| H6 | 5.3 Dataset Analysis: "sectoral diversity ensures" sentence | text | 15 | `This sectoral diversity ensures that the benchmark captures variation in financi` |
| H7 | 5.4 Validation: "rounded detection is the more conservative estimate" sentence (opening of Section 5 says it) | text | 22 | `Because realistic rounded rendering can remove visible decimal cues, we treat ro` |
| H8 | 6.4 Anatomy of False Positives: paragraph on GPT-4.1's two true negatives (UPS, Berkshire Hathaway) | text | 60 | `The 2 true negatives (UPS and Berkshire Hathaway) succeed not because GPT-4.1 us` |
| H9 | 7.2 Limitations: "Observability" paragraph (the not-enough-information relabelling is described in 3.5 and 5.4) | text | 74 | `\paragraph{Observability.} A generated positive instance whose perturbed field i` |
| J1 | 1 Introduction: "Reliable automated verification would therefore be valuable" sentence | text | 21 | `Reliable automated verification would therefore be valuable both as a safety lay` |
| J2 | 2.2: "complements AuditBench" sentence (restates the three differences just listed) | text | 10 | `\benchmark{} complements AuditBench by providing XBRL-native, cross-statement ve` |
| J3 | 3.4 Magnitude selection: "0.5--5% range interesting as a sensitivity region" sentence | text | 17 | `This makes the 0.5--5\% range interesting as a sensitivity region rather than as` |
| J4 | 4 Setup / Evaluated LLMs: "spans multiple access paths" sentence | text | 14 | `The complete-run model set spans multiple access paths and both closed-source an` |
| J5 | 5.6 Finding 1: "Between these poles" sentence (the four FPRs are in Table 5) | text | 33 | `Between these poles, Gemma 3 27B, Llama 4 Maverick, Qwen 3 235B, and Llama 4 Sco` |
| J6 | 6.4: "The remaining 2 instances (4.9%)" sentence (Table 7 lists them as Other) | text | 11 | `The remaining 2 instances (4.9\%) involve structural differences in financial re` |
| J7 | 6.4: "Claude demonstrates more of this capability" sentence | text | 14 | `Claude demonstrates more of this capability under the original prompt; GPT-4.1 g` |
| J8 | 8 Conclusion: "publicly available at the repository URL specified in the camera-ready version" (KDD wants the link at submission; see notes) | text | 16 | `\benchmark{} and all associated code are publicly available at the repository UR` |
| K1 | 1 Contributions, item 2: clause on CL-D&A being specified but excluded (Table 2 caption states it) | text | 19 | `; the CL-D\&A subtype is specified but excluded from the main evaluation because` |
| K2 | 3.3 Error Taxonomy: CL-D&A exclusion sentence (Table 2 caption states it) | text | 35 | `The taxonomy defines twelve subtypes, but the current benchmark instantiates ele` |
| K3 | 3.5 Benchmark Statistics: parenthetical on CL-D&A in the generation list | text | 20 | `(the twelfth defined subtype, CL-D\&A, is excluded from the current benchmark du` |
| K4 | 6.5: "The cleanest way to quantify this confound" sentence | text | 13 | `The cleanest way to quantify this confound is to remove the decimal cue.` |
| K5 | 7.2 Internal validity: temperature-0 sentence (Section 4 already notes the Codex CLI runs could not set temperature) | text | 24 | `We evaluate at temperature 0 for deterministic output, so stochastic variation a` |
| M1 | 2.1: "To the best of our knowledge, prior financial benchmarks do not directly evaluate" sentence (Table 1's caption makes the same claim) | text | 27 | `To the best of our knowledge, prior financial benchmarks do not directly evaluat` |
| M2 | 3.4 Error Injection: "Several design decisions merit discussion:" lead-in | text | 5 | `Several design decisions merit discussion:` |
| M3 | 5.4 Benchmark Validation: "We validate the benchmark through several checks:" lead-in | text | 7 | `We validate the benchmark through several checks:` |
| M4 | 5.6 Finding 4: MiniMax zero-/few-shot pilot sentence (single-model supplementary run) | text | 27 | `MiniMax shows the same always-error behavior under supplementary zero-shot and f` |
| O1 | 3.6 Evaluation Metrics: "We evaluate models on three levels" lead-in (its third level, explanation quality, was cut as M1) | text | 13 | `We evaluate models on three levels corresponding to the task formulation in \Cre` |
