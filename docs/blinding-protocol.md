# Prospective label-free evaluation preparation

The historical direct-agent preparation path places answers and label-bearing
instance IDs beside the statements. That creates a concrete blinding risk.
The new exporter provides a safer **prospective preparation workflow**. It does
not repair the provenance of past runs, rerun a model, or guarantee blinding.

## Separation of evaluator input and scoring key

```bash
python3 -m src.analysis.blinded_export export \
  --input-dir /path/to/evaluator-inputs/run-001 \
  --private-key-dir /separate/private/scoring-keys/run-001
```

The output directories must be disjoint, including after symlink resolution.
The command never overwrites an existing bundle. It creates:

- `inputs.json`: fixed prospective instructions, an evaluation identifier, and
  questions containing only an opaque case ID and displayed statement text.
- `answer-key.json`: the private mapping to original IDs and archived labels,
  exclusions, input/source hashes, and secret HMAC key. File permissions are
  `0600`. **Never give this file to the evaluator.**

The exporter removes the three flagged diagnostic positives and emits 105
cases for the current reference. The HMAC key comes from the OS randomness
source. Opaque IDs do not reveal error categories through the original ID
strings, and secret-key-derived ordering avoids retaining stratification order.
The answer key allows exact reconstruction for audit. Treat it as private.

## Directory separation is not isolation

For a file-reading agent, mount/copy **only** `inputs.json` into a clean,
independently controlled evaluation environment. Do not mount this repository,
its parent workspace, result archives, the private key directory or original
benchmark. Restrict tools/network access as required by a documented protocol.
Preserve the actual prompt, model identifier, invocation settings, accessible
files, output, error logs and start/end time.

Two directories on the same machine do not stop an agent running under the same
user account from reading both. This exporter does not enforce an OS/container
sandbox. Do not claim it does. A model might also have seen this public dataset
in training or retrieve labels through outside sources. New independently
curated data and appropriate access controls are needed to study that risk.

The instructions explicitly allow abstention and omit the historical guided
checklist. This is a **new proposed protocol**, not an exact reproduction of the
paper's historical experiment. Compare protocols only with a preregistered,
matched design and appropriate domain review.

## Response schema

```json
{
  "evaluation_id": "copy the identifier from inputs.json",
  "responses": [
    {"id": "copy an opaque case ID", "status": "ok", "has_error": false},
    {"id": "copy another opaque case ID", "status": "abstain"},
    {"id": "copy another opaque case ID", "status": "failed", "error": "timeout"}
  ]
}
```

This is a schema illustration, not valid sample output: replace placeholders
with actual matching IDs and use each case at most once. Optional explanations
remain unscored. Missing cases, abstentions and execution failures reduce
decision coverage; they never become no-error answers.

```bash
python3 -m src.analysis.blinded_export score \
  --responses /path/to/actual-responses.json \
  --inputs /path/to/evaluator-inputs/run-001/inputs.json \
  --private-key /separate/private/scoring-keys/run-001/answer-key.json \
  --output /path/to/new-score-report.json
```

The private scorer rejects duplicate/unknown IDs, mismatched evaluation binding,
ambiguous JSON, non-Boolean decisions, and contradictory failure/decision rows.
The CLI requires the actual input bundle. It recomputes the evaluation ID from
the questions/instructions and checks its canonical-content SHA-256 against the
private key, so editing statements while retaining an old ID fails. The writer
also verifies the public/private pairing before creating either file. Extra
question fields, mismatched ID sets and broken HMAC original-ID mappings fail.
An abstention cannot also contain an execution error. The library scorer also
requires the public bundle; there is no implicit ID-only scoring path. Reports
include the verified canonical input hash. CLI reports additionally hash the
actual input, response and private-key files for provenance without revealing
the private key. These commitments do not establish authenticity by themselves.

It reports decision coverage, abstention/failure/missing IDs and metrics
conditional on decided cases. A high conditional score with low coverage is
not complete performance. This does not validate accounting labels, model
identity, independence, or absence of contamination.
Verifying a supplied bundle does not prove an external model actually saw it;
that still requires actual invocation and isolation records.

## A deliberately weak sanity check

```bash
python3 examples/constant_negative.py \
  --inputs /path/to/evaluator-inputs/run-001/inputs.json \
  --output /path/to/constant-negative-responses.json
```

The program reads no answer key and returns `has_error=false` for every case.
On the current 43-clean/62-positive diagnostic set it therefore has 0/43 false
positives **and 0/62 recall**. This demonstrates why a zero-FPR headline alone
cannot establish a useful verifier. It is a trivial deterministic baseline,
not an LLM experiment, an adoption metric or evidence of research recognition.
