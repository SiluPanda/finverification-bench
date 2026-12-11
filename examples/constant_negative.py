"""Sanity-check baseline only: answer no-error for every case, without labels.

This is deliberately uninformative. It makes no model calls and illustrates
why zero false positives alone does not establish useful verification.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis.artifact_audit import AuditError, read_json
from src.analysis.blinded_export import validate_public_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        inputs = read_json(args.inputs)
        validate_public_bundle(inputs)
    except (AuditError, OSError, json.JSONDecodeError) as error:
        parser.exit(2, f"Invalid evaluator inputs: {error}\n")
    response = {
        "evaluation_id": inputs["evaluation_id"],
        "method": "constant-negative sanity check; not a model evaluation",
        "responses": [{"id": case["id"], "status": "ok", "has_error": False}
                      for case in inputs["questions"]],
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(response, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
