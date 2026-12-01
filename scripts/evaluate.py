"""Evaluate a model on annotated documents (or score an existing prediction file).

    python -m scripts.evaluate --model models/CU1-EDS-Pseudo-Cascade-Roles \\
        --data data/my_test_set/ --output outputs/eval.json

    # score predictions already made with scripts/predict.py
    python -m scripts.evaluate --predictions outputs/predictions.jsonl --data data/my_test_set/

Prints the metrics with strict matching (same offsets) and with overlap matching (character
Dice >= 0.8, as in the CU1 Codabench scoring). Only aggregated metrics are written.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data import has_gold, load_documents, read_predictions
from src.metrics import report, score
from src.model import DEFAULT_MODEL


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--data", required=True, help="annotated documents (CAS .json folder or .jsonl)"
    )
    src = ap.add_mutually_exclusive_group()
    src.add_argument(
        "--model",
        default=None,
        help=f"model folder or Hugging Face repository id (default: {DEFAULT_MODEL})",
    )
    src.add_argument("--predictions", help=".jsonl written by scripts/predict.py")
    ap.add_argument("--labels", nargs="*", default=None, help="restrict to these entity types")
    ap.add_argument("--output", default=None, help="write the aggregated metrics (.json)")
    ap.add_argument("--device", choices=["cuda", "cpu"], default=None)
    args = ap.parse_args()

    docs = load_documents(args.data)
    if not has_gold(docs):
        raise SystemExit(
            "--data must contain annotations (CAS .json files or a .jsonl with entities)"
        )
    if not args.predictions:
        from src.model import Cascade

        preds = Cascade(args.model or DEFAULT_MODEL, device=args.device).predict(
            [d["text"] for d in docs], progress=50
        )
    else:
        preds = read_predictions(args.predictions, docs)
    res = score([d["entities"] for d in docs], preds, set(args.labels) if args.labels else None)
    print(f"{len(docs)} documents, {sum(len(d['entities']) for d in docs)} gold entities\n")
    for m in res.values():
        print(report(m) + "\n")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(
            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"→ {args.output}")


if __name__ == "__main__":
    main()
