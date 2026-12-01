"""Fine-tune the two stages of the model on your own annotated reports.

    python -m scripts.finetune --model models/CU1-EDS-Pseudo-Cascade-Roles \\
        --train data/my_annotations/ --output models/my-finetuned-model

Steps:
1. split the annotated documents into train / dev (or use --dev);
2. measure the starting model on dev;
3. stage 1, NER: continue training the edsnlp pipeline (ner/);
4. stage 2, roles: continue training the role classifier (role_clf/);
5. measure the new model on dev and write a short report.

Settings are read from configs/finetune.yml (or --config); any of them can be overridden on the
command line, e.g. --ner-steps 300.

Each stage keeps its best checkpoint on dev, and keeps the starting weights when training
does not improve them: on your dev set, the output model is never worse than the starting one.
The output folder has the same layout as the starting model (ner/ + role_clf/), so it can be
used with scripts/predict.py, scripts/evaluate.py, or fine-tuned again.
Nothing leaves the machine; only aggregated metrics are written.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from src.data import describe, has_gold, load_documents, split
from src.metrics import headline, score, summary_line
from src.model import DEFAULT_MODEL, Cascade, ner_dir, resolve_model
from src.train import log, train_ner, train_roles


def eval_model(model_dir, docs, device):
    preds = Cascade(model_dir, device=device).predict([d["text"] for d in docs])
    return score([d["entities"] for d in docs], preds)


# --------------------------------------------------------------------------- main
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "finetune.yml"
# config key → command-line option (None on the command line = take the config value)
SETTINGS = {
    "dev_ratio": ("dev_ratio",),
    "seed": ("seed",),
    "stages": ("stages",),
    "device": ("device",),
    "ner_steps": ("ner", "steps"),
    "ner_validations": ("ner", "validations"),
    "ner_batch_tokens": ("ner", "batch_tokens"),
    "ner_lr": ("ner", "lr"),
    "ner_head_lr": ("ner", "head_lr"),
    "role_epochs": ("roles", "epochs"),
    "role_batch_size": ("roles", "batch_size"),
    "role_lr": ("roles", "lr"),
}


def load_settings(args):
    """Settings from the YAML config, overridden by the options given on the command line."""
    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    for name, keys in SETTINGS.items():
        if getattr(args, name) is not None:
            continue
        value = cfg
        for k in keys:
            value = value.get(k) if isinstance(value, dict) else None
        if value is None and name != "device":
            raise SystemExit(f"{args.config}: missing setting {'.'.join(keys)}")
        setattr(args, name, value)
    bad = set(args.stages) - {"ner", "roles"}
    if bad:
        raise SystemExit(f"unknown stage(s) {sorted(bad)}: use ner and/or roles")
    return args


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"starting model folder or Hugging Face repository id (default: {DEFAULT_MODEL})",
    )
    ap.add_argument("--train", required=True, help="annotated reports (CAS .json folder or .jsonl)")
    ap.add_argument("--dev", default=None, help="annotated dev reports (default: part of --train)")
    ap.add_argument("--output", required=True, help="output model folder (must not exist)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="settings (YAML)")
    g = ap.add_argument_group("override a setting of the config file")
    g.add_argument("--dev-ratio", type=float)
    g.add_argument("--seed", type=int)
    g.add_argument("--stages", nargs="+", choices=["ner", "roles"])
    g.add_argument("--device", choices=["cuda", "cpu"])
    g.add_argument("--ner-steps", type=int)
    g.add_argument("--ner-validations", type=int)
    g.add_argument("--ner-batch-tokens", type=int)
    g.add_argument("--ner-lr", type=float)
    g.add_argument("--ner-head-lr", type=float)
    g.add_argument("--role-epochs", type=int)
    g.add_argument("--role-batch-size", type=int)
    g.add_argument("--role-lr", type=float)
    args = load_settings(ap.parse_args())

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    src, out = resolve_model(args.model), Path(args.output)
    if out.exists():
        raise SystemExit(f"{out} already exists: choose another --output")
    train_docs = load_documents(args.train)
    if not has_gold(train_docs):
        raise SystemExit("--train must contain annotations")
    if args.dev:
        dev_docs = load_documents(args.dev)
    else:
        train_docs, dev_docs = split(train_docs, args.dev_ratio, args.seed)
    log(f"device: {device}")
    log("settings: " + ", ".join(f"{k}={getattr(args, k)}" for k in SETTINGS))
    log(f"train: {json.dumps(describe(train_docs), ensure_ascii=False)}")
    log(f"dev:   {json.dumps(describe(dev_docs), ensure_ascii=False)}")
    if len(dev_docs) < 10:
        log("warning: fewer than 10 dev documents, the choice of the best checkpoint will be noisy")

    log("\n=== starting model on dev")
    before = eval_model(src, dev_docs, device)
    log(summary_line("starting model (strict)", before["strict"]))

    out.mkdir(parents=True)
    info = {
        "started_from": str(src),
        "args": {k: v for k, v in vars(args).items()},
        "train": describe(train_docs),
        "dev": describe(dev_docs),
    }
    if "ner" in args.stages:
        log("\n=== stage 1: NER")
        info["ner"] = train_ner(
            ner_dir(src), out / "ner", train_docs, dev_docs, args, device == "cuda"
        )
    else:
        shutil.copytree(ner_dir(src), out / "ner")
    if "roles" in args.stages:
        log("\n=== stage 2: roles")
        info["roles"] = train_roles(
            src / "role_clf", out / "role_clf", train_docs, dev_docs, args, device
        )
    else:
        shutil.copytree(src / "role_clf", out / "role_clf")

    log("\n=== fine-tuned model on dev")
    after = eval_model(out, dev_docs, device)
    for name in ("strict", "overlap"):
        log(f"\nmatching: {before[name]['matching']}")
        log(summary_line("starting model", before[name]))
        log(summary_line("fine-tuned model", after[name]))
    info["dev_metrics"] = {"starting": headline(before), "finetuned": headline(after)}
    (out / "finetune_report.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log(f"\nmodel → {out}  (report: {out / 'finetune_report.json'})")


if __name__ == "__main__":
    main()
