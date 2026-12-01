"""Training of the two stages, starting from an existing model.

Both functions keep the best checkpoint on dev and keep the starting weights when training does
not improve them. `cfg` holds the settings of configs/finetune.yml (see scripts/finetune.py):
seed, ner_steps, ner_validations, ner_batch_tokens, ner_lr, ner_head_lr, role_epochs,
role_batch_size, role_lr.
"""

from __future__ import annotations

import collections
import math
import random
import shutil
import time

from .model import RoleClassifier, load_ner
from .schema import FAMILY


def log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------------------- stage 1
def to_edsnlp_docs(nlp, docs):
    out, n_bad = [], 0
    for d in docs:
        doc = nlp.make_doc(d["text"])
        spans = []
        for e in d["entities"]:
            span = doc.char_span(e["start"], e["end"], label=e["label"], alignment_mode="expand")
            if span is None:
                n_bad += 1
                continue
            spans.append(span)
        doc.spans["gold_spans"] = spans
        out.append(doc)
    return out, n_bad


def ner_dev_f1(nlp, va_docs):
    """Entity F1 on dev with the same scorer as edsnlp's validation during training."""
    from edsnlp.metrics.ner import NerExactMetric

    blank = []
    for d in va_docs:
        c = d.copy()
        c.spans["gold_spans"] = []
        blank.append(c)
    preds = list(nlp.pipe(blank))
    return float(NerExactMetric(span_getter="gold_spans")(va_docs, preds)["micro"]["f"])


def train_ner(src_ner, out_ner, train_docs, dev_docs, cfg, use_cuda):
    import edsnlp
    import torch
    from edsnlp.metrics.ner import NerExactMetric
    from edsnlp.training import ScheduledOptimizer, TrainingData, train

    nlp = load_ner(src_ner)
    if use_cuda:
        nlp.to("cuda")
    tr, bad_tr = to_edsnlp_docs(nlp, train_docs)
    va, bad_va = to_edsnlp_docs(nlp, dev_docs)
    start_f = ner_dev_f1(nlp, va)
    log(f"[NER] starting model, dev entity F1 = {start_f:.4f}")
    shutil.copytree(src_ner, out_ner)
    best = {"f": start_f, "step": 0}
    if bad_tr or bad_va:
        log(f"[NER] {bad_tr + bad_va} entities do not align with token boundaries and are skipped")
    work = out_ner.parent / "_ner_training"
    optimizer = ScheduledOptimizer.draft(
        optim=torch.optim.AdamW,
        total_steps=cfg.ner_steps,
        groups=[
            {
                "selector": "ner[.]embedding[.]embedding",
                "lr": {
                    "@schedules": "linear",
                    "warmup_rate": 0.1,
                    "start_value": 0,
                    "max_value": cfg.ner_lr,
                },
            },
            {
                "selector": ".*",
                "lr": {
                    "@schedules": "linear",
                    "warmup_rate": 0.1,
                    "start_value": cfg.ner_head_lr,
                    "max_value": cfg.ner_head_lr,
                },
            },
        ],
    )

    def on_validation(metrics):
        val = metrics.get("validation") or metrics
        f = ((val.get("ner") or {}).get("micro") or {}).get("f") if isinstance(val, dict) else None
        if f is None:
            return
        log(f"[NER] step {metrics.get('step')}: dev entity F1 = {f:.4f}")
        if f > best["f"]:
            best.update(f=float(f), step=metrics.get("step"))
            shutil.rmtree(out_ner)
            nlp.to_disk(out_ner)
            log(f"[NER] new best model saved (F1 {f:.4f})")

    t0 = time.perf_counter()
    train(
        nlp=nlp,
        max_steps=cfg.ner_steps,
        validation_interval=max(1, cfg.ner_steps // cfg.ner_validations),
        checkpoint_interval=cfg.ner_steps + 1,
        train_data=TrainingData(
            data=edsnlp.data.from_iterable(tr),
            batch_size=f"{cfg.ner_batch_tokens} tokens",
            pipe_names=["ner"],
            shuffle="dataset",
        ),
        val_data=edsnlp.data.from_iterable(va),
        scorer={"ner": NerExactMetric(span_getter="gold_spans")},
        optimizer=optimizer,
        grad_max_norm=1.0,
        output_dir=str(work),
        on_validation_callback=on_validation,
        logger=False,
        num_workers=0,
        seed=cfg.seed,
        cpu=not use_cuda,
    )
    shutil.rmtree(work, ignore_errors=True)
    kept = "fine-tuned" if best["step"] else "starting (no improvement on dev)"
    log(
        f"[NER] done in {time.perf_counter() - t0:.0f}s; "
        f"kept the {kept} model, dev F1 {best['f']:.4f}"
    )
    return {"start_dev_f1": start_f, "best_dev_f1": best["f"], "best_step": best["step"]}


# --------------------------------------------------------------------------- stage 2
def role_examples(clf, docs):
    idx = {r: i for i, r in enumerate(clf.roles)}
    xs, ys, fams = [], [], []
    for d in docs:
        ents = [e for e in d["entities"] if e["label"] in FAMILY and e.get("role") in idx]
        xs += clf.inputs(d["text"], ents)
        ys += [idx[e["role"]] for e in ents]
        fams += [FAMILY[e["label"]] for e in ents]
    return xs, ys, fams


def role_accuracy(clf, xs, ys, fams, bs=64):
    if not xs:
        return 0.0
    ok = 0
    clf.model.eval()
    with clf.torch.no_grad():
        for k in range(0, len(xs), bs):
            pred = clf.logits(xs[k : k + bs], fams[k : k + bs]).argmax(-1).tolist()
            ok += sum(int(p == y) for p, y in zip(pred, ys[k : k + bs]))
    return ok / len(xs)


def train_roles(src_dir, out_dir, train_docs, dev_docs, cfg, device):
    import torch

    clf = RoleClassifier(src_dir, device=device)
    xs, ys, fams = role_examples(clf, train_docs)
    dxs, dys, dfams = role_examples(clf, dev_docs)
    log(
        f"[roles] {len(xs)} training entities, {len(dxs)} dev entities "
        f"({dict(collections.Counter(clf.roles[y] for y in ys))})"
    )
    start_acc = role_accuracy(clf, dxs, dys, dfams)
    log(f"[roles] starting model, dev role accuracy (gold entities) = {start_acc:.4f}")
    best = {"acc": start_acc, "epoch": 0}
    shutil.copytree(src_dir, out_dir)
    if not xs:
        log("[roles] no entity with a role in the training data: stage skipped")
        return {"start_dev_acc": start_acc, "best_dev_acc": start_acc, "best_epoch": 0}

    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    opt = torch.optim.AdamW(clf.model.parameters(), lr=cfg.role_lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(xs) / cfg.role_batch_size)
    total = steps_per_epoch * cfg.role_epochs
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm))
    )
    order = list(range(len(xs)))
    t0 = time.perf_counter()
    for epoch in range(1, cfg.role_epochs + 1):
        clf.model.train()
        rng.shuffle(order)
        loss_sum = 0.0
        for k in range(0, len(order), cfg.role_batch_size):
            b = order[k : k + cfg.role_batch_size]
            logits = clf.logits([xs[i] for i in b], [fams[i] for i in b])
            loss = torch.nn.functional.cross_entropy(
                logits, torch.tensor([ys[i] for i in b], device=clf.device)
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clf.model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(b)
        acc = role_accuracy(clf, dxs, dys, dfams)
        log(
            f"[roles] epoch {epoch}/{cfg.role_epochs}: train loss {loss_sum / len(xs):.4f}, "
            f"dev role accuracy {acc:.4f}"
        )
        if acc > best["acc"]:
            best.update(acc=acc, epoch=epoch)
            shutil.rmtree(out_dir)
            clf.save(out_dir, {"finetuned_from": str(src_dir), "finetune_epoch": epoch})
            log(f"[roles] new best model saved (accuracy {acc:.4f})")
    kept = "fine-tuned" if best["epoch"] else "starting (no improvement on dev)"
    log(
        f"[roles] done in {time.perf_counter() - t0:.0f}s; kept the {kept} model, "
        f"dev accuracy {best['acc']:.4f}"
    )
    return {"start_dev_acc": start_acc, "best_dev_acc": best["acc"], "best_epoch": best["epoch"]}
