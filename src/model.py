"""The two-stage model.

A model folder holds:
    ner/        edsnlp pipeline (eds.ner_crf), 16 entity types
    role_clf/   transformers sequence classifier + role_config.json
This is the layout of the Hugging Face repository PARTAGES-CU1/CU1-EDS-Pseudo-Cascade-Roles,
and the layout written by scripts/finetune.py.
"""

from __future__ import annotations

import json
from pathlib import Path

from .schema import ALLOWED_ROLES, FAMILY, ROLES

HUB_REPO = "PARTAGES-CU1/CU1-EDS-Pseudo-Cascade-Roles"
DEFAULT_MODEL = f"models/{HUB_REPO.split('/')[-1]}"


def resolve_model(path_or_repo=DEFAULT_MODEL):
    """Local model folder; downloads it from the Hugging Face Hub if needed.

    - an existing folder is used as is;
    - the default folder (models/CU1-EDS-Pseudo-Cascade-Roles) or a Hub repository id
      ("PARTAGES-CU1/...") is downloaded once into models/ (requires `hf auth login` and access
      to the repository).
    """
    path = Path(path_or_repo)
    if path.is_dir():
        return path
    if str(path_or_repo) == DEFAULT_MODEL:
        repo_id, local = HUB_REPO, path
    elif "/" in str(path_or_repo) and len(Path(path_or_repo).parts) == 2:
        repo_id, local = str(path_or_repo), Path("models") / Path(path_or_repo).name
        if local.is_dir():
            return local
    else:
        raise SystemExit(f"model folder not found: {path_or_repo}")
    print(f"downloading {repo_id} from the Hugging Face Hub into {local} …", flush=True)
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=repo_id, local_dir=str(local))
    except Exception as exc:
        raise SystemExit(
            f"could not download {repo_id} ({type(exc).__name__}: {exc}).\n"
            "Ask the CU1 team for access, run `hf auth login`, then\n"
            f"  hf download {repo_id} --local-dir {local}\n"
            "On a server without internet access, copy the model folder from another machine."
        ) from exc
    return local


def ner_dir(model_dir):
    model_dir = Path(model_dir)
    for cand in (model_dir / "ner", model_dir):
        if (cand / "config.cfg").is_file():
            return cand
    raise FileNotFoundError(f"no edsnlp pipeline (ner/config.cfg) in {model_dir}")


def load_ner(path):
    """edsnlp.load, robust to the transformers version.

    Depending on the version, the reloaded CamemBERT tokenizer may lose the normalizer saved
    in its tokenizer.json (normalizer = None), and edsnlp then fails when it adds the
    newline token. The None is replaced with the saved normalizer, which gives the same
    behaviour as in training whatever the version.
    """
    import edsnlp
    import tokenizers

    saved = None
    for tj in sorted(Path(path).rglob("tokenizer.json")):
        try:
            saved = tokenizers.Tokenizer.from_file(str(tj)).normalizer
        except Exception:
            saved = None
        if saved is not None:
            break
    original = tokenizers.normalizers.Sequence

    def sequence(items):
        items = [saved if n is None else n for n in items]
        return original([n for n in items if n is not None])

    tokenizers.normalizers.Sequence = sequence
    try:
        return edsnlp.load(str(path))
    finally:
        tokenizers.normalizers.Sequence = original


def ner_entities(doc):
    """Spans predicted by the edsnlp pipeline → entities (16 types, no duplicate)."""
    from .schema import LABELS

    seen, out = set(), []
    groups = list(doc.spans.values()) + ([list(doc.ents)] if doc.ents else [])
    for group in groups:
        for span in group:
            key = (int(span.start_char), int(span.end_char), span.label_)
            if span.label_ in LABELS and key not in seen:
                seen.add(key)
                out.append({"start": key[0], "end": key[1], "label": key[2]})
    return sorted(out, key=lambda e: (e["start"], e["end"], e["label"]))


# --------------------------------------------------------------------------- roles
def zone(start, n):
    r = start / max(n, 1)
    return "début" if r < 0.15 else ("fin" if r > 0.85 else "milieu")


def make_input(text, start, end, label, ctx_left=300, ctx_right=150):
    """Input of the role classifier: "LABEL | zone | left [[ entity ]] right"."""

    def clean(s):
        return s.replace("\r", "").replace("\n", " ⏎ ")

    left = text[max(0, start - ctx_left) : start]
    right = text[end : end + ctx_right]
    entity = clean(text[start:end])
    return f"{label} | {zone(start, len(text))} | {clean(left)} [[ {entity} ]] {clean(right)}"


class RoleClassifier:
    def __init__(self, path, device=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.path = Path(path)
        self.cfg = json.loads((self.path / "role_config.json").read_text(encoding="utf-8"))
        self.roles = list(self.cfg.get("roles", ROLES))
        self.ctx_left = int(self.cfg.get("ctx_left", 300))
        self.ctx_right = int(self.cfg.get("ctx_right", 150))
        self.max_len = int(self.cfg.get("max_len", 384))
        self.mask = {f: [r in ALLOWED_ROLES[f] for r in self.roles] for f in ALLOWED_ROLES}
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.path))
        self.model.to(self.device).eval()

    def inputs(self, text, ents):
        return [
            make_input(text, e["start"], e["end"], e["label"], self.ctx_left, self.ctx_right)
            for e in ents
        ]

    def logits(self, xs, families):
        torch = self.torch
        enc = self.tokenizer(
            xs, truncation=True, max_length=self.max_len, padding=True, return_tensors="pt"
        ).to(self.device)
        with torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            out = self.model(**enc).logits.float()
        mask = torch.tensor([self.mask[f] for f in families], device=self.device)
        return out.masked_fill(~mask, float("-inf"))

    def predict(self, items, batch_size=64):
        """items: list of (text, entity); writes entity["role"] in place."""
        self.model.eval()
        with self.torch.no_grad():
            for k in range(0, len(items), batch_size):
                batch = items[k : k + batch_size]
                xs = [
                    make_input(t, e["start"], e["end"], e["label"], self.ctx_left, self.ctx_right)
                    for t, e in batch
                ]
                pred = self.logits(xs, [FAMILY[e["label"]] for _, e in batch]).argmax(-1).tolist()
                for (_, e), p in zip(batch, pred):
                    e["role"] = self.roles[p]

    def save(self, out_dir, extra_cfg=None):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out_dir)
        self.tokenizer.save_pretrained(out_dir)
        cfg = {
            k: self.cfg[k]
            for k in ("roles", "ctx_left", "ctx_right", "max_len", "base_model")
            if k in self.cfg
        }
        cfg.update(extra_cfg or {})
        (out_dir / "role_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


class Cascade:
    """NER (edsnlp) then role classifier, as in the delivered system."""

    def __init__(self, model_dir=DEFAULT_MODEL, device=None):
        import torch

        self.model_dir = resolve_model(model_dir)
        use_cuda = (device or ("cuda" if torch.cuda.is_available() else "cpu")) == "cuda"
        self.nlp = load_ner(ner_dir(model_dir))
        if use_cuda:
            self.nlp.to("cuda")
        self.roles = RoleClassifier(
            self.model_dir / "role_clf", device="cuda" if use_cuda else "cpu"
        )

    def predict(self, texts, batch_size=8, progress=None):
        out = []
        for i, doc in enumerate(self.nlp.pipe(texts, batch_size=batch_size)):
            out.append(ner_entities(doc))
            if progress and (i + 1) % progress == 0:
                print(f"  NER {i + 1}/{len(texts)}", flush=True)
        items = [(t, e) for t, ents in zip(texts, out) for e in ents if e["label"] in FAMILY]
        self.roles.predict(items)
        return out
