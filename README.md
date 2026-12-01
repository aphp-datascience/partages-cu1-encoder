# PARTAGES-CU1: encoder for the pseudonymization of French clinical reports

Given a French clinical report, this model finds the **identifying entities** it contains (names,
dates, addresses, phone numbers, identifiers…) and gives a **role** to every person, location and
contact detail: does it refer to the **patient**, to a **carer** (healthcare staff), to the
**hospital** or to **someone else**? It was developed in the PARTAGES project (use case 1,
pseudonymization). The model is released on the Hugging Face Hub:
**[`PARTAGES-CU1/CU1-EDS-Pseudo-Cascade-Roles`](https://huggingface.co/PARTAGES-CU1/CU1-EDS-Pseudo-Cascade-Roles)**.

This repository holds the scripts to **run** the model, **evaluate** it on your own annotated
reports, and **fine-tune** it on them.

**In short**

- **For:** detecting identifying entities and their role, to help pseudonymize clinical reports.
  **Not for:** releasing pseudonymized documents without human review (no detection is exhaustive).
- **Two stages:** an [edsnlp](https://github.com/aphp/edsnlp) NER model finds the entities, then a
  classifier gives a role to each person, location and contact detail.
- **Runs locally:** no text leaves your infrastructure. The model was trained without any real
  patient data.
- **Light:** 0.9 GB of weights; runs on GPU (0.1 to 0.7 s per report) or CPU (about 2 s per
  hospitalization report), with the same results.
- **Can be fine-tuned on your own annotated reports** with `scripts/finetune.py` (one GPU
  recommended, CPU possible for small datasets).

## Quick start

| Step | What you do | Section |
|---|---|---|
| 1 | Request access to the model, install the repository | [Installation](#1-installation) |
| 2 | Export your annotated reports from INCEpTION (UIMA CAS JSON) and check them | [Input data](#2-input-data) |
| 3 | Run the released model on held-out annotated reports: your baseline | [Running and evaluating](#3-running-and-evaluating-the-model) |
| 4 | Fine-tune it on your other annotated reports | [Fine-tuning](#4-fine-tuning-on-your-reports) |
| 5 | Compare before / after on the same held-out reports, then use the better model | [Running and evaluating](#3-running-and-evaluating-the-model) |

```bash
python -m scripts.check_data --data my_annotations/
python -m scripts.evaluate   --data my_test_set/ --output outputs/eval_released.json
python -m scripts.finetune   --train my_annotations/ --output models/my-model
python -m scripts.evaluate   --data my_test_set/ --model models/my-model --output outputs/eval_finetuned.json
```

## 1. Installation

**Hardware.** The model is small: two BERT-base-sized encoders (113 M parameters for the NER
model, 111 M for the role classifier, 0.9 GB of weights in all).

- **Inference only** (`predict.py`, `evaluate.py`): no GPU needed. Any recent NVIDIA GPU is
  enough, and a CPU also works (slower, same results).
  Measured on one A100: 0.1 to 0.7 s per report depending on its length. Measured on CPU
  (8 cores): about 2 s per hospitalization report of about 600 words.
- **Fine-tuning:** one GPU is recommended; our reference training used one A100. The two models
  are small, so a GPU with 16 GB is plenty; with less memory, lower `ner.batch_tokens` and
  `roles.batch_size` (see [Changing the fine-tuning settings](#changing-the-fine-tuning-settings)).
  A CPU works for small datasets and few steps.

**Software.** Python 3.12 and [uv](https://docs.astral.sh/uv/). The versions are those of the CU1
evaluation image (edsnlp 0.22, transformers 5.12, torch 2.10), pinned in `uv.lock`. Pick the
PyTorch build that matches your GPU driver (`nvidia-smi`, top right "CUDA Version": take the
highest `cuXXX` not above it; `cpu` without GPU), then activate the environment:

```bash
git clone https://github.com/aphp-datascience/partages-cu1-encoder.git
cd partages-cu1-encoder
uv sync --extra cu128    # or cu126, cpu
source .venv/bin/activate
```

The commands below use `python` from this activated environment. Do not use `uv run` without
the same `--extra`: uv would reinstall the default PyTorch build.

**Model.** The Hub repository is private for now: ask the CU1 team for access, then log in and
download it once (0.9 GB):

```bash
hf auth login
hf download PARTAGES-CU1/CU1-EDS-Pseudo-Cascade-Roles \
    --local-dir models/CU1-EDS-Pseudo-Cascade-Roles
```

`models/CU1-EDS-Pseudo-Cascade-Roles` is the default `--model` of every script; if it is missing
and you are logged in, the scripts download it there themselves. On a server without internet
access, download on another machine and copy the folder over. It holds two sub-folders: `ner/`
(edsnlp pipeline) and `role_clf/` (role classifier). All commands below are run from the
repository root.

**Try it on the examples.** `examples/` holds four invented reports (every name, place and
number is fictitious), in the three input formats. Run the whole workflow on them to check the
installation before using your own data (a few minutes on CPU):

```bash
python -m scripts.check_data --data examples/cas/
python -m scripts.predict    --data examples/txt/ --output outputs/predictions.jsonl
python -m scripts.evaluate   --data examples/cas/
python -m scripts.finetune   --train examples/reports.jsonl --dev examples/cas/ \
    --output outputs/test_model --ner-steps 2 --ner-validations 1 --role-epochs 1
```

Four reports are far too few for a real fine-tuning: this only checks that everything runs.

## 2. Input data

The scripts read three formats:

| Format | Use | Content |
|---|---|---|
| Folder of **UIMA CAS JSON** files | evaluate, fine-tune (and predict) | one file per report, as exported by INCEpTION; the **same format as the CU1 evaluation references** |
| Folder of **`.txt`** files | predict | one report per file, UTF-8 |
| **JSONL** file | all | one report per line, see below |

**CAS JSON.** The text is the `sofaString`. Each entity is an annotation of type
`webanno.custom.EntiteAnonymisation` with:

- `begin`, `end`: character offsets in the text;
- `Categorie`: one of the 16 entity types below;
- `RolePER`, `RoleLOC` or `RoleNUM`: the role, for persons, locations and contact details.

**JSONL**, one report per line (`sublabel` is accepted instead of `role`); see
`examples/reports.jsonl` and, for the CAS format, `examples/cas/`:

```json
{"id": "CU1_0001", "text": "Monsieur Jean DUPONT, né le 03/06/1958…", "entities": [
  {"start": 9, "end": 13, "label": "FIRST_NAME", "role": "Patient"},
  {"start": 14, "end": 20, "label": "LAST_NAME", "role": "Patient"},
  {"start": 28, "end": 38, "label": "PATIENT_BIRTHDATE"}]}
```

**Entity types and roles**

| Group | Entity types | Role (field) |
|---|---|---|
| Persons | `FIRST_NAME`, `LAST_NAME` | `Patient`, `Carer`, `Other` (`RolePER`) |
| Locations | `ADDRESS`, `CITY`, `COUNTRY`, `ZIPCODE` | `Patient`, `Hospital`, `Other` (`RoleLOC`) |
| Contact details | `PHONE_NUMBER`, `EMAIL_ADDRESS` | `Patient`, `Carer`, `Hospital`, `Other` (`RoleNUM`) |
| Dates | `PATIENT_BIRTHDATE`, `IDENTIFYING_DATE`, `UNIDENTIFYING_DATE` | — |
| Patient attributes | `PATIENT_SOCIAL_IDENTITY`, `PATIENT_NATIONALITY`, `FAMILY_STATUS` | — |
| Other identifiers | `IDENTIFYING_CODE`, `URL` | — |

`Carer` covers healthcare staff. A phone number, address or e-mail attached to a structure
(switchboard, secretariat, fax, department, home hospitalisation unit, letterhead) is `Hospital`;
a carer's personal number is `Carer`. Clock times are never annotated; dates of laws, guidelines
or protocols are `UNIDENTIFYING_DATE`.

**Check your data** before anything else (counts only, no text is printed):

```bash
python -m scripts.check_data --data my_annotations/
```

It reports the number of reports, words, entities per type and roles, and the entities it had
to drop (unknown type, offsets outside the text, duplicates, role not allowed for the type).

## 3. Running and evaluating the model

**Predict:**

```bash
python -m scripts.predict --data my_reports/ --output outputs/predictions.jsonl --cas-dir outputs/cas/
```

`predictions.jsonl` has one line per report: `{"id", "entities": [{start, end, label, text,
role}]}`. With `--cas-dir`, one CAS JSON file per report is also written, to review the
predictions in INCEpTION. Add `--device cpu` to force the CPU, `--model` to use another model.

**Evaluate** on annotated reports:

```bash
python -m scripts.evaluate --data my_test_set/ --output outputs/eval.json
# another model, e.g. after fine-tuning
python -m scripts.evaluate --data my_test_set/ --model models/my-model --output outputs/eval_finetuned.json
# or score an existing prediction file
python -m scripts.evaluate --predictions outputs/predictions.jsonl --data my_test_set/
```

Metrics, micro-averaged over all entities:

- **entity F1**: the entity is found with the right type;
- **joint F1**: the entity is found with the right type and, for persons, locations and contact
  details, the right role;
- **role F1, end to end**: among role-bearing entities, found with the right role;
- **role accuracy on matched entities**: among role-bearing gold entities that were found, share
  with the right role; **on all gold entities**: same, a missed entity counting as wrong.

Each metric is given twice: with **strict** matching (same offsets) and with **overlap** matching
(character Dice >= 0.8, as in the CU1 Codabench scoring). Per-type scores and the most frequent
role confusions are printed too. Only aggregated metrics are written.

## 4. Fine-tuning on your reports

```bash
python -m scripts.check_data --data my_annotations/
python -m scripts.finetune --train my_annotations/ --output models/my-model
```

What it does:

1. splits your annotated reports into train and dev (15 % for dev by default; or pass your own
   dev set with `--dev`);
2. measures the starting model on dev;
3. **stage 1, NER**: continues training the edsnlp pipeline on your reports;
4. **stage 2, roles**: continues training the role classifier on the entities of your reports
   that have a role;
5. measures the new model on dev and prints both results side by side.

Each stage keeps its best checkpoint on dev, and **keeps the starting weights when training does
not improve them**: on your dev set, the fine-tuned model is never worse than the starting one.
`models/my-model` has the same layout as the downloaded model, so it works with
`scripts/predict.py` and `scripts/evaluate.py`, and can be fine-tuned again. A summary (data
counts, settings, dev metrics before and after, no text) is written to
`models/my-model/finetune_report.json`.

**Evaluate on a separate test set.** The dev set chooses the checkpoints, so its scores are
slightly optimistic. Keep reports that are used neither for training nor for dev, and compare the
starting and fine-tuned models on them with `scripts/evaluate.py`.

**How much data?** A few dozen annotated reports already adapt the model to your document
formats (letterheads, signature blocks, contact details); a few hundred are better. Annotate with
the CU1 annotation guide: same entity types and same conventions as above.

**Hardware and time.** One GPU is recommended. Measured on one A100 during our own training:
stage 1 took about 18 minutes for 600 steps (the duration depends on the number of steps, not on
the number of reports); stage 2 took about 4 ms per entity and per epoch, i.e. under a minute for
a few thousand entities. On CPU, use few reports and few steps (e.g. `--ner-steps 200`).

### Changing the fine-tuning settings

The settings are in [`configs/finetune.yml`](configs/finetune.yml). Edit it, or copy it and pass
the copy with `--config configs/my_settings.yml`. Any setting can also be overridden on the
command line, with dashes instead of underscores (e.g. `--ner-steps 300`, `--stages roles`). The
settings actually used are printed at the start and saved in `finetune_report.json`.

| Setting (`--option`) | Default | Meaning |
|---|---|---|
| `dev_ratio` | 0.15 | share of `--train` held out as dev when `--dev` is not given |
| `seed` | 42 | train/dev split and shuffling |
| `stages` | `[ner, roles]` | train only one stage, e.g. `[roles]` |
| `device` | auto | `cuda` or `cpu` (default: GPU if available) |
| `ner.steps` (`--ner-steps`) | 600 | training steps of stage 1 |
| `ner.validations` | 6 | dev evaluations during stage 1 (the best one is kept) |
| `ner.batch_tokens` | 4096 | batch size of stage 1, in tokens; lower it if the GPU runs out of memory |
| `ner.lr` / `ner.head_lr` | 5e-5 / 3e-4 | learning rates of the transformer / CRF head |
| `roles.epochs` (`--role-epochs`) | 3 | epochs of stage 2 (the best one is kept) |
| `roles.batch_size` | 16 | batch size of stage 2; lower it if the GPU runs out of memory |
| `roles.lr` | 2e-5 | learning rate of stage 2 |

The paths are always given on the command line: `--model` (default
`models/CU1-EDS-Pseudo-Cascade-Roles`), `--train`, `--dev` (optional) and `--output`.

## Model and training

### Architecture

| Stage | Folder | Model | Output |
|---|---|---|---|
| 1. Entity detection | `ner/` | edsnlp `eds.ner_crf` (CRF over a CamemBERT encoder), initialised from [`AP-HP/eds-pseudo-public`](https://huggingface.co/AP-HP/eds-pseudo-public) | 16 entity types |
| 2. Role classification | `role_clf/` | [`almanach/camembertav2-base`](https://huggingface.co/almanach/camembertav2-base) sequence classifier | one role per person, location and contact detail |

The NER model reads the report in windows of 510 tokens (stride 256); line breaks are kept as
tokens. For each detected person, location or contact detail, the role classifier reads:

```
<TYPE> | <zone> | <300 characters before> [[ <entity> ]] <150 characters after>
```

where `zone` is the position in the report (`début`, first 15 %; `milieu`; `fin`, last 15 %) and
line breaks are shown as ` ⏎ `, so that letterheads and signature blocks stay visible. The
output is restricted to the roles allowed for the entity's group.

### Training data

No real patient data was used for training.

| Training data | Reports | Entities | Entities with a role |
|---|---:|---:|---:|
| [PARHAF](https://huggingface.co/datasets/HealthDataHub/PARHAF-pseudo-annotated) train: reports of fictitious patients written by physicians, annotated by hand | 408 | 5,514 | 2,036 |
| Synthetic full reports (PARHAF style), generated by an LLM, then annotated and audited | 96 | 2,374 | 1,104 |
| Synthetic short excerpts (headers, signatures, identity and contact blocks, eds-pseudo template style), generated by an LLM, then annotated and audited | 8,295 | 68,063 | 48,928 |
| Hard cases generated from templates (rare formats, letterheads, structure phone numbers, home hospitalisation, carers' phone numbers), repeated 3 times | 624 | 1,566 | 1,074 |
| **Total** (hard cases counted 3 times) | **10,671** | **80,649** | **55,290** |

The PARHAF dev set (101 reports) is not used for training; it selects the checkpoints.

### Training parameters

- **Stage 1:** fine-tuning of `eds-pseudo-public`, 600 steps, batches of 4,096 tokens, AdamW
  (transformer 5e-5, CRF head 3e-4, 10 % warmup); best checkpoint on PARHAF dev.
- **Stage 2:** fine-tuning of `camembertav2-base`, 2 epochs, batch 32, AdamW 3e-5 (10 % warmup,
  then linear decay), bf16, inputs of at most 384 tokens; best checkpoint on PARHAF dev.

The defaults of `configs/finetune.yml` are those of stage 1. For stage 2 they are a little gentler
(3 epochs, batch 16, learning rate 2e-5), because the classifier is already trained and hospital
datasets are much smaller than ours.

## Results (before any fine-tuning on real hospital data)

Micro-averaged scores with **strict** matching (same offsets and type), measured with the
delivered model. With overlap matching (Dice >= 0.8, as in the Codabench scoring), the entity F1
on PARHAF dev is 0.912.

| Test set | Entity F1 (P / R) | Joint F1 | Role F1 (end to end) |
|---|---|---:|---:|
| PARHAF dev: 101 fictitious reports, 1,374 entities, 16 types | 0.892 (0.895 / 0.889) | 0.890 | 0.970 |
| AP-HP internal test set: 150 real reports, 3,995 entities, 15 types | 0.893 (0.898 / 0.888) | 0.787 | 0.709 |

- **PARHAF dev** was not used for training, but it was used to select the checkpoints, so its
  scores are slightly optimistic. It contains few contact details and almost no `Hospital` role.
- The **AP-HP internal test set** was never used for any choice. Its reports are real (AP-HP
  clinical data warehouse); only aggregated metrics leave the secure environment. It has no
  `FAMILY_STATUS` annotation, hence 15 types.
- Entity detection is about as good on real reports as on PARHAF, but **roles are much harder on
  real reports** (end-to-end role F1 0.71 against 0.97): letterheads, home hospitalisation blocks
  and department phone numbers vary from one hospital to another. This is what fine-tuning on
  your own reports should improve first.

## Limitations

- **Not exhaustive:** a missed entity stays in clear text. Review the output before sharing data.
- **Entity types not covered:** names of hospitals or departments, ages, clock times, room
  numbers, identifiers that are not hospital codes.
- **Roles depend on writing conventions** (letterheads, signature blocks, department contact
  details), which vary between hospitals.
- **Trained on fictitious or synthetic texts:** expect a domain gap on real reports, especially
  for formats that are rare in the training data. Contact details (addresses, zip codes, e-mails)
  were learnt almost only from synthetic texts.
- **Plain French text only:** PDFs, images or scanned documents must be converted to text first.

## Repository layout

```
src/
  schema.py        entity types, role groups and allowed roles
  data.py          reading CAS JSON / .txt / JSONL, writing JSONL and CAS JSON
  model.py         loading the two stages, prediction
  metrics.py       strict and overlap matching, entity / joint / role metrics
  train.py         training of the two stages (used by scripts/finetune.py)
configs/
  finetune.yml     fine-tuning settings
examples/          four invented reports: cas/ (CAS JSON), txt/, reports.jsonl
scripts/
  check_data.py    counts and warnings on your data
  predict.py       predictions as JSONL (and CAS JSON)
  evaluate.py      metrics on annotated reports
  finetune.py      fine-tuning of both stages on your reports
pyproject.toml, uv.lock   pinned environment
```

`models/`, `data/` and `outputs/` are ignored by git: patient data and models never go into the
repository.

## License

Code under the Apache-2.0 license (see `LICENSE`). The model weights are distributed separately on
the Hugging Face Hub, with the licenses of their base models (`AP-HP/eds-pseudo-public`,
`almanach/camembertav2-base`).
