<h1 align="center">ACINAR</h1>
<p align="center">
  <b>Attention-Conditioned Instance Aggregation for Narrative Reporting</b><br>
  <sub>Task 1 · Gated ABMIL → Qwen3-0.6B · prostate biopsy report generation</sub>
</p>

```
frozen CONCH patches [N,512] → Gated ABMIL → h_agg [K,512] ┬→ clinical heads (regression + grade 0–5)
                                                           └→ projection [K,1024] → Qwen3-0.6B + LoRA → report
```

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LM}} + \lambda_{\text{reg}}\,\mathcal{L}_{\text{reg}} + \lambda_{\text{cls}}\,\mathcal{L}_{\text{grade-cls}}$$

---

## Layout

| File | Contents |
|---|---|
| `src/data.py` | multi-format bag loading, clinical-target parsing, `ColumnNormalizer`, `SlideDataset` |
| `src/model.py` | `GatedABMIL` / `ABMIL` / `MeanPool`, `VisualProjector`, `ClinicalHeads`, `ReportVLM` |
| `src/losses.py` | the three-term objective |
| `src/metrics.py` | BLEU-4 + ROUGE-L (competition score) and clinical metrics |
| `src/train.py` | joint trainer; every ablation reachable from the CLI |
| `src/infer.py` | resumable batched inference → `predictions.json` |
| `selftest.py` | end-to-end contract check; runs on CUDA when present, `--cpu` to force |

---

## Setup

```bash
pip install -r requirements.txt
```

The decoder is downloaded on first use. `bitsandbytes` is needed only for `--load-4bit`;
Qwen3-0.6B in bf16 is ~1.2 GB and fits comfortably on an 8 GB card without it.

---

## Verify the installation

```bash
python selftest.py          # ~10 s; uses CUDA if present (add --cpu to force CPU)
python -m src.data --check  # parses 124 train + 24 val slides, prints distributions
python -m src.metrics       # majority-report floor + perfect-copy == 1.0
```

`selftest.py` exercises aggregation, projection, embed splicing, all three loss terms, backward,
greedy generation, multi-format loading, row resolution and the checkpoint round-trip. It runs on
the device and in the dtype training uses — bf16 decoder with fp32 heads on CUDA — so the dtype
boundary where visual embeddings are spliced into the decoder is actually covered. Exit code 0
means every contract holds.

---

## Train

```bash
# primary configuration (method §26)
python -m src.train --out runs/primary --epochs 150

# quick end-to-end check on real data (~30 s)
python -m src.train --out runs/smoke --smoke 4 --epochs 2 --eval-every 1 --grad-accum 2
```

Useful flags:

| Flag | Default | Purpose |
|---|---|---|
| `--model` | `Qwen/Qwen3-0.6B` | any causal LM; the projector reads `hidden_size` from its config |
| `--agg` | `gated_abmil` | `mean` \| `abmil` \| `gated_abmil` |
| `--slide-tokens` | `1` | $K$; 1 = the single slide representation the method describes |
| `--lambda-reg` / `--lambda-cls` | `1.0` / `1.0` | set to 0 to drop that loss term entirely |
| `--reg-targets` | `grade,gleason,volume` | which regression columns stay active |
| `--load-4bit` | off | NF4 QLoRA instead of bf16 |
| `--split trainval` | `train` | train on all 148 slides, no held-out eval |
| `--device` | `auto` | `cpu` works, slowly |

Each run writes `best.pt`, `last.pt`, `lora/`, `config.json`, `val_scores.json`, `best_preds.json`
and per-epoch checkpoints. The checkpoint carries the aggregator, projector, clinical heads,
**the fitted normalisation statistics**, and the full config — so a run is reproducible from its
own artefacts rather than from remembered flags.

---

## Ablations

Each row of the method's ablation matrix is one command.

```bash
# §20.1  loss ablation
A0: --lambda-reg 0   --lambda-cls 0            # pure report generation
A1: --lambda-reg 1.0 --lambda-cls 0
A2: --lambda-reg 0   --lambda-cls 1.0
A3: --lambda-reg 1.0 --lambda-cls 1.0          # primary

# §20.2  regression components
B0: --reg-targets grade
B1: --reg-targets grade,gleason
B2: --reg-targets grade,gleason,volume

# §20.3  grade dual supervision
C0: --reg-targets grade --lambda-cls 0
C1: --lambda-reg 0 --lambda-cls 1.0
C2: --reg-targets grade --lambda-cls 1.0

# §20.4  aggregator
D0: --agg mean     D1: --agg abmil     D2: --agg gated_abmil

# seeds
--seed 42 / 43 / 44
```

---

## Inference

```bash
python -m src.infer --ckpt runs/primary/best.pt --split test --out runs/primary/predictions.json
```

Writes the competition schema `[{"id": ..., "generated_report": ...}]`, one row per input row, in
input order.

### The input JSON drives everything

The input JSON decides the output rows, their order and their count — 60 rows or 6,000, the code
does not care. For each row the matching embedding is looked up in `--emb-dir`.

| Situation | Behaviour |
|---|---|
| Any number of rows, any ids, any order | output mirrors the input exactly |
| Row carries `sample_id`, or only `id`, with or without `.tiff` | resolved either way |
| Row has no `question` field | default prompt, or `--question` to override every row |
| Rows carry **different** questions | grouped by question, batched within each group |
| Row's embedding is missing from the folder | falls back to the majority training report; the run continues |
| Features are `.csv`, `.npz`, `.npy`, `.pt`/`.pth` | dispatched on suffix |
| Feature file is 514-wide (coordinate prefix) | coordinates stripped; any other width raises rather than guesses |
| Folder holds lock files or other non-embedding files | excluded by suffix filter |
| One feature file is corrupt | that row falls back; the run continues |
| Input is `{"data": [...]}` rather than a bare list | unwrapped |

Point it at any input file and folder:

```bash
python -m src.infer --ckpt runs/primary/best.pt --input <rows.json> --emb-dir <folder> --out predictions.json
```

The resolution summary prints **before** the model loads, so a mismatch shows up in seconds rather
than at the end of a long run:

```
[rows] 2394 to predict | 2390 embeddings indexed under ...Test_Embeddings
       | 2390 resolved, 4 will use the fallback report
```

### Other flags

- `--split val` additionally prints BLEU-4 / ROUGE-L / score against the reference reports.
- `--snap-to-template` projects each generation onto the nearest training report by ROUGE-L.
  **Off by default.** The training cohort holds only 60 distinct reports across 124 slides, so the
  output space is close to a finite template set and snapping guarantees well-formed output — but it
  removes any chance of a genuinely novel phrasing, so the headline number should be reported
  without it.
- `--batch-size` defaults to **1 and should stay there**. Larger batches change cuBLAS GEMM
  selection, which perturbs logits enough to flip a near-tie tumour-volume digit; batch size 1 is
  the setting whose validation score reproduces run to run.
- Progress flushes to `<out>.partial.json` every 50 slides, so a crash on a 2,394-slide run costs
  one batch, not the whole run. Rerun the same command to resume.

## Data expectations

The dataset lives outside the repository. Point at it with the `ACINAR_DATA_ROOT` environment
variable or the `--data-root` flag:

```bash
export ACINAR_DATA_ROOT=/path/to/data     # or:  --data-root /path/to/data
```

Expected layout under that root:

| Split | Features | Labels |
|---|---|---|
| train | `Embedding/*.csv` (124) | `train_cot.json` |
| val | `Val/embeddings/*.csv` (24) | `Val/val_cot.json` |
| test | `Test_Embeddings/*.csv` (2,390) | `test_input.json` (2,394 rows) |

Feature CSVs are **512-dimensional** (`f0..f511`); some carry a leading
`x_coordinate,y_coordinate` pair, which is stripped *by name*, never by index, because the mix is
per-file rather than per-folder. At inference the loader also accepts `.npz`, `.npy` and `.pt`,
where the 514-wide case is stripped positionally (512 and 514 are the only widths accepted; anything
else raises rather than guesses). Bags hold 25–648 patches (train), so slides are processed one at a
time with gradient accumulation instead of being padded into a batch.

Reports contain a literal two-character `\n`, not a newline. Nothing in this codebase unescapes it —
predictions and references are compared as raw strings, exactly as the competition scores them.

Parsed clinical targets and their fitted normalisation (training split):

| Column | Range | mean | std |
|---|---|---|---|
| grade group | 0–5 (0 = no tumour, $n$=38) | 1.645 | 1.551 |
| Gleason score | 0, 6–10 | 4.823 | 3.300 |
| tumour volume % | 0–100 | 39.145 | 38.348 |

The first pass over the CSVs is cached to `cache/{split}_emb.pt`. Delete that directory to
force a re-read.
