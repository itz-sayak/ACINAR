<script>
window.MathJax = {
  tex: {
    inlineMath: [['$', '$'], ['\\(', '\\)']],
    displayMath: [['$$', '$$'], ['\\[', '\\]']],
    processEscapes: true
  },
  options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] },
  svg: { fontCache: 'global' }
};
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js" async></script>

<h1 align="center">ACINAR</h1>
<p align="center">
  <b>Attention-Conditioned Instance Aggregation for Narrative Reporting</b><br>
  <sub>Task 1 · Gated ABMIL → Qwen3-0.6B · prostate biopsy report generation</sub>
</p>

<p align="center">
  <img alt="aggregator" src="https://img.shields.io/badge/aggregator-Gated%20ABMIL-2f6f9f">
  <img alt="decoder" src="https://img.shields.io/badge/decoder-Qwen3--0.6B%20%2B%20LoRA-5a4fcf">
  <img alt="features" src="https://img.shields.io/badge/features-CONCH%20512--D%20frozen-3f8f5f">
  <img alt="cohort" src="https://img.shields.io/badge/cohort-124%20train%20%2F%2024%20val-9f6f2f">
  <img alt="selftest" src="https://img.shields.io/badge/self--test-10%2F10%20passing-2f8f4f">
  <img alt="name" src="https://img.shields.io/badge/ACINAR-v0.1-1f6f6f">
</p>

**ACINAR** pools frozen CONCH patch embeddings with a Gated ABMIL aggregator into a single slide
representation, projects it into Qwen3-0.6B's hidden space, and decodes a pathology report — trained
jointly against language, regression and classification supervision.

> The name is the acronym, and also the first clinical word in nearly every report in this corpus:
> *"Prostate, biopsy;  **Acinar** adenocarcinoma, Gleason's score 7 (3+4)…"*

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LM}} + \lambda_{\text{reg}}\,\mathcal{L}_{\text{reg}} + \lambda_{\text{grade-cls}}\,\mathcal{L}_{\text{grade-cls}}$$

| Deliverable | Location |
|---|---|
| Method, findings and results | this document |
| Implementation | [`src/`](src/) — 6 self-contained modules |
| Verification harness | [`selftest.py`](selftest.py) — 10 contract checks |
| Usage guide | [`README.md`](README.md) |

---

## 1. The problem, and what the data actually allows

Generate a slide-level prostate pathology report from pre-extracted CONCH patch features. Scored by
$(\text{BLEU-4} + \text{ROUGE-L}) / 2$ against a 2,342-sample private test set.

Before designing anything I measured what is actually on disk. Four facts constrain every decision
that follows.

| Observation | Value | Consequence |
|---|---|---|
| Labeled cohort | **124 train + 24 val**, zero id overlap | capacity control matters more than architecture depth |
| Feature dimension | **512-D**, not the 1024 quoted in the challenge brief | anything sized off the brief fails at the first matmul |
| CSV widths | 512 **or** 514 (`x_coordinate,y_coordinate` prefix), mixed *per file* | coordinate columns must be stripped **by name**, never by index |
| Bag size | 25 – 648 patches (train), up to ~1,860 (test) | padding into a batch wastes most of the compute → batch size 1 + accumulation |
| Report space | only **60 distinct strings** across 124 slides | the output space is nearly a finite template set |

Two of these change the method as written. The 512-D correction propagates through every dimension
in the architecture. The 60-distinct-reports statistic is the single most exploitable property of
this task, and it drives the decoding strategy in §5.4.

### 1.1 What the labels contain

Clinical targets are parsed out of the report text itself — there is no separate label file:

| Field | Pattern | Range (train) | Grade-0 rows |
|---|---|---|---|
| grade group | `grade group (\d)` | 0–5 | 38 → `No tumor present` |
| Gleason score | `Gleason's score (\d+)` | 0, 6–10 | 38 |
| tumour volume | `tumor volume: (\d+)%` | 0–100 | 38 |

Parsing succeeds on **124/124** training reports with zero failures, and every grade-0 row is
verified to be exactly a `No tumor present` report — asserted in the test suite, not assumed.

> A "no tumour" slide yields $(0, 0, 0)$. These are **genuine clinical zeros, not missing values**,
> so they participate in the regression like any other row. That is what gives the model its
> strongest negative signal.

---

## 2. Architecture

### 2.1 Pipeline

```mermaid
flowchart TD
    X["CONCH patches<br/>X ∈ ℝ<sup>N×512</sup>, N = 25…1860<br/><i>frozen</i>"] --> A["<b>Gated ABMIL</b><br/>262,913 params"]
    A --> H["h_agg ∈ ℝ<sup>K×512</sup><br/><i>K = 1</i>"]
    H --> C["<b>Clinical heads</b><br/>134,665 params"]
    H --> P["<b>Projector</b> 512→512→1024<br/>790,016 params"]
    P --> Q["<b>Qwen3-0.6B</b><br/>28 layers · hidden 1024 · GQA 16/8<br/><i>base frozen</i> + LoRA 5,046,272"]
    Q --> R["pathology report"]

    R --> L1["ℒ_LM"]
    C --> L2["ℒ_reg — Huber × 3"]
    C --> L3["ℒ_grade-cls — CE over 0–5"]
    L1 --> T["<b>ℒ_total</b>"]
    L2 --> T
    L3 --> T

    classDef frozen fill:#eef3f8,stroke:#4a7fb5,stroke-width:2px,color:#1a3550
    classDef train  fill:#f3eefa,stroke:#7a5fc0,stroke-width:2px,color:#2e1a55
    classDef loss   fill:#fdf0ea,stroke:#c07a4a,stroke-width:2px,color:#5a2e12
    class X,Q frozen
    class A,P,C train
    class L1,L2,L3,T loss
```

Trainable budget outside the decoder is **1,187,594** parameters, plus **5,046,272** LoRA parameters
— 0.84 % of the 601 M-parameter decoder. The frozen base contributes zero. All figures are printed
by `train.py` at startup and were read off the running system, not estimated.

### 2.2 The aggregator

Plain attention-based MIL scores one transformed view of each patch. The **gated** variant runs two
pathways and lets their elementwise product drive the scorer:

$$
a_i = \operatorname*{softmax}_{i}\Big( w^{\top}\big(\underbrace{\tanh(V x_i)}_{\text{value}} \odot \underbrace{\sigma(U x_i)}_{\text{gate}}\big)\Big),
\qquad h_{\text{agg}} = \sum_{i=1}^{N} a_i x_i .
$$

The gate can suppress or pass individual value directions rather than scoring a fixed view — useful
when one bag holds several morphologically distinct kinds of evidence. With $h = 256$, $K = 1$ this
is 262,913 parameters, small enough to be honest about capacity on 124 slides.

> **Attention is a ranking signal over instances, not a patch-level label.** A positive slide says
> tumour exists *somewhere* in the bag. Nothing in the code turns $a_i$ into ground truth for patch
> $i$.

$K = 1$ is the default — a single slide-level representation. $K > 1$ (independent gated-attention
heads) is exposed as `--slide-tokens`, an ablation knob rather than part of the architecture.

### 2.3 The objective

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LM}} + \lambda_{\text{reg}}\,\mathcal{L}_{\text{reg}} + \lambda_{\text{grade-cls}}\,\mathcal{L}_{\text{grade-cls}}, \qquad \lambda_{\text{reg}} = \lambda_{\text{grade-cls}} = 1.0$$

| Term | Form | Notes |
|---|---|---|
| $\mathcal{L}_{\text{LM}}$ | teacher-forced next-token CE | prompt and visual span masked with $-100$ |
| $\mathcal{L}_{\text{reg}}$ | $\sum_j \mathrm{Huber}_{\delta=1}(\hat{y}'_j - y'_j)$ | over grade, Gleason, volume — on $z$-scored columns |
| $\mathcal{L}_{\text{grade-cls}}$ | $-\sum_{c=0}^{5} y_c \log p_c$ | six classes, 0 = no tumour |

**Huber rather than MSE.** Volume is coarsely reported (the training split contains 3 %, 5 %, 88 %…).
A squared penalty lets a handful of extreme rows dominate the gradient on a cohort this small; Huber
grows linearly beyond $\delta$ and keeps them in proportion.

**No presence head.** Grade class 0 already means "no tumour", so presence is derived rather than
supervised separately:

$$P(\text{tumour}) = \sum_{g=1}^{5} P(\text{grade}=g) = 1 - P(\text{grade}=0).$$

This is what `ClinicalHeads.tumour_probability` returns, and what the sensitivity/specificity metrics
are computed from. A second presence objective would only duplicate the six-class head.

### 2.4 Normalisation is stated, not hand-waved

Grade $\in[0,5]$, Gleason $\in[0,10]$ and volume $\in[0,100]$ span very different ranges — volume's
raw magnitude is ~20× grade's, so without normalisation it would dominate the combined regression
term. The transform is a per-column $z$-score **fitted on the training split only**:

| Column | $\mu_j$ | $\sigma_j$ |
|---|---:|---:|
| grade | 1.645 | 1.551 |
| Gleason | 4.823 | 3.300 |
| volume | 39.145 | 38.348 |

These statistics are **stored inside the checkpoint**, so predictions invert back to clinical units
and validation error reports as grade points, Gleason points and volume percent rather than as
$z$-scores.

---

## 3. What was built

Six self-contained modules.

| Module | Contents |
|---|---|
| [`src/data.py`](src/data.py) | `load_bag` (csv/npz/npy/pt), `index_embeddings`, `parse_targets`, `ColumnNormalizer`, `SlideDataset` |
| [`src/model.py`](src/model.py) | `GatedABMIL`, `ABMIL`, `MeanPool`, `VisualProjector`, `ClinicalHeads`, `ReportVLM` |
| [`src/losses.py`](src/losses.py) | `regression_loss`, `grade_classification_loss`, `total_loss` |
| [`src/metrics.py`](src/metrics.py) | competition score + grade macro-F1, confusion, MAE/RMSE, presence sens/spec |
| [`src/train.py`](src/train.py) | joint trainer; every ablation reachable from the CLI |
| [`src/infer.py`](src/infer.py) | resumable batched inference → `predictions.json` |
| [`selftest.py`](selftest.py) | 10 contract checks; CUDA when present, `--cpu` to force |

### 3.1 Design choices that earn their place

| # | Choice | Why |
|---|---|---|
| 1 | Normalisation statistics persisted in the checkpoint | the transform is recoverable from the artefact, so clinical error is always reportable in real units |
| 2 | Chat-template prompt construction | Qwen3's template differs from Qwen2.5's around thinking tags; hard-coded control tokens would silently mis-frame the prompt |
| 3 | `mean` / `abmil` aggregators alongside `gated_abmil` | the aggregator ablation is unrunnable without them |
| 4 | Instance dropout + feature dropout | the cheapest regularisers available at 124 slides — they perturb the bag, not the frozen features |
| 5 | Clinical metrics beside the text score | grade macro-F1 and volume MAE cannot be gamed the way BLEU can |
| 6 | Offline self-test | validates every contract without a download, a GPU, or a training cycle |
| 7 | Optional template snapping | exploits the 60-distinct-reports property, opt-in so the headline number stays generative |

### 3.2 The input side makes no assumptions

The input JSON decides the output rows, their order and their count. Nothing about the evaluation set
is hard-coded — not the row count, not the ids, not the prompt, not the feature format — because the
blind set is handed over as data, not as a contract.

| Situation | Behaviour |
|---|---|
| Any number of rows, any ids, any order | output mirrors the input exactly |
| Row carries `sample_id`, or only `id`, with or without `.tiff` | resolved either way |
| Row has no `question` field | default prompt, or `--question` to override every row |
| Rows carry different questions | grouped by question, batched within each group |
| Row's embedding is absent from the folder | falls back to the majority training report; the run continues |
| Features are `.csv`, `.npz`, `.npy`, `.pt`/`.pth` | dispatched on suffix |
| Feature file is 514-wide (coordinate prefix) | coordinates stripped; any other width raises rather than guesses |
| Folder holds lock files or stray non-embedding files | excluded by suffix filter |
| One feature file is corrupt | that row falls back; the run continues |

The resolution summary prints **before** the model loads, so a mismatch is visible in seconds rather
than at the end of a long run:

```
[rows] 2394 to predict | 2390 embeddings indexed under ...Test_Embeddings
       | 2390 resolved, 4 will use the fallback report
```

That 2394-vs-2390 gap is real and handled: four test rows have no feature file, and the folder also
contains an editor lock file that the suffix filter excludes.

### 3.3 Decisions worth flagging

**Single-stage training.** One aggregator means there is nothing to sequence: the aggregator,
projector, clinical heads and LoRA adapters are optimised together against the combined objective,
with separate learning rates for the heads ($10^{-4}$) and the adapters ($2\times10^{-4}$).

**Batch size 1 at inference, deliberately.** Larger batches change cuBLAS GEMM selection, which
perturbs logits enough to flip a near-tie tumour-volume digit. Batch size 1 is the setting whose
validation score reproduces run to run. The flag exists; the default should not be changed casually.

**Bag-level batching, not patch-level.** Bags span 25–648 patches. Gradient accumulation over
single slides costs nothing and avoids padding roughly 95 % of a batch tensor with zeros.

---

## 4. Verification

Every check below was executed against the running system.

### 4.1 Offline self-test — 10/10

`python selftest.py` builds a 2-layer Qwen3 (hidden 64) and a byte-level tokenizer, so it needs
no network and no download, and completes in about ten seconds. It runs on **CUDA when available, in
the same bf16-decoder / fp32-head split that training uses** — so the dtype boundary where visual
embeddings are spliced into the decoder is covered rather than skipped. `--cpu` forces the CPU path,
and both are expected to pass.

| Check | Result |
|---|---|
| `parse_targets` on every real training report | 124 parsed, 38 no-tumour, 0 failures |
| `ColumnNormalizer` fit / transform / inverse | round-trip error `0.00e+00`, survives `state_dict` reload |
| Aggregator shape contract, all 3 types, $K \in \{1,4\}$ | tokens `[K,512]`, attention rows sum to 1, $N{=}1$ bag safe |
| Clinical heads + tumour probability | reg `[3]`, logits `[6]`, $P \in [0,1]$ |
| Loss terms finite; $\lambda$ gating | A3 composes; **A0 reduces to $\mathcal{L}_{LM}$ exactly**; B0 keeps only the grade column |
| Metrics | perfect copy scores exactly 1.0; volume MAE recovers 5.0 % |
| Full forward / backward | gradients on **20/20** head tensors, **none** on the frozen decoder |
| Greedy generate, single + batched | 1 slide → `str`, 2 slides → 2 `str` |
| Multi-format loading + row resolution | `.csv` / `.npz` / `.npy` / `.pt` all → `[N,512]`; 514-wide stripped |
| Checkpoint round-trip | aggregator output reproduced **bit-for-bit** |

The gradient check is the one that matters most: it proves the frozen-base/LoRA-only property rather
than asserting it.

### 4.2 Real data

```
[train] 124 slides | patches min 25 max 648 mean 120.5
  grade  : {0: 38, 1: 32, 2: 17, 3: 16, 4: 15, 5: 6}
  gleason: {0: 38, 6: 32, 7: 33, 8: 15, 9: 5, 10: 1}
  unique reports: 60
[val]    24 slides | patches min 42 max 226 mean 120.2
```

Metric floors: the majority-report baseline scores **0.2924** on val; perfect copy scores **1.0**.
Those two numbers bracket every result the system can produce.

### 4.3 Real decoder, end to end

Qwen3-0.6B loaded, adapted and generating:

```
[model] Qwen/Qwen3-0.6B hidden=1024 | K=1 | GatedABMIL 262,913 + projector 790,016
        + clinical 134,665 = 1,187,594 trainable (excluding LoRA)
[lora]  r=8 alpha=16 dropout=0.05 targets=q,k,v,o,gate,up,down_proj
        trainable 5,046,272 || all 601,096,192 || 0.8395 %
[loss]  L_LM + 1.0*L_reg(grade,gleason,volume) + 1.0*L_grade_cls  (Huber delta=1.0)
```

All three loss terms decrease under optimisation. Checkpoints, the LoRA adapter, `config.json` and
validation metrics are all written, and inference emits the exact competition schema
`[{"id", "generated_report"}]`.

### 4.4 Ablation paths

Every row of the ablation matrix was exercised:

| Flag | Logged objective |
|---|---|
| `--lambda-reg 0 --lambda-cls 0` (A0) | `lm=3.8149 total=3.8149` — collapses to $\mathcal{L}_{LM}$ |
| `--reg-targets grade` (B0) | `reg=0.0076 reg_grade=0.0076` — only the grade column |
| `--agg mean` (D0) | runs |
| `--agg abmil` (D1) | runs |
| `--slide-tokens 4` | runs |

Each is a one-flag change, so the ablation programme in §6 requires no code edits.

---

## 5. Findings

### 5.1 The challenge brief's feature dimension is wrong

The challenge brief states CONCH features are 1024-dimensional. They are **512**. Anything sized off the brief
rather than off the data fails at the first matmul.

### 5.2 Coordinate columns are mixed per-file

Some feature CSVs carry a leading `x_coordinate,y_coordinate` pair and some do not, and the mix is
**per file, not per folder**. Stripping the first two columns positionally would silently corrupt two
feature dimensions on roughly half the corpus without raising an error. Stripping by name is the only
safe form, and the loader asserts the resulting width is exactly 512.

### 5.3 Grade is supervised twice, and that needs justifying

Grade enters as both a continuous regression column and a six-way class. These give genuinely
different signals — regression respects ordinality (confusing grade 4 with 5 costs less than 4 with
1), classification optimises a decision boundary. But they are not obviously complementary, and the
class distribution is steep: $n{=}6$ at grade 5, a single Gleason-10 case. Ablation C tests exactly
this, and the pairing should not be credited until it has been measured.

### 5.4 The output space is nearly finite, which cuts both ways

60 distinct reports across 124 slides means a nearest-template projection guarantees well-formed
output. It also means **BLEU/ROUGE can be moved without any vision signal** — the majority-report
baseline alone reaches 0.2924. This is why:

- template snapping is **off by default** and must be declared when used;
- the decisive comparison is against the majority baseline, not against zero;
- clinical metrics (grade macro-F1, volume MAE) are tracked alongside the text score, because they
  cannot be gamed the same way.

### 5.5 Scope boundaries

Three things this system deliberately does **not** contain, so that nothing is claimed for it that it
does not do:

| Component | Status |
|---|---|
| Standalone presence BCE ($\mathcal{L}_p$) | not included — grade class 0 carries the presence signal |
| Top-$k$ worst-region branch | not included — a plausible extension, not part of the model |
| Posterior shrinkage / candidate-decoding layer | not included — the only optional post-processing is template snapping |

---

## 6. Running it

```bash
pip install -r requirements.txt
```

Steps 1–3 need no network and no download:

```bash
python selftest.py           # 10 contract checks, ~10 s (CUDA if present)
python -m src.data --check   # parses 124 + 24 slides, prints distributions
python -m src.metrics        # majority floor + perfect-copy == 1.0
```

Training and inference:

```bash
# the primary configuration
python -m src.train --out runs/primary --epochs 150

# submission
python -m src.infer --ckpt runs/primary/best.pt --split test --out predictions.json

# any other input file / embedding folder
python -m src.infer --ckpt runs/primary/best.pt --input <rows.json> --emb-dir <folder> --out predictions.json
```

Any causal LM works as a stand-in — the projector reads `hidden_size` from the model config, so
`--model Qwen/Qwen2.5-0.5B-Instruct` exercises the identical path at hidden size 896.

A run writes `best.pt`, `last.pt`, `lora/`, `config.json`, `val_scores.json` and per-epoch
checkpoints. The checkpoint carries the aggregator, projector, clinical heads, **the fitted
normalisation statistics** and the full config — so a run is reproducible from its own artefacts
rather than from remembered flags.

### 6.1 The ablation programme

| Group | Question | Commands |
|---|---|---|
| **A0–A3** | does clinical supervision help at all? | `--lambda-reg {0,1} --lambda-cls {0,1}` |
| **B0–B2** | does volume add beyond grade and Gleason? | `--reg-targets grade \| grade,gleason \| grade,gleason,volume` |
| **C0–C2** | are the two grade signals complementary? | `--reg-targets grade --lambda-cls {0,1}` |
| **D0–D2** | does gating earn its complexity here? | `--agg mean \| abmil \| gated_abmil` |
| seeds | how much of any gap is variance? | `--seed 42 \| 43 \| 44` |

**A0 vs A3 at three seeds each** is the highest-value comparison: it answers the central research
question — *does clinically structured supervision improve held-out report quality under a small
labeled-data regime?* — in six runs of a 1.2 M-parameter head plus a 5 M LoRA over 124 slides.
Everything else refines the answer. Report it against the majority-report baseline of **0.2924**,
not against zero.

---

## 7. Limitations

**The cohort is small enough that variance dominates.** 124 training and 24 validation slides, with
6 grade-5 examples and one Gleason-10 case. A single validation fold cannot separate close
configurations. Multi-seed evaluation is a requirement, not a nicety, and per-seed spread should be
reported alongside any mean.

**Attention is not an explanation.** The aggregator produces an attention map, and it is tempting to
present it as evidence localisation. Attribution faithfulness requires separate evaluation. The code
exposes attention; the method makes no claim that it is an explanation.

**The tumour-volume digit is numerically fragile.** The batch-size-1 constraint exists because a
GEMM-selection change was enough to flip it. That fragility is a property of the task's near-tie
outputs, and the current design contains it rather than removing it.

**Sparse target combinations are unsupported by the data.** A combination such as grade 5 with
Gleason 10 and volume ≈ 30 % is backed by almost no examples, so the model can learn a narrow
association rather than a robust morphology-to-clinical relationship. Metrics stratified by tumour
presence and severity are the safeguard.

**BLEU and ROUGE reward template match, not clinical correctness.** A report can score well while
carrying the wrong Gleason score. Parsing the clinical fields back out of generated text and scoring
them against the targets is the check that catches this, and it is why the clinical metrics exist.
