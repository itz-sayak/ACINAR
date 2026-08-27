"""ACINAR inference -> competition predictions.json.

Everything needed to rebuild the model lives in the checkpoint (`config`,
aggregator/projector/clinical weights, normaliser stats); the LoRA adapter is
loaded from the run directory next to it.

Resumable: progress flushes to <out>.partial.json, so a crash costs one batch
rather than the whole 2,394-slide run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch

if __package__:
    from .data import DEFAULT_DATA_ROOT, index_embeddings, load_bag, load_records, split_paths
    from .metrics import rouge_l_pair
    from .model import ClinicalHeads, ReportVLM, VisualProjector, build_aggregator
else:  # `python task1/src/infer.py`
    sys.path.insert(0, str(Path(__file__).parent))
    from data import DEFAULT_DATA_ROOT, index_embeddings, load_bag, load_records, split_paths
    from metrics import rouge_l_pair
    from model import ClinicalHeads, ReportVLM, VisualProjector, build_aggregator

DEFAULT_QUESTION = "Generate the pathology report for this histopathology image."


def load_wrapper(ckpt_path: Path, lora_dir: Path | None, device: torch.device, model_override: str | None):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model_name = model_override or cfg["model"]

    tok = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    lm = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)

    lora_dir = lora_dir or ckpt_path.parent / "lora"
    if lora_dir.exists():
        lm = PeftModel.from_pretrained(lm, str(lora_dir), is_trainable=False)
        print(f"[lora] loaded from {lora_dir}")
    else:
        print(f"[lora] WARNING: {lora_dir} not found -- running the base decoder unadapted")
    lm.eval()
    lm.config.use_cache = True

    agg = build_aggregator(cfg["agg"], hidden=cfg["abmil_hidden"], K=cfg["slide_tokens"],
                           dropout=0.0).to(device).float().eval()
    agg.load_state_dict(state["aggregator"])
    proj = VisualProjector(out_dim=lm.config.hidden_size).to(device).float().eval()
    proj.load_state_dict(state["projector"])
    clinical = None
    if state.get("clinical") is not None:
        clinical = ClinicalHeads(K=cfg["slide_tokens"]).to(device).float().eval()
        clinical.load_state_dict(state["clinical"])

    print(f"[ckpt] {ckpt_path.name} epoch {state.get('epoch', '?')} | agg={cfg['agg']} K={cfg['slide_tokens']}")
    return ReportVLM(lm, tok, agg, proj, clinical), cfg


def sample_id_of(row: dict) -> str:
    """Tolerates rows that carry `sample_id`, or only `id`, with or without a suffix."""
    sid = row.get("sample_id")
    if sid:
        return str(sid)
    return Path(str(row["id"])).stem


def build_rows(input_path: Path, question: str | None) -> list[dict]:
    """The rows to predict, straight from the input JSON.

    That file decides the output rows, their order and their count -- 60 rows or
    6,000, it makes no difference here. Per-row fields are normalised so that
    inputs which carry only `id`, or omit `question`, still work.
    """
    rows = json.loads(input_path.read_text(encoding="utf-8"))
    if isinstance(rows, dict):  # tolerate {"data": [...]} wrappers
        rows = next(v for v in rows.values() if isinstance(v, list))
    out = []
    for r in rows:
        r = dict(r)
        if not r.get("id"):  # some inputs carry only sample_id
            r["id"] = f"{r['sample_id']}.tiff"
        r["question"] = question or r.get("question") or DEFAULT_QUESTION
        out.append(r)
    return out


def snap_to_template(text: str, templates: list[str]) -> str:
    """Project a generation onto the nearest training report by ROUGE-L.

    The training cohort contains only 60 distinct reports across 124 slides, so
    the output space is close to a finite template set. This trades any chance
    of a genuinely novel phrasing for guaranteed well-formedness -- off by
    default so the headline number stays purely generative.
    """
    return max(templates, key=lambda t: rouge_l_pair(text, t))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lora", type=Path, default=None, help="defaults to <ckpt dir>/lora")
    ap.add_argument("--model", default=None, help="override the decoder recorded in the checkpoint")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    ap.add_argument("--input", type=Path, default=None,
                    help="rows to predict; defaults to the split's JSON")
    ap.add_argument("--emb-dir", type=Path, default=None,
                    help="embedding folder; defaults to the split's folder")
    ap.add_argument("--question", default=None,
                    help="override the prompt for every row")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows")
    ap.add_argument("--snap-to-template", action="store_true",
                    help="project each generation onto the nearest training report")
    # Keep this at 1. Larger batches change cuBLAS GEMM selection, which perturbs
    # logits enough to flip a near-tie tumour-volume digit; bs=1 is the setting
    # whose validation score is reproducible run to run.
    ap.add_argument("--batch-size", type=int, default=1)
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" \
        else torch.device(args.device)
    paths = split_paths(args.data_root)
    emb_dir = args.emb_dir or paths[args.split][0]
    inp = args.input or paths[args.split][1]
    if not inp.exists():
        raise SystemExit(f"input JSON not found: {inp}")

    emb_index = index_embeddings(emb_dir)
    rows = build_rows(inp, args.question)
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(f"{inp} contains no rows")

    resolved = sum(sample_id_of(r) in emb_index for r in rows)
    print(f"[rows] {len(rows)} to predict | {len(emb_index)} embeddings indexed under {emb_dir} "
          f"| {resolved} resolved, {len(rows) - resolved} will use the fallback report", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_suffix(".partial.json")
    done: dict[str, str] = json.loads(partial.read_text(encoding="utf-8")) if partial.exists() else {}
    done = {k: v for k, v in done.items() if k in {r["id"] for r in rows}}
    if done:
        print(f"[resume] {len(done)}/{len(rows)} already generated", flush=True)
    todo = [r for r in rows if r["id"] not in done]

    if todo:
        wrapper, _ = load_wrapper(args.ckpt, args.lora, device, args.model)
        train_reports = [r["report"] for r in load_records("train", root=args.data_root)]
        fallback = Counter(train_reports).most_common(1)[0][0]
        templates = sorted(set(train_reports))

        # A batch shares one prompt, so rows are grouped by question rather than
        # requiring the whole file to carry a single one.
        by_question: dict[str, list[dict]] = {}
        for r in todo:
            by_question.setdefault(r["question"], []).append(r)
        if len(by_question) > 1:
            print(f"[prompt] {len(by_question)} distinct questions -- batching within each",
                  flush=True)

        t0, n = time.time(), 0
        for question, group in by_question.items():
            for s in range(0, len(group), args.batch_size):
                chunk = group[s: s + args.batch_size]
                bags, keep = [], []
                for r in chunk:
                    path = emb_index.get(sample_id_of(r))
                    if path is None:
                        done[r["id"]] = fallback
                        continue
                    try:
                        bags.append(load_bag(path))
                        keep.append(r)
                    except Exception as exc:  # a malformed bag must not kill a 2000-row run
                        print(f"  [skip] {path.name}: {exc}", flush=True)
                        done[r["id"]] = fallback
                if bags:
                    texts = wrapper.generate_batch(bags, question, args.max_new_tokens)
                    for r, text in zip(keep, texts):
                        done[r["id"]] = snap_to_template(text, templates) if args.snap_to_template else text
                n += len(chunk)
                # Rewriting the whole partial every batch is O(n^2) at batch size 1 and
                # dominates runtime once `done` holds a few hundred entries.
                if n % 50 < args.batch_size or n >= len(todo):
                    partial.write_text(json.dumps(done))
                    el = max(time.time() - t0, 1e-6)
                    print(f"  {len(done)}/{len(rows)}  {el:.0f}s  {n / el:.1f}/s  "
                          f"eta {(len(todo) - n) / max(n / el, 1e-6) / 60:.1f}m", flush=True)

    if len(done) < len(rows):
        print(f"[incomplete] {len(done)}/{len(rows)} -- rerun to resume", flush=True)
        sys.exit(1)

    preds = [{"id": r["id"], "generated_report": done[r["id"]]} for r in rows]
    args.out.write_text(json.dumps(preds, indent=2))
    partial.unlink(missing_ok=True)
    print(f"[done] {len(preds)} -> {args.out} "
          f"({len({p['generated_report'] for p in preds})} unique reports)", flush=True)

    if args.split in {"val", "train"}:
        from_metrics = {r["id"]: r.get("report", "") for r in rows}
        if all(from_metrics.values()):
            if __package__:
                from .metrics import evaluate
            else:
                from metrics import evaluate  # type: ignore[no-redef]
            m = evaluate([p["generated_report"] for p in preds], [from_metrics[p["id"]] for p in preds])
            print(f"[eval] BLEU-4 {m['bleu4']:.4f} | ROUGE-L {m['rougeL']:.4f} | score {m['score']:.4f}")


if __name__ == "__main__":
    main()
