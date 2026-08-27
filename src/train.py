"""ACINAR joint trainer: Gated ABMIL + projection + clinical heads + Qwen3-0.6B LoRA.

    L_total = L_LM + lambda_reg * L_reg + lambda_cls * L_grade_cls

One stage, one aggregator. Every ablation in the method document is reachable
from the CLI:

    A0..A3  loss ablation           --lambda-reg / --lambda-cls (0 disables a term)
    B0..B2  regression components    --reg-targets grade,gleason,volume
    C0..C2  grade dual supervision   --lambda-reg 0 / --lambda-cls 0 / both on
    D0..D2  aggregator               --agg mean|abmil|gated_abmil
    seeds                            --seed

Batch size is 1 slide with gradient accumulation: bags range from ~25 to ~1860
patches, so padding them into a batch would waste most of the compute.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .data import DEFAULT_CACHE, DEFAULT_DATA_ROOT, ColumnNormalizer, SlideDataset
    from .losses import total_loss
    from .metrics import clinical_metrics, evaluate, format_clinical, majority_baseline
    from .model import ClinicalHeads, ReportVLM, VisualProjector, build_aggregator, describe
else:  # `python task1/src/train.py`
    sys.path.insert(0, str(Path(__file__).parent))
    from data import DEFAULT_CACHE, DEFAULT_DATA_ROOT, ColumnNormalizer, SlideDataset
    from losses import total_loss
    from metrics import clinical_metrics, evaluate, format_clinical, majority_baseline
    from model import ClinicalHeads, ReportVLM, VisualProjector, build_aggregator, describe

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
REG_COLS = ("grade", "gleason", "volume")


def set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
def load_lm(model_name: str, device: torch.device, load_4bit: bool, lora_cfg: dict):
    """Frozen base decoder + trainable LoRA adapters."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    kwargs: dict = {}
    if load_4bit:
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = {"": 0}

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    lm = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, **kwargs)
    if load_4bit:
        lm = prepare_model_for_kbit_training(lm)
    else:
        lm = lm.to(device)

    lm = get_peft_model(
        lm,
        LoraConfig(
            r=lora_cfg["r"],
            lora_alpha=lora_cfg["alpha"],
            lora_dropout=lora_cfg["dropout"],
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=lora_cfg["targets"],
        ),
    )
    lm.print_trainable_parameters()
    lm.config.use_cache = False
    return lm, tok


# --------------------------------------------------------------------------- #
@torch.no_grad()
def run_eval(wrapper, dataset, normalizer: ColumnNormalizer, max_new_tokens: int = 64) -> tuple[dict, list, list]:
    """Generation metrics + clinical metrics in raw clinical units."""
    was_training = wrapper.aggregator.training
    wrapper.aggregator.eval(), wrapper.projector.eval()
    if wrapper.clinical is not None:
        wrapper.clinical.eval()

    preds, refs = [], []
    reg_pred, reg_true, g_pred, g_true, t_prob = [], [], [], [], []
    for i in range(len(dataset)):
        d = dataset[i]
        preds.append(wrapper.generate(d["patches"], d["question"], max_new_tokens))
        refs.append(d["report"])
        if wrapper.clinical is not None:
            _, tokens, _ = wrapper.encode(d["patches"].to(next(wrapper.projector.parameters()).device))
            reg, grade_logits = wrapper.clinical(tokens.float())
            reg_pred.append(normalizer.inverse_transform(reg.detach().float().cpu()))
            reg_true.append(d["targets"])
            g_pred.append(int(grade_logits.argmax().item()))
            g_true.append(d["grade_class"])
            t_prob.append(float(ClinicalHeads.tumour_probability(grade_logits.detach().float().cpu())))

    m = evaluate(preds, refs)
    if reg_pred:
        m.update(clinical_metrics(torch.stack(reg_pred), torch.stack(reg_true), g_pred, g_true, t_prob))

    if was_training:
        wrapper.aggregator.train(), wrapper.projector.train()
        if wrapper.clinical is not None:
            wrapper.clinical.train()
    return m, preds, refs


# --------------------------------------------------------------------------- #
def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--load-4bit", action="store_true", help="NF4 QLoRA instead of bf16")
    ap.add_argument("--split", choices=["train", "trainval"], default="train")

    ag = ap.add_argument_group("aggregator")
    ag.add_argument("--agg", choices=["mean", "abmil", "gated_abmil"], default="gated_abmil")
    ag.add_argument("--abmil-hidden", type=int, default=256)
    ag.add_argument("--slide-tokens", type=int, default=1, help="K; 1 = single slide representation")
    ag.add_argument("--patch-dropout", type=float, default=0.1, help="feature dropout inside the aggregator")
    ag.add_argument("--instance-dropout", type=float, default=0.1, help="fraction of the bag dropped per epoch")

    ls = ap.add_argument_group("objective")
    ls.add_argument("--lambda-reg", type=float, default=1.0)
    ls.add_argument("--lambda-cls", type=float, default=1.0)
    ls.add_argument("--reg-targets", default="grade,gleason,volume")
    ls.add_argument("--huber-delta", type=float, default=1.0)
    ls.add_argument("--label-smoothing", type=float, default=0.0)

    lo = ap.add_argument_group("lora")
    lo.add_argument("--lora-r", type=int, default=8)
    lo.add_argument("--lora-alpha", type=int, default=16)
    lo.add_argument("--lora-dropout", type=float, default=0.05)

    op = ap.add_argument_group("optimisation")
    op.add_argument("--epochs", type=int, default=150)
    op.add_argument("--grad-accum", type=int, default=8)
    op.add_argument("--lr-agg", type=float, default=1e-4)
    op.add_argument("--lr-lora", type=float, default=2e-4)
    op.add_argument("--weight-decay", type=float, default=0.01)
    op.add_argument("--seed", type=int, default=42)
    op.add_argument("--eval-every", type=int, default=5)
    op.add_argument("--max-new-tokens", type=int, default=64)
    op.add_argument("--smoke", type=int, default=0, help="limit to N slides")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_argparser().parse_args(argv)
    set_seed(args.seed)
    device = pick_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    reg_active = tuple(c in {s.strip() for s in args.reg_targets.split(",") if s.strip()} for c in REG_COLS)
    if args.lambda_reg > 0 and not any(reg_active):
        raise SystemExit("--reg-targets selected no column but --lambda-reg > 0")

    # -- data ------------------------------------------------------------- #
    train_splits = ["train", "val"] if args.split == "trainval" else ["train"]
    train_ds = SlideDataset(train_splits, root=args.data_root, cache_dir=args.cache_dir,
                            instance_dropout=args.instance_dropout, train_mode=True)
    val_ds = None
    if args.split != "trainval":
        val_ds = SlideDataset(["val"], root=args.data_root, cache_dir=args.cache_dir)
    if args.smoke:
        train_ds.records = train_ds.records[: args.smoke]
        if val_ds:
            val_ds.records = val_ds.records[: args.smoke]

    normalizer = ColumnNormalizer.fit(train_ds.raw_targets())
    print(f"[data] train {len(train_ds)} | val {len(val_ds) if val_ds else 0}")
    print(f"[norm] {normalizer}")

    # -- model ------------------------------------------------------------ #
    lora_cfg = {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout,
                "targets": LORA_TARGETS}
    lm, tok = load_lm(args.model, device, args.load_4bit, lora_cfg)
    hidden = lm.config.hidden_size

    aggregator = build_aggregator(args.agg, hidden=args.abmil_hidden, K=args.slide_tokens,
                                  dropout=args.patch_dropout).to(device).float()
    projector = VisualProjector(out_dim=hidden).to(device).float()
    clinical = None
    if args.lambda_reg > 0 or args.lambda_cls > 0:
        clinical = ClinicalHeads(K=args.slide_tokens).to(device).float()
    wrapper = ReportVLM(lm, tok, aggregator, projector, clinical)

    print(f"[model] {args.model} hidden={hidden} | K={args.slide_tokens} | {describe(aggregator, projector, clinical)}")
    print(f"[lora]  r={args.lora_r} alpha={args.lora_alpha} dropout={args.lora_dropout} "
          f"targets={','.join(LORA_TARGETS)}")
    print(f"[loss]  L_LM + {args.lambda_reg}*L_reg({','.join(c for c, a in zip(REG_COLS, reg_active) if a) or '-'}) "
          f"+ {args.lambda_cls}*L_grade_cls  (Huber delta={args.huber_delta})")

    # -- optimiser -------------------------------------------------------- #
    head_params = list(aggregator.parameters()) + list(projector.parameters())
    if clinical is not None:
        head_params += list(clinical.parameters())
    lora_params = [p for p in lm.parameters() if p.requires_grad]
    groups = [{"params": head_params, "lr": args.lr_agg}, {"params": lora_params, "lr": args.lr_lora}]
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)

    steps = math.ceil(len(train_ds) / args.grad_accum) * args.epochs
    warmup = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: s / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))),
    )

    if val_ds:
        base = majority_baseline([r["report"] for r in train_ds.records],
                                 [r["report"] for r in val_ds.records])
        print(f"[baseline] majority training report on val: score {base['score']:.4f}")

    config = {**vars(args), "out": str(args.out), "data_root": str(args.data_root),
              "cache_dir": str(args.cache_dir), "lora_targets": LORA_TARGETS,
              "reg_active": list(reg_active), "hidden_size": hidden}

    def snapshot(ep: int) -> dict:
        return {
            "epoch": ep,
            "aggregator": aggregator.state_dict(),
            "projector": projector.state_dict(),
            "clinical": clinical.state_dict() if clinical is not None else None,
            "normalizer": normalizer.state_dict(),
            "config": config,
        }

    # -- loop ------------------------------------------------------------- #
    history: list[dict] = []
    best = {"score": -1.0}
    order = list(range(len(train_ds)))
    all_params = head_params + lora_params
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        random.shuffle(order)
        running: dict[str, float] = {}
        opt.zero_grad(set_to_none=True)
        for i, idx in enumerate(order):
            d = train_ds[idx]
            l_lm, tokens, _ = wrapper(d["patches"], d["question"], d["report"])
            reg_pred = grade_logits = None
            if clinical is not None:
                reg_pred, grade_logits = clinical(tokens.float())
            loss, parts = total_loss(
                l_lm,
                reg_pred,
                normalizer.transform(d["targets"]).to(device) if reg_pred is not None else None,
                grade_logits,
                d["grade_class"],
                lambda_reg=args.lambda_reg,
                lambda_cls=args.lambda_cls,
                reg_active=reg_active,
                huber_delta=args.huber_delta,
                label_smoothing=args.label_smoothing,
            )
            (loss / args.grad_accum).backward()
            for k, v in parts.items():
                running[k] = running.get(k, 0.0) + v
            if (i + 1) % args.grad_accum == 0 or i == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        n = len(order)
        msg = " ".join(f"{k}={v / n:.4f}" for k, v in sorted(running.items()))
        print(f"[ep {ep:3d}/{args.epochs}] {msg} lr={sched.get_last_lr()[0]:.2e} "
              f"{time.time() - t0:.0f}s", flush=True)

        if ep % args.eval_every == 0 or ep == args.epochs:
            state = snapshot(ep)
            torch.save(state, ckpt_dir / f"ckpt_ep{ep:03d}.pt")
            if val_ds:
                m, preds, refs = run_eval(wrapper, val_ds, normalizer, args.max_new_tokens)
                m["epoch"] = ep
                history.append(m)
                print(f"  VAL ep{ep}: BLEU-4 {m['bleu4']:.4f} | ROUGE-L {m['rougeL']:.4f} "
                      f"| score {m['score']:.4f}", flush=True)
                if "grade_acc" in m:
                    print(f"       {format_clinical(m)}", flush=True)
                print(f"    pred[0]: {preds[0]!r}\n    ref [0]: {refs[0]!r}", flush=True)
                (args.out / "val_scores.json").write_text(json.dumps(history, indent=2))
                if m["score"] > best["score"]:
                    best = dict(m)
                    torch.save(state, args.out / "best.pt")
                    (args.out / "best_preds.json").write_text(
                        json.dumps([{"pred": p, "ref": r} for p, r in zip(preds, refs)], indent=2)
                    )

    torch.save(snapshot(args.epochs), args.out / "last.pt")
    lm.save_pretrained(args.out / "lora")
    (args.out / "config.json").write_text(json.dumps(config, indent=2, default=str))
    if val_ds:
        print(f"[best] epoch {best['epoch']} score {best['score']:.4f}")
    print(f"[saved] {args.out} | [done] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
