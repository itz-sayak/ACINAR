"""ACINAR — end-to-end contract check. No network and no download required.

Runs on CUDA when it is available, in the same bf16-decoder / fp32-head split
that training uses, so the dtype boundary where visual embeddings are spliced
into the decoder is actually exercised. Pass --cpu to force the CPU path.

Builds a tiny Qwen3 (2 layers, hidden 64) so every code path -- clinical target
parsing, normalisation, aggregation, projection, embed splicing, the three-term
loss, backward, generation, multi-format loading, row resolution and the
checkpoint round-trip -- executes in a few seconds.

    python task1/selftest.py          # CUDA if present
    python task1/selftest.py --cpu    # force CPU

Exit code 0 means every contract holds.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from data import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    ColumnNormalizer,
    index_embeddings,
    load_bag,
    parse_targets,
    split_paths,
    target_vector,
)
from losses import total_loss  # noqa: E402
from metrics import clinical_metrics, evaluate, macro_f1  # noqa: E402
from model import ClinicalHeads, ReportVLM, VisualProjector, build_aggregator  # noqa: E402

FEAT_DIM = 512
QUESTION = "Generate the pathology report for this histopathology image."
CHECKS: list[tuple[str, bool, str]] = []

# Run on the device training will use, in the dtype training will use: bf16 for
# the decoder on CUDA, fp32 for the heads. That combination is what exercises
# the dtype boundary where visual embeds are spliced into the decoder -- a CPU
# fp32-only run never touches it. `--cpu` forces the fallback path.
FORCE_CPU = "--cpu" in sys.argv
DEVICE = torch.device("cuda" if torch.cuda.is_available() and not FORCE_CPU else "cpu")
LM_DTYPE = torch.bfloat16 if DEVICE.type == "cuda" else torch.float32


def check(name):
    def deco(fn):
        try:
            note = fn() or ""
            CHECKS.append((name, True, note))
        except Exception as exc:  # noqa: BLE001 - a self-test reports, it does not raise
            CHECKS.append((name, False, f"{type(exc).__name__}: {exc}"))
            traceback.print_exc()
        return fn

    return deco


def fake_bag(n: int) -> torch.Tensor:
    return torch.randn(n, FEAT_DIM, device=DEVICE)


# --------------------------------------------------------------------------- #
@check("parse_targets on every real training report")
def _parse():
    path = split_paths(DEFAULT_DATA_ROOT)["train"][1]
    if not path.exists():
        return "SKIPPED (train_cot.json not found)"
    rows = json.loads(path.read_text(encoding="utf-8"))
    n_zero = 0
    for r in rows:
        rep = r["report"]
        t = parse_targets(rep)
        assert 0 <= t["grade"] <= 5, rep
        assert t["gleason"] == 0 or 6 <= t["gleason"] <= 10, rep
        assert 0.0 <= t["volume"] <= 100.0, rep
        if "No tumor present" in rep:
            assert (t["grade"], t["gleason"], t["volume"]) == (0, 0, 0.0), rep
            n_zero += 1
        else:
            assert t["grade"] > 0 and t["gleason"] > 0, rep
    return f"{len(rows)} reports parsed, {n_zero} no-tumour"


@check("ColumnNormalizer fit / transform / inverse round-trip")
def _norm():
    y = torch.stack([target_vector(parse_targets(r)) for r in [
        "Prostate, biopsy;\\n  No tumor present",
        "Prostate, biopsy;\\n  Acinar adenocarcinoma, Gleason's score 7 (3+4), grade group 2 "
        "(Gleason pattern 4: 30%), tumor volume: 30%",
        "Prostate, biopsy;\\n  Acinar adenocarcinoma, Gleason's score 9 (4+5), grade group 5 "
        "(Gleason pattern 4: 60%), tumor volume: 80%",
    ]])
    norm = ColumnNormalizer.fit(y)
    z = norm.transform(y)
    assert z.shape == y.shape
    err = (norm.inverse_transform(z) - y).abs().max().item()
    assert err < 1e-4, err
    rt = ColumnNormalizer.from_state_dict(norm.state_dict())
    assert torch.allclose(rt.transform(y), z)
    return f"round-trip err {err:.2e}, state_dict survives reload"


@check("aggregator shape contract (mean / abmil / gated_abmil, K = 1 and 4)")
def _agg():
    notes = []
    for name in ("mean", "abmil", "gated_abmil"):
        for K in (1, 4):
            agg = build_aggregator(name, K=K).to(DEVICE)
            x = fake_bag(37)
            tokens, attn = agg(x)
            assert tokens.shape == (K, FEAT_DIM), (name, K, tokens.shape)
            assert attn.shape == (K, 37), (name, K, attn.shape)
            ones = torch.ones(K, device=DEVICE)
            assert torch.allclose(attn.sum(-1), ones, atol=1e-5), "attention rows must sum to 1"
            assert torch.isfinite(tokens).all()
        notes.append(name)
    # a single-patch bag must not divide by zero
    t, a = build_aggregator("gated_abmil").to(DEVICE)(fake_bag(1))
    assert t.shape == (1, FEAT_DIM) and torch.isfinite(t).all()
    return f"{', '.join(notes)}; N=1 bag ok"


@check("clinical heads + tumour probability")
def _heads():
    heads = ClinicalHeads(K=1).to(DEVICE)
    reg, logits = heads(torch.randn(1, FEAT_DIM, device=DEVICE))
    assert reg.shape == (3,) and logits.shape == (6,)
    p = ClinicalHeads.tumour_probability(logits.detach())
    assert 0.0 <= float(p) <= 1.0
    strong_zero = torch.tensor([20.0, 0.0, 0.0, 0.0, 0.0, 0.0], device=DEVICE)
    assert float(ClinicalHeads.tumour_probability(strong_zero)) < 1e-6
    return "reg [3], grade logits [6], P(tumour) = 1 - P(grade=0)"


@check("loss terms are finite and lambdas gate them")
def _loss():
    l_lm = torch.tensor(2.5, requires_grad=True)
    reg_pred = torch.randn(3, requires_grad=True)
    reg_true = torch.randn(3)
    logits = torch.randn(6, requires_grad=True)

    full, parts = total_loss(l_lm, reg_pred, reg_true, logits, 3)
    assert {"lm", "reg", "cls", "total"} <= set(parts), parts
    assert torch.isfinite(full)

    lm_only, p0 = total_loss(l_lm, reg_pred, reg_true, logits, 3, lambda_reg=0.0, lambda_cls=0.0)
    assert "reg" not in p0 and "cls" not in p0
    assert abs(float(lm_only.detach()) - 2.5) < 1e-6, "A0 must reduce to L_LM exactly"

    _, p_b0 = total_loss(l_lm, reg_pred, reg_true, logits, 3, reg_active=(True, False, False))
    assert set(p_b0) & {"reg_grade"} and "reg_volume" not in p_b0, p_b0
    return f"A3 total {parts['total']:.3f}; A0 == L_LM; B0 keeps only the grade column"


@check("metrics: competition score, macro-F1, clinical summary")
def _metrics():
    refs = ["Prostate, biopsy;\\n  No tumor present"] * 3
    assert abs(evaluate(refs, refs)["score"] - 1.0) < 1e-9, "perfect copy must score 1.0"
    assert evaluate(["totally different text"] * 3, refs)["score"] < 0.5
    assert abs(macro_f1([0, 1], [0, 1]) - 1.0) < 1e-9
    m = clinical_metrics(
        torch.tensor([[0.0, 0.0, 0.0], [2.0, 7.0, 30.0]]),
        torch.tensor([[0.0, 0.0, 0.0], [2.0, 7.0, 40.0]]),
        [0, 2], [0, 2], [0.01, 0.99],
    )
    assert abs(m["volume_mae"] - 5.0) < 1e-6, m["volume_mae"]
    assert m["grade_acc"] == 1.0 and m["tumour_sensitivity"] == 1.0 and m["tumour_specificity"] == 1.0
    return f"perfect copy = 1.0; volume MAE {m['volume_mae']:.1f}%"


@check("multi-format bag loading and row resolution")
def _formats():
    import json as _json
    import shutil

    import numpy as np
    import pandas as pd
    from infer import build_rows, sample_id_of  # noqa: E402

    tmp = Path(__file__).resolve().parent / "cache" / "_selftest_emb"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    x = np.random.randn(9, FEAT_DIM).astype(np.float32)
    coords = np.arange(9 * 2, dtype=np.float32).reshape(-1, 2)

    np.save(tmp / "a.npy", x)
    np.save(tmp / "b.npy", np.concatenate([coords, x], 1))  # 514-wide: coords stripped
    np.savez(tmp / "c.npz", features=x)
    torch.save(torch.from_numpy(x), tmp / "d.pt")
    pd.DataFrame(x, columns=[f"f{i}" for i in range(FEAT_DIM)]).to_csv(tmp / "e.csv", index=False)
    (tmp / ".~lock.e.csv#").write_text("")  # editor lock file must be ignored

    index = index_embeddings(tmp)
    assert set(index) == {"a", "b", "c", "d", "e"}, sorted(index)
    for sid, path in index.items():
        bag = load_bag(path)
        assert bag.shape == (9, FEAT_DIM), (sid, bag.shape)
        assert torch.allclose(bag, torch.from_numpy(x), atol=1e-5), f"{sid} content changed"

    # the input JSON drives the rows, whatever it contains
    inp = tmp / "in.json"
    inp.write_text(_json.dumps([
        {"id": "a.tiff", "sample_id": "a", "question": "Q1"},   # full schema
        {"id": "b.tiff"},                                        # no sample_id, no question
        {"sample_id": "c"},                                      # no id
        {"id": "GHOST.tiff", "sample_id": "GHOST"},              # no embedding on disk
    ]))
    rows = build_rows(inp, None)
    assert len(rows) == 4 and all(r["id"] and r["question"] for r in rows), rows
    assert rows[2]["id"] == "c.tiff", rows[2]
    assert [sample_id_of(r) for r in rows] == ["a", "b", "c", "GHOST"]
    assert sum(sample_id_of(r) in index for r in rows) == 3, "GHOST must not resolve"
    assert build_rows(inp, "override")[0]["question"] == "override"

    shutil.rmtree(tmp, ignore_errors=True)
    return "csv/npy/npz/pt -> [9,512]; 514 stripped; lock file ignored; 4 rows, 3 resolve"


# --------------------------------------------------------------------------- #
def tiny_lm():
    """A 2-layer Qwen3 test fixture -- no download, no network."""
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    class CharTokenizer:
        """Byte-level tokenizer so the test never touches the HF hub."""

        eos_token, pad_token = "\x03", "\x00"
        eos_token_id, pad_token_id = 3, 0

        def __call__(self, text, add_special_tokens=False, return_tensors=None):
            ids = torch.tensor([[min(b, 255) for b in text.encode("utf-8")] or [1]], device=DEVICE)
            return type("Enc", (), {"input_ids": ids})()

        def decode(self, ids, skip_special_tokens=True):
            return bytes(int(i) for i in ids if int(i) > 3).decode("utf-8", errors="replace")

        def batch_decode(self, ids, skip_special_tokens=True):
            return [self.decode(row, skip_special_tokens) for row in ids]

        def apply_chat_template(self, messages, **kw):
            raise RuntimeError("no chat template")  # exercises the ReportVLM fallback

    del AutoTokenizer  # imported only to prove transformers is importable
    cfg = Qwen3Config(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
        tie_word_embeddings=True,
    )
    lm = Qwen3ForCausalLM(cfg).to(device=DEVICE, dtype=LM_DTYPE)
    lm.config.use_cache = False
    for p in lm.parameters():  # stand in for "base frozen, LoRA trainable"
        p.requires_grad_(False)
    return lm, CharTokenizer()


@check("forward / backward through the full VLM")
def _e2e():
    torch.manual_seed(0)
    lm, tok = tiny_lm()
    agg = build_aggregator("gated_abmil", K=1).to(DEVICE).float()
    proj = VisualProjector(out_dim=lm.config.hidden_size).to(DEVICE).float()
    heads = ClinicalHeads(K=1).to(DEVICE).float()
    vlm = ReportVLM(lm, tok, agg, proj, heads)

    report = ("Prostate, biopsy;\\n  Acinar adenocarcinoma, Gleason's score 7 (3+4), "
              "grade group 2 (Gleason pattern 4: 30%), tumor volume: 30%")
    targets = target_vector(parse_targets(report))
    norm = ColumnNormalizer(mean=torch.tensor([1.5, 4.0, 30.0]), std=torch.tensor([1.5, 3.0, 30.0]))
    targets = targets.to(DEVICE)

    l_lm, tokens, attn = vlm(fake_bag(53), QUESTION, report)
    assert torch.isfinite(l_lm) and l_lm.item() > 0, l_lm
    assert tokens.shape == (1, FEAT_DIM) and attn.shape == (1, 53)

    reg, logits = heads(tokens)
    loss, parts = total_loss(l_lm, reg, norm.transform(targets), logits, 2)
    loss.backward()

    trainable = list(agg.parameters()) + list(proj.parameters()) + list(heads.parameters())
    n_grad = sum(1 for p in trainable if p.grad is not None and torch.isfinite(p.grad).all()
                 and p.grad.abs().sum() > 0)
    assert n_grad == len(trainable), f"only {n_grad}/{len(trainable)} trainable tensors got a gradient"
    assert all(p.grad is None for p in lm.parameters()), "frozen decoder must not accumulate gradients"
    return (f"L_LM {parts['lm']:.3f} L_reg {parts['reg']:.3f} L_cls {parts['cls']:.3f}; "
            f"grads on {n_grad}/{len(trainable)} head tensors, none on the frozen decoder")


@check("greedy generate, single and batched")
def _generate():
    torch.manual_seed(0)
    lm, tok = tiny_lm()
    lm.config.use_cache = True
    vlm = ReportVLM(lm, tok, build_aggregator("gated_abmil", K=1).to(DEVICE).float(),
                    VisualProjector(out_dim=lm.config.hidden_size).to(DEVICE).float(), None)
    one = vlm.generate(fake_bag(17), QUESTION, max_new_tokens=8)
    many = vlm.generate_batch([fake_bag(11), fake_bag(29)], QUESTION, max_new_tokens=8)
    assert isinstance(one, str)
    assert len(many) == 2 and all(isinstance(s, str) for s in many)
    return ("1 slide -> str, 2 slides -> 2 strs (max_new_tokens=8)")


@check("checkpoint round-trip reproduces the aggregator output bit-for-bit")
def _ckpt(tmp: Path = Path(__file__).resolve().parent / "cache" / "_selftest_ckpt.pt"):
    torch.manual_seed(0)
    agg = build_aggregator("gated_abmil", K=1, dropout=0.0).to(DEVICE).float().eval()
    proj = VisualProjector(out_dim=64).to(DEVICE).float().eval()
    heads = ClinicalHeads(K=1).to(DEVICE).float().eval()
    norm = ColumnNormalizer.fit(torch.tensor([[0.0, 0.0, 0.0], [5.0, 10.0, 100.0], [2.0, 7.0, 30.0]]))
    x = fake_bag(23)
    with torch.no_grad():
        before = proj(agg(x)[0])

    tmp.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"aggregator": agg.state_dict(), "projector": proj.state_dict(),
                "clinical": heads.state_dict(), "normalizer": norm.state_dict(),
                "config": {"agg": "gated_abmil", "abmil_hidden": 256, "slide_tokens": 1}}, tmp)
    state = torch.load(tmp, map_location="cpu", weights_only=False)

    agg2 = build_aggregator(state["config"]["agg"], hidden=state["config"]["abmil_hidden"],
                            K=state["config"]["slide_tokens"], dropout=0.0).to(DEVICE).float().eval()
    agg2.load_state_dict(state["aggregator"])
    proj2 = VisualProjector(out_dim=64).to(DEVICE).float().eval()
    proj2.load_state_dict(state["projector"])
    with torch.no_grad():
        after = proj2(agg2(x)[0])
    assert torch.equal(before, after), (before - after).abs().max()
    ColumnNormalizer.from_state_dict(state["normalizer"])
    tmp.unlink(missing_ok=True)
    return "weights + normaliser stats reload identically"


# --------------------------------------------------------------------------- #
def main() -> int:
    print("=" * 78)
    where = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
    print("ACINAR self-test -- Gated ABMIL + Qwen3 report generation")
    print(f"device: {DEVICE.type} ({where}) | decoder dtype: {LM_DTYPE}"
          + ("  [--cpu forced]" if FORCE_CPU else ""))
    print("=" * 78)
    width = max(len(n) for n, _, _ in CHECKS)
    failed = 0
    for name, ok, note in CHECKS:
        mark = "PASS" if ok else "FAIL"
        failed += not ok
        print(f"[{mark}] {name.ljust(width)}  {note}")
    print("-" * 78)
    print(f"{len(CHECKS) - failed}/{len(CHECKS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
