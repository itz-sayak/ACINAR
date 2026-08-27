"""Gated ABMIL aggregator, projection layer, clinical heads and the Qwen3 wrapper.

Forward path:

    X in R^(N x 512)  ->  GatedABMIL  ->  h_agg in R^(K x 512)
                                            |-> ClinicalHeads (regression + grade CE)
                                            `-> VisualProjector -> R^(K x hidden)
                                                    -> Qwen3-0.6B + LoRA -> report

K defaults to 1, matching the single slide-level representation described in the
method. K > 1 gives independent gated-attention heads and is exposed as an
ablation knob only.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FEAT_DIM = 512
N_GRADE_CLASSES = 6
N_REG_TARGETS = 3


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# --------------------------------------------------------------------------- #
# aggregators -- all three share the signature  x[N, D] -> (tokens[K, D], attn[K, N])
# --------------------------------------------------------------------------- #
class MeanPool(nn.Module):
    """Ablation D0. Uniform attention, no parameters."""

    def __init__(self, dim: int = FEAT_DIM, K: int = 1, **_):
        super().__init__()
        self.dim, self.K = dim, K

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = x.new_full((self.K, x.shape[0]), 1.0 / x.shape[0])
        return a @ x, a


class ABMIL(nn.Module):
    """Ablation D1: attention-based MIL without the gate.

        a = softmax( w^T tanh(V x) ),   h = sum_i a_i x_i
    """

    def __init__(self, dim: int = FEAT_DIM, hidden: int = 256, K: int = 1, dropout: float = 0.0):
        super().__init__()
        self.dim, self.K = dim, K
        self.V = nn.ModuleList(nn.Linear(dim, hidden) for _ in range(K))
        self.w = nn.ModuleList(nn.Linear(hidden, 1) for _ in range(K))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.drop(x)
        attn = torch.stack(
            [torch.softmax(self.w[k](torch.tanh(self.V[k](x))).squeeze(-1), dim=0) for k in range(self.K)]
        )
        return attn @ x, attn


class GatedABMIL(nn.Module):
    """The aggregator of record (ablation D2).

        v = tanh(V x)          value pathway
        u = sigmoid(U x)       gate pathway
        a = softmax( w^T (v * u) )
        h = sum_i a_i x_i

    The elementwise product of the two pathways is what separates *gated* from
    plain ABMIL: it lets the scorer suppress or pass a value direction rather
    than scoring a single transformed view, which matters when one bag holds
    several morphologically distinct kinds of evidence.

    Attention is a ranking signal over instances, not a patch-level label. A
    positive slide says tumour exists *somewhere* in the bag; nothing here turns
    a_i into ground truth for patch i.
    """

    def __init__(self, dim: int = FEAT_DIM, hidden: int = 256, K: int = 1, dropout: float = 0.0):
        super().__init__()
        self.dim, self.hidden, self.K = dim, hidden, K
        self.V = nn.ModuleList(nn.Linear(dim, hidden) for _ in range(K))
        self.U = nn.ModuleList(nn.Linear(dim, hidden) for _ in range(K))
        self.w = nn.ModuleList(nn.Linear(hidden, 1) for _ in range(K))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [N, 512] -> tokens [K, 512], attn [K, N] (rows sum to 1)."""
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"expected [N, {self.dim}], got {tuple(x.shape)}")
        xd = self.drop(x)
        attn = []
        for k in range(self.K):
            v = torch.tanh(self.V[k](xd))
            u = torch.sigmoid(self.U[k](xd))
            attn.append(torch.softmax(self.w[k](v * u).squeeze(-1), dim=0))
        attn = torch.stack(attn)  # [K, N]
        return attn @ x, attn  # pool the *un-dropped* features


AGGREGATORS = {"mean": MeanPool, "abmil": ABMIL, "gated_abmil": GatedABMIL}


def build_aggregator(name: str, dim: int = FEAT_DIM, hidden: int = 256, K: int = 1,
                     dropout: float = 0.0) -> nn.Module:
    if name not in AGGREGATORS:
        raise ValueError(f"unknown aggregator {name!r}; choose from {sorted(AGGREGATORS)}")
    return AGGREGATORS[name](dim=dim, hidden=hidden, K=K, dropout=dropout)


# --------------------------------------------------------------------------- #
class VisualProjector(nn.Module):
    """512 -> 512 -> out_dim, GELU, then LayerNorm.

    `out_dim` is read from the LM config (1024 for Qwen3-0.6B), never hard-coded,
    so swapping the decoder does not require touching this class.
    """

    def __init__(self, in_dim: int = FEAT_DIM, hidden: int = FEAT_DIM, out_dim: int = 1024):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, out_dim)
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(self.fc2(self.act(self.fc1(x))))


class ClinicalHeads(nn.Module):
    """Regression (grade, Gleason, volume) + six-way grade classification.

    Both heads read the same pooled slide representation as the decoder branch.
    There is deliberately **no** standalone presence head: grade class 0 already
    means "no tumour", and P(tumour) = 1 - P(grade = 0).
    """

    def __init__(self, dim: int = FEAT_DIM, K: int = 1, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.K = K
        d = dim * K
        self.trunk = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout))
        self.regression = nn.Linear(hidden, N_REG_TARGETS)
        self.grade = nn.Linear(hidden, N_GRADE_CLASSES)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """tokens: [K, 512] -> (reg [3] in normalised units, grade logits [6])."""
        f = self.trunk(tokens.reshape(-1))
        return self.regression(f), self.grade(f)

    @staticmethod
    def tumour_probability(grade_logits: torch.Tensor) -> torch.Tensor:
        """P(tumour) = sum_{g=1..5} P(g) = 1 - P(grade = 0)."""
        return 1.0 - torch.softmax(grade_logits, dim=-1)[..., 0]


# --------------------------------------------------------------------------- #
class ReportVLM(nn.Module):
    """Splices projected visual tokens into the decoder's inputs_embeds (LLaVA-style).

    The prompt is built with the tokenizer's own chat template rather than
    hard-coded `<|im_start|>` strings, so the same code is correct for Qwen3
    (whose template differs from Qwen2.5 around thinking tags) and for any other
    instruct model used as a stand-in.
    """

    def __init__(self, lm, tokenizer, aggregator, projector, clinical=None):
        super().__init__()
        self.lm, self.tok = lm, tokenizer
        self.aggregator, self.projector, self.clinical = aggregator, projector, clinical
        self._prompt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    # -- prompt construction ------------------------------------------------ #
    _PLACEHOLDER = "<<VISUAL>>"

    def _ids(self, text: str) -> torch.Tensor:
        return self.tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]

    def _prefix_suffix(self, question: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Token ids either side of the visual span, from the model's chat template."""
        if question in self._prompt_cache:
            return self._prompt_cache[question]
        messages = [{"role": "user", "content": f"{self._PLACEHOLDER}\n{question}"}]
        try:
            text = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:  # tokenizers whose template takes no enable_thinking
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:  # no chat template at all (e.g. a randomly initialised test model)
            text = f"user\n{self._PLACEHOLDER}\n{question}\nassistant\n"
        if self._PLACEHOLDER not in text:
            raise RuntimeError("chat template dropped the visual placeholder")
        head, tail = text.split(self._PLACEHOLDER, 1)
        pair = (self._ids(head), self._ids(tail))
        self._prompt_cache[question] = pair
        return pair

    def _answer_ids(self, report: str) -> torch.Tensor:
        eos = self.tok.eos_token or ""
        return self._ids(f"{report}{eos}")

    # -- forward ------------------------------------------------------------ #
    def encode(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """patches [N, 512] -> (visual embeds [K, hidden], tokens [K, 512], attn [K, N])."""
        tokens, attn = self.aggregator(patches)
        return self.projector(tokens), tokens, attn

    def forward(self, patches: torch.Tensor, question: str, report: str):
        """Teacher-forced pass. Returns (l_lm, tokens, attn)."""
        dev = next(self.projector.parameters()).device
        embed = self.lm.get_input_embeddings()
        vis, tokens, attn = self.encode(patches.to(dev))

        pre, post = self._prefix_suffix(question)
        ans = self._answer_ids(report).to(dev)
        pre_e, post_e, ans_e = (embed(t.to(dev)) for t in (pre, post, ans))

        inputs_embeds = torch.cat([pre_e, vis.to(pre_e.dtype), post_e, ans_e]).unsqueeze(0)
        n_ctx = len(pre) + vis.shape[0] + len(post)
        labels = torch.full((inputs_embeds.shape[1],), -100, dtype=torch.long, device=dev)
        labels[n_ctx:] = ans

        logits = self.lm(inputs_embeds=inputs_embeds).logits[0].float()
        l_lm = F.cross_entropy(logits[:-1], labels[1:], ignore_index=-100)
        return l_lm, tokens, attn

    @torch.no_grad()
    def generate(self, patches: torch.Tensor, question: str, max_new_tokens: int = 64) -> str:
        dev = next(self.projector.parameters()).device
        embed = self.lm.get_input_embeddings()
        vis, _, _ = self.encode(patches.to(dev))
        pre, post = self._prefix_suffix(question)
        pre_e, post_e = (embed(t.to(dev)) for t in (pre, post))
        inputs_embeds = torch.cat([pre_e, vis.to(pre_e.dtype), post_e]).unsqueeze(0)
        out = self.lm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=dev),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id,
        )
        return self.tok.decode(out[0], skip_special_tokens=True).strip()

    @torch.no_grad()
    def generate_batch(self, patch_list: list[torch.Tensor], question: str,
                       max_new_tokens: int = 64) -> list[str]:
        """All slides share one prompt and one K, so every sequence has the same
        length -- batching needs no padding and no left-alignment, which is where
        batched inputs_embeds generation usually goes wrong."""
        dev = next(self.projector.parameters()).device
        embed = self.lm.get_input_embeddings()
        pre, post = self._prefix_suffix(question)
        pre_e, post_e = (embed(t.to(dev)) for t in (pre, post))
        vis = torch.stack([self.encode(p.to(dev))[0] for p in patch_list]).to(pre_e.dtype)
        B = vis.shape[0]
        inputs_embeds = torch.cat(
            [pre_e.unsqueeze(0).expand(B, -1, -1), vis, post_e.unsqueeze(0).expand(B, -1, -1)], dim=1
        )
        out = self.lm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=dev),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id,
        )
        return [s.strip() for s in self.tok.batch_decode(out, skip_special_tokens=True)]


def describe(aggregator: nn.Module, projector: nn.Module, clinical: nn.Module | None) -> str:
    parts = [f"aggregator({type(aggregator).__name__}) {n_params(aggregator):,}",
             f"projector {n_params(projector):,}"]
    if clinical is not None:
        parts.append(f"clinical {n_params(clinical):,}")
    total = n_params(aggregator) + n_params(projector) + (n_params(clinical) if clinical else 0)
    return " + ".join(parts) + f" = {total:,} trainable (excluding LoRA)"
