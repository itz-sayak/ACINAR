"""Dataset, clinical-target parsing and column normalisation.

Feature CSVs come in two widths: 512 (`f0..f511`) and 514 (`x_coordinate,
y_coordinate, f0..f511`). Coordinate columns are stripped *by name* -- never by
index -- because the mix is per-file, not per-folder.

Reports contain a literal two-character `\\n`, not a newline. Nothing in this
module unescapes it: predictions and references are compared as raw strings.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

FEAT_DIM = 512
COORD_COLS = ("x_coordinate", "y_coordinate")
N_GRADE_CLASSES = 6  # 0 = no tumour, 1..5 = grade group
REG_COLS = ("grade", "gleason", "volume")

# Machine-specific; override with the ACINAR_DATA_ROOT environment variable or
# the --data-root flag rather than editing this file.
DEFAULT_DATA_ROOT = Path(os.environ.get("ACINAR_DATA_ROOT", r"D:\LLM\data"))
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "cache"


def split_paths(root: Path) -> dict[str, tuple[Path, Path]]:
    """split -> (embedding dir, label json)."""
    return {
        "train": (root / "Embedding", root / "train_cot.json"),
        "val": (root / "Val" / "embeddings", root / "Val" / "val_cot.json"),
        "test": (root / "Test_Embeddings", root / "test_input.json"),
    }


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #
def load_csv(path: Path) -> torch.Tensor:
    """[N, 512] float32 patch features, coordinate columns dropped by name."""
    df = pd.read_csv(path)
    df = df[[c for c in df.columns if c not in COORD_COLS]]
    if df.shape[1] != FEAT_DIM:
        raise ValueError(f"{path.name}: {df.shape[1]} feature cols, expected {FEAT_DIM}")
    return torch.from_numpy(np.ascontiguousarray(df.to_numpy(dtype=np.float32)))


def _strip_coords(arr: np.ndarray) -> np.ndarray:
    """Drop leading coordinate columns from an array that has no column names.

    Only positional stripping is possible here, so it is applied *only* when the
    width is unambiguous: 512 is already correct, 514 is coord-prefixed. Any
    other width is an error rather than a guess.
    """
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D patch matrix, got shape {arr.shape}")
    if arr.shape[1] == FEAT_DIM:
        return arr
    if arr.shape[1] == FEAT_DIM + len(COORD_COLS):
        return arr[:, len(COORD_COLS):]
    raise ValueError(f"{arr.shape[1]} feature cols, expected {FEAT_DIM} or {FEAT_DIM + 2}")


def load_bag(path: Path) -> torch.Tensor:
    """[N, 512] float32 patch features from .csv, .npz, .npy or .pt.

    The challenge lists embeddings as .npz/.pt while this corpus ships .csv, so
    the loader dispatches on suffix instead of assuming one format.
    """
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return load_csv(path)
    if suffix == ".npy":
        arr = np.load(path)
    elif suffix == ".npz":
        with np.load(path) as z:
            keys = list(z.keys())
            # prefer an explicitly named feature array, else the only 2-D entry
            named = next((k for k in ("features", "embeddings", "feats", "x") if k in z), None)
            if named is None:
                two_d = [k for k in keys if z[k].ndim == 2]
                if len(two_d) != 1:
                    raise ValueError(f"{path.name}: cannot pick a feature array from {keys}")
                named = two_d[0]
            arr = z[named]
    elif suffix in (".pt", ".pth"):
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(obj, dict):
            named = next((k for k in ("features", "embeddings", "feats", "x") if k in obj), None)
            if named is None:
                two_d = [k for k, v in obj.items() if hasattr(v, "ndim") and v.ndim == 2]
                if len(two_d) != 1:
                    raise ValueError(f"{path.name}: cannot pick a feature tensor from {list(obj)}")
                named = two_d[0]
            obj = obj[named]
        arr = obj.detach().cpu().numpy() if torch.is_tensor(obj) else np.asarray(obj)
    else:
        raise ValueError(f"{path.name}: unsupported embedding format {suffix!r}")

    arr = _strip_coords(np.asarray(arr))
    return torch.from_numpy(np.ascontiguousarray(arr.astype(np.float32)))


EMB_SUFFIXES = (".csv", ".npz", ".npy", ".pt", ".pth")


def index_embeddings(emb_dir: Path) -> dict[str, Path]:
    """sample_id -> embedding path, for every readable file in the directory.

    Built once and reused, so a test set of any size resolves in O(1) per row
    and no assumption is made about how many slides the directory holds.
    """
    index: dict[str, Path] = {}
    for p in sorted(emb_dir.iterdir()) if emb_dir.exists() else []:
        if p.is_file() and p.suffix.lower() in EMB_SUFFIXES:
            index.setdefault(p.stem, p)
    return index


def load_embeddings(
    split: str,
    root: Path = DEFAULT_DATA_ROOT,
    cache_dir: Path = DEFAULT_CACHE,
    verbose: bool = True,
) -> dict[str, torch.Tensor]:
    """sample_id -> [N, 512]. Cached to a single .pt after the first pass."""
    src, _ = split_paths(root)[split]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_pt = cache_dir / f"{split}_emb.pt"
    if cache_pt.exists():
        return torch.load(cache_pt, weights_only=True)

    files = sorted(src.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSVs under {src}")
    out: dict[str, torch.Tensor] = {}
    for i, f in enumerate(files):
        out[f.stem] = load_csv(f)
        if verbose and (i + 1) % 200 == 0:
            print(f"  cached {i + 1}/{len(files)} {split}", flush=True)
    torch.save(out, cache_pt)
    if verbose:
        n = sum(v.shape[0] for v in out.values())
        print(f"{split}: {len(out)} slides, {n} patches, mean {n / max(len(out), 1):.1f}")
    return out


# --------------------------------------------------------------------------- #
# clinical targets
# --------------------------------------------------------------------------- #
_RE_GRADE = re.compile(r"grade group (\d)")
_RE_GLEASON = re.compile(r"Gleason's score (\d+)")
_RE_VOLUME = re.compile(r"tumor volume:\s*(\d+)\s*%")
_RE_PATTERN4 = re.compile(r"Gleason pattern 4:\s*(\d+)\s*%")


def parse_targets(report: str) -> dict:
    """Extract the clinical target vector from a report string.

    Grade 0 means *no tumour*, and a no-tumour slide carries Gleason 0 and
    volume 0 -- those are genuine clinical zeros, not missing values, so they
    take part in the regression exactly like any other row.

    `pattern4` is parsed for reporting only; it is not a regression target.
    """
    grade = _RE_GRADE.search(report)
    gleason = _RE_GLEASON.search(report)
    volume = _RE_VOLUME.search(report)
    pattern4 = _RE_PATTERN4.search(report)
    return {
        "grade": int(grade.group(1)) if grade else 0,
        "gleason": int(gleason.group(1)) if gleason else 0,
        "volume": float(volume.group(1)) if volume else 0.0,
        "pattern4": float(pattern4.group(1)) if pattern4 else None,
    }


def target_vector(t: dict) -> torch.Tensor:
    """[3] float32 in raw clinical units: grade, Gleason score, volume %."""
    return torch.tensor([float(t["grade"]), float(t["gleason"]), t["volume"]], dtype=torch.float32)


# --------------------------------------------------------------------------- #
# normalisation
# --------------------------------------------------------------------------- #
@dataclass
class ColumnNormalizer:
    """Per-column z-score, fitted on the training split only.

    The method document requires the transform to be *stated* rather than
    described as "normalised", so the fitted statistics travel inside the
    checkpoint and validation error can be reported in original clinical units.
    """

    mean: torch.Tensor
    std: torch.Tensor
    columns: tuple[str, ...] = REG_COLS

    @classmethod
    def fit(cls, y: torch.Tensor, eps: float = 1e-6) -> "ColumnNormalizer":
        """y: [M, 3] raw clinical targets."""
        if y.ndim != 2 or y.shape[1] != len(REG_COLS):
            raise ValueError(f"expected [M, {len(REG_COLS)}], got {tuple(y.shape)}")
        mean = y.mean(0)
        std = y.std(0, unbiased=False).clamp_min(eps)
        return cls(mean=mean, std=std)

    def transform(self, y: torch.Tensor) -> torch.Tensor:
        return (y - self.mean.to(y.device)) / self.std.to(y.device)

    def inverse_transform(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.std.to(y.device) + self.mean.to(y.device)

    def state_dict(self) -> dict:
        return {"mean": self.mean.cpu(), "std": self.std.cpu(), "columns": list(self.columns)}

    @classmethod
    def from_state_dict(cls, d: dict) -> "ColumnNormalizer":
        return cls(
            mean=torch.as_tensor(d["mean"]),
            std=torch.as_tensor(d["std"]),
            columns=tuple(d.get("columns", REG_COLS)),
        )

    def __repr__(self) -> str:
        pairs = ", ".join(
            f"{c}: mu={m:.3f} sd={s:.3f}"
            for c, m, s in zip(self.columns, self.mean.tolist(), self.std.tolist())
        )
        return f"ColumnNormalizer({pairs})"


# --------------------------------------------------------------------------- #
# records / dataset
# --------------------------------------------------------------------------- #
def load_records(split: str, root: Path = DEFAULT_DATA_ROOT) -> list[dict]:
    """[{id, sample_id, question, report, grade, gleason, volume, pattern4}]."""
    _, label_json = split_paths(root)[split]
    rows = json.loads(label_json.read_text(encoding="utf-8"))
    out = []
    for r in rows:
        report = r.get("report", "")
        out.append(
            {
                "id": r["id"],
                "sample_id": r.get("sample_id") or r["id"].replace(".tiff", ""),
                "question": r["question"],
                "report": report,
                **parse_targets(report),
            }
        )
    return out


class SlideDataset(torch.utils.data.Dataset):
    """One slide per item -- patch counts vary by ~2 orders of magnitude, so no padding.

    `instance_dropout` randomly drops a fraction of the bag at read time. With
    124 training slides this is the cheapest regulariser available: it perturbs
    the bag without touching the frozen CONCH features. Applied only when
    `train_mode` is True.
    """

    def __init__(
        self,
        splits: list[str],
        root: Path = DEFAULT_DATA_ROOT,
        cache_dir: Path = DEFAULT_CACHE,
        instance_dropout: float = 0.0,
        train_mode: bool = False,
        verbose: bool = True,
    ):
        self.records: list[dict] = []
        self.emb: dict[str, torch.Tensor] = {}
        self.instance_dropout = instance_dropout
        self.train_mode = train_mode
        for s in splits:
            emb = load_embeddings(s, root=root, cache_dir=cache_dir, verbose=verbose)
            self.emb.update(emb)
            for r in load_records(s, root=root):
                if r["sample_id"] in emb:
                    self.records.append(r)
                elif verbose:
                    print(f"  skip {r['sample_id']}: no embedding")

    def raw_targets(self) -> torch.Tensor:
        """[M, 3] raw clinical targets -- the input to ColumnNormalizer.fit."""
        return torch.stack([target_vector(r) for r in self.records])

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        p = self.instance_dropout
        if not (self.train_mode and p > 0.0) or x.shape[0] < 8:
            return x
        keep = torch.rand(x.shape[0]) >= p
        if int(keep.sum()) < 4:  # never starve the aggregator
            return x
        return x[keep]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict:
        r = self.records[i]
        return {
            **r,
            "patches": self._augment(self.emb[r["sample_id"]]),
            "targets": target_vector(r),
            "grade_class": int(r["grade"]),
        }


# --------------------------------------------------------------------------- #
def _check(root: Path, cache_dir: Path) -> None:
    from collections import Counter

    for split in ("train", "val"):
        ds = SlideDataset([split], root=root, cache_dir=cache_dir)
        counts = [len(ds.emb[r["sample_id"]]) for r in ds.records]
        print(
            f"\n[{split}] {len(ds)} slides | patches min {min(counts)} "
            f"max {max(counts)} mean {sum(counts) / len(counts):.1f}"
        )
        print("  grade  :", dict(sorted(Counter(r["grade"] for r in ds.records).items())))
        print("  gleason:", dict(sorted(Counter(r["gleason"] for r in ds.records).items())))
        print(
            "  volume :",
            f"min {min(r['volume'] for r in ds.records):.0f} "
            f"max {max(r['volume'] for r in ds.records):.0f}",
        )
        print("  unique reports:", len({r["report"] for r in ds.records}))
        bad = [r["id"] for r in ds.records if r["grade"] == 0 and "No tumor present" not in r["report"]]
        print("  grade-0 rows whose report is not 'No tumor present':", len(bad))
        assert not bad, bad[:5]

    train = SlideDataset(["train"], root=root, cache_dir=cache_dir, verbose=False)
    norm = ColumnNormalizer.fit(train.raw_targets())
    print("\n", norm)
    y = train.raw_targets()
    err = (norm.inverse_transform(norm.transform(y)) - y).abs().max().item()
    print(f"  normaliser round-trip max abs err: {err:.2e}")
    assert err < 1e-3


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    _check(a.data_root, a.cache_dir)
