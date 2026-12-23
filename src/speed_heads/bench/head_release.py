"""Check a speculators EAGLE-3 checkpoint against what vLLM 0.34.0 loads, and export it.

A speculators training checkpoint (runs/train/<run>/<n>/) holds config.json, config.py,
model.safetensors, optimizer_state_dict.pt (~3.2 GB), scheduler_state_dict.pt,
training_state.json and train_command.txt. vLLM needs only config.json and
model.safetensors: its loader globs `*.safetensors` first and stops there
(model_executor/model_loader/default_loader.py:231), so the .pt files are ignored
locally, but a Hugging Face upload must not carry optimizer state. The export keeps
config.json, config.py (named by `auto_map`) and model.safetensors, and writes a
manifest with sha256 sums and the source checkpoint.

The checks mirror the vLLM code paths (line numbers for the pinned 0.34.0):
- transformers_utils/configs/speculators/base.py:51 needs `speculators_model_type` in
  the supported set, and :88 a `transformer_layer_config` dict;
- configs/speculators/algos.py:39-50 maps transformer_layer_config.model_type
  (`llama` or `qwen3`) to Eagle3LlamaForCausalLM and copies
  `eagle_aux_hidden_state_layer_ids`, which the target uses as its tap layers
  (v1/worker/gpu/spec_decode/eagle/eagle3_utils.py:109);
- model_executor/models/llama_eagle3.py:338-345 allocates a draft-to-target map when
  draft_vocab_size != target vocab, and :416-420 fills it only from a tensor named
  `d2t`. Without it the map stays zeros and every draft id maps to the same-numbered
  target id: the server starts, and acceptance is silently near zero.
- llama_eagle3.py:376-385 computes target = arange(draft_vocab) + d2t (offsets).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

RELEASE_FILES = ("config.json", "config.py", "model.safetensors")
TRAINING_ONLY_FILES = (
    "optimizer_state_dict.pt",
    "scheduler_state_dict.pt",
    "training_state.json",
    "train_command.txt",
)
SUPPORTED_DRAFT_MODEL_TYPES = ("llama", "qwen3")
_DTYPES = {"I64": np.int64, "I32": np.int32, "BOOL": np.bool_}


@dataclass
class HeadCheck:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, **self.info}


def _portable_path(path: Path) -> str:
    """Path relative to the current directory (the repo root in our scripts), else its name."""
    p = path.resolve()
    try:
        return str(p.relative_to(Path.cwd().resolve()))
    except ValueError:
        return p.name


def read_safetensors_header(path: str | Path) -> tuple[dict[str, Any], int]:
    """The JSON header of a .safetensors file and the byte offset where data starts."""
    with Path(path).open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return header, 8 + n


def read_small_tensor(path: str | Path, name: str) -> np.ndarray:
    """Read one integer or bool tensor (d2t, t2d) without torch."""
    header, base = read_safetensors_header(path)
    meta = header[name]
    if meta["dtype"] not in _DTYPES:
        raise ValueError(f"{name}: dtype {meta['dtype']} not supported here")
    start, end = meta["data_offsets"]
    with Path(path).open("rb") as f:
        f.seek(base + start)
        data = f.read(end - start)
    return np.frombuffer(data, dtype=_DTYPES[meta["dtype"]]).reshape(meta["shape"])


def check_config(
    cfg: dict[str, Any],
    target: dict[str, Any],
    expected_aux_layers: list[int] | None = None,
) -> HeadCheck:
    """Config-level checks; `target` is the target model's config.json as a dict."""
    out = HeadCheck()
    if cfg.get("speculators_model_type") != "eagle3":
        out.errors.append(
            f"speculators_model_type is {cfg.get('speculators_model_type')!r}, expected 'eagle3'"
        )
    tl = cfg.get("transformer_layer_config")
    if not isinstance(tl, dict):
        out.errors.append("transformer_layer_config missing or not a dict")
        return out
    spec = cfg.get("speculators_config") or {}
    try:
        _ = spec["proposal_methods"][0]["speculative_tokens"]
        _ = spec["verifier"]["name_or_path"]
    except (KeyError, IndexError, TypeError):
        out.errors.append(
            "speculators_config lacks proposal_methods[0].speculative_tokens "
            "or verifier.name_or_path (vLLM rejects it)"
        )
    model_type = tl.get("model_type", "llama")
    if model_type not in SUPPORTED_DRAFT_MODEL_TYPES:
        out.errors.append(
            f"transformer_layer_config.model_type {model_type!r} has no vLLM "
            f"EAGLE-3 class (supported: {SUPPORTED_DRAFT_MODEL_TYPES})"
        )
    for key in ("hidden_size", "vocab_size"):
        if tl.get(key) != target.get(key):
            out.errors.append(f"draft {key} {tl.get(key)} != target {key} {target.get(key)}")
    aux = cfg.get("eagle_aux_hidden_state_layer_ids")
    n_target = target.get("num_hidden_layers")
    if not aux:
        out.errors.append(
            "eagle_aux_hidden_state_layer_ids missing: vLLM would fall back to "
            "the model's default tap layers, not the ones the head was trained on"
        )
    else:
        if n_target is not None and any(not 0 <= i < n_target for i in aux):
            out.errors.append(f"aux layer ids {aux} out of range for {n_target} target layers")
        if expected_aux_layers is not None and list(aux) != list(expected_aux_layers):
            out.errors.append(f"aux layer ids {aux} != expected {expected_aux_layers}")
    verifier = (spec.get("verifier") or {}).get("name_or_path")
    out.info.update(
        aux_layer_ids=aux,
        draft_vocab_size=cfg.get("draft_vocab_size"),
        num_draft_layers=tl.get("num_hidden_layers"),
        trained_speculative_tokens=(spec.get("proposal_methods") or [{}])[0].get(
            "speculative_tokens"
        ),
        verifier=verifier,
        layer_types=tl.get("layer_types"),
        sliding_window=tl.get("sliding_window") if tl.get("use_sliding_window") else None,
    )
    if tl.get("use_sliding_window") and "sliding_attention" in (tl.get("layer_types") or []):
        out.warnings.append(
            f"draft layer uses sliding-window attention ({tl.get('sliding_window')} tokens), as "
            "trained by speculators 0.9.0 (its default); vLLM applies the same window "
            "(model_executor/models/llama.py:185-204), so this is consistent, but the draft "
            "sees only the last window of context"
        )
    return out


def check_weights(
    weights: str | Path, cfg: dict[str, Any], target: dict[str, Any], out: HeadCheck
) -> HeadCheck:
    header, _ = read_safetensors_header(weights)
    names = {k for k in header if k != "__metadata__"}
    tl = cfg.get("transformer_layer_config") or {}
    hidden = tl.get("hidden_size")
    draft_vocab = cfg.get("draft_vocab_size") or tl.get("vocab_size")
    target_vocab = target.get("vocab_size")
    n_aux = len(cfg.get("eagle_aux_hidden_state_layer_ids") or [None] * 3)

    def shape(name: str) -> list[int] | None:
        return header[name]["shape"] if name in header else None

    if shape("lm_head.weight") != [draft_vocab, hidden]:
        out.errors.append(
            f"lm_head.weight shape {shape('lm_head.weight')} != [{draft_vocab}, {hidden}]"
        )
    if shape("fc.weight") != [hidden, n_aux * hidden]:
        out.errors.append(f"fc.weight shape {shape('fc.weight')} != [{hidden}, {n_aux * hidden}]")
    if any(n.startswith("model.") for n in names):
        out.errors.append(
            "tensor names start with 'model.'; vLLM's Eagle3 loader adds that "
            "prefix itself (llama_eagle3.py:428-429)"
        )
    if "embed_tokens.weight" not in names:
        out.warnings.append("no embed_tokens.weight: vLLM shares the target's embedding")
    if draft_vocab != target_vocab:
        if "d2t" not in names:
            out.errors.append(
                f"draft vocab {draft_vocab} != target vocab {target_vocab} but no d2t tensor: "
                "vLLM would map draft ids to the wrong target ids"
            )
        else:
            d2t = read_small_tensor(weights, "d2t").astype(np.int64)
            targets = np.arange(len(d2t)) + d2t
            if len(d2t) != draft_vocab:
                out.errors.append(f"d2t has {len(d2t)} entries, draft vocab is {draft_vocab}")
            if not d2t.any():
                out.errors.append("d2t is all zeros (untrained or unset vocab mapping)")
            if targets.min() < 0 or targets.max() >= target_vocab:
                out.errors.append("d2t maps outside the target vocab")
            if len(np.unique(targets)) != len(targets):
                out.errors.append("d2t maps two draft ids to the same target id")
            if "t2d" in names:
                t2d = read_small_tensor(weights, "t2d").astype(bool)
                if not np.array_equal(np.sort(targets), np.flatnonzero(t2d)):
                    out.errors.append("t2d and d2t disagree on the draft vocabulary")
            eos = target.get("eos_token_id")
            eos_ids = eos if isinstance(eos, list) else [eos] if eos is not None else []
            missing = [e for e in eos_ids if e not in set(targets.tolist())]
            if missing:
                out.warnings.append(
                    f"EOS id(s) {missing} not in the draft vocab: the head can "
                    "never propose end of sequence"
                )
            out.info["draft_vocab_max_target_id"] = int(targets.max())
    out.info["tensors"] = sorted(names)
    return out


def check_head(
    head_dir: str | Path,
    target_config: str | Path | dict[str, Any],
    expected_aux_layers: list[int] | None = None,
) -> HeadCheck:
    head_dir = Path(head_dir)
    target = (
        target_config
        if isinstance(target_config, dict)
        else json.loads(Path(target_config).read_text())
    )
    cfg_path = head_dir / "config.json"
    if not cfg_path.exists():
        return HeadCheck(errors=[f"{cfg_path} not found"])
    cfg = json.loads(cfg_path.read_text())
    out = check_config(cfg, target, expected_aux_layers)
    weights = sorted(head_dir.glob("*.safetensors"))
    if len(weights) != 1:
        out.errors.append(f"expected one .safetensors file in {head_dir}, found {len(weights)}")
        return out
    return check_weights(weights[0], cfg, target, out)


def sha256_file(path: str | Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def export_release(
    checkpoint: str | Path, out_dir: str | Path, *, link: bool = False
) -> dict[str, Any]:
    """Copy the inference files of a checkpoint to `out_dir` and write release_manifest.json.

    `link=True` hardlinks the weights instead of copying (same filesystem only), for a
    local serving dir; leave it off for a directory that will be uploaded or edited.
    """
    src, dst = Path(checkpoint), Path(out_dir)
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError(f"{dst} is not empty")
    for name in ("config.json", "model.safetensors"):
        if not (src / name).exists():
            raise FileNotFoundError(src / name)
    dst.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in RELEASE_FILES:
        s = src / name
        if not s.exists():
            continue
        d = dst / name
        if link and name.endswith(".safetensors"):
            d.hardlink_to(s)
        else:
            shutil.copy2(s, d)
        files[name] = {"sha256": sha256_file(d), "bytes": d.stat().st_size}
    state = src / "training_state.json"
    manifest = {
        # Relative to the repo when possible: the manifest is uploaded with the head, and an
        # absolute path would publish the local home directory.
        "source_checkpoint": _portable_path(src),
        "training_state": json.loads(state.read_text()) if state.exists() else None,
        "files": files,
        "excluded": sorted(p.name for p in src.iterdir() if p.name not in RELEASE_FILES),
    }
    (dst / "release_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def latest_checkpoint(run_dir: str | Path) -> Path:
    """Highest-numbered checkpoint dir in a speculators run dir that has model weights."""
    cands = [
        p
        for p in Path(run_dir).iterdir()
        if p.is_dir() and p.name.isdigit() and (p / "model.safetensors").exists()
    ]
    if not cands:
        raise FileNotFoundError(f"no checkpoints with model.safetensors under {run_dir}")
    return max(cands, key=lambda p: int(p.name))
