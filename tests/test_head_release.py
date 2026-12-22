import json
import struct

import numpy as np
import pytest

from speed_heads.bench.head_release import (
    check_config,
    check_head,
    export_release,
    latest_checkpoint,
    read_small_tensor,
)

TARGET = {"hidden_size": 8, "vocab_size": 20, "num_hidden_layers": 6, "eos_token_id": 19}
DRAFT_VOCAB = 5


def config(**over):
    cfg = {
        "speculators_model_type": "eagle3",
        "draft_vocab_size": DRAFT_VOCAB,
        "eagle_aux_hidden_state_layer_ids": [1, 3, 4],
        "speculators_config": {
            "proposal_methods": [{"speculative_tokens": 7}],
            "verifier": {"name_or_path": "org/target"},
        },
        "transformer_layer_config": {
            "model_type": "llama",
            "hidden_size": 8,
            "vocab_size": 20,
            "num_hidden_layers": 1,
            "layer_types": ["sliding_attention"],
            "sliding_window": 2048,
            "use_sliding_window": True,
        },
    }
    cfg.update(over)
    return cfg


def write_safetensors(path, tensors):
    """Minimal safetensors writer: {name: (dtype, np.ndarray or shape for bf16 stand-ins)}."""
    header, blobs, off = {}, [], 0
    for name, (dtype, arr) in tensors.items():
        if isinstance(arr, np.ndarray):
            data = arr.tobytes()
            shape = list(arr.shape)
        else:  # BF16 placeholder: zeros of the given shape, 2 bytes each
            shape = list(arr)
            data = bytes(2 * int(np.prod(shape)))
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def make_head(tmp_path, d2t=None, t2d=None, drop=(), cfg=None):
    targets = np.array([0, 2, 5, 11, 19])
    d2t = targets - np.arange(DRAFT_VOCAB) if d2t is None else d2t
    if t2d is None:
        t2d = np.zeros(20, dtype=bool)
        t2d[targets] = True
    tensors = {
        "d2t": ("I64", d2t.astype(np.int64)),
        "t2d": ("BOOL", t2d),
        "embed_tokens.weight": ("BF16", (20, 8)),
        "fc.weight": ("BF16", (8, 24)),
        "lm_head.weight": ("BF16", (DRAFT_VOCAB, 8)),
        "layers.0.self_attn.q_proj.weight": ("BF16", (8, 16)),
    }
    for name in drop:
        tensors.pop(name)
    tmp_path.mkdir(parents=True, exist_ok=True)
    write_safetensors(tmp_path / "model.safetensors", tensors)
    (tmp_path / "config.json").write_text(json.dumps(cfg or config()))
    return tmp_path


def test_good_head_passes_with_sliding_window_warning(tmp_path):
    rep = check_head(make_head(tmp_path / "h"), TARGET, expected_aux_layers=[1, 3, 4])
    assert rep.ok, rep.errors
    assert any("sliding-window" in w for w in rep.warnings)
    assert rep.info["draft_vocab_max_target_id"] == 19
    d2t = read_small_tensor(tmp_path / "h/model.safetensors", "d2t")
    assert list(np.arange(5) + d2t) == [0, 2, 5, 11, 19]


def test_missing_or_zero_d2t_is_an_error(tmp_path):
    rep = check_head(make_head(tmp_path / "a", drop=("d2t",)), TARGET)
    assert any("no d2t" in e for e in rep.errors)
    rep = check_head(make_head(tmp_path / "b", d2t=np.zeros(DRAFT_VOCAB)), TARGET)
    assert any("all zeros" in e for e in rep.errors)


def test_t2d_disagreement_and_missing_eos(tmp_path):
    t2d = np.zeros(20, dtype=bool)
    t2d[[0, 2, 5, 11, 18]] = True
    rep = check_head(make_head(tmp_path / "a", t2d=t2d), TARGET)
    assert any("disagree" in e for e in rep.errors)
    d2t = np.array([0, 2, 5, 11, 18]) - np.arange(5)
    rep = check_head(make_head(tmp_path / "b", d2t=d2t, t2d=t2d), TARGET)
    assert rep.ok and any("EOS" in w for w in rep.warnings)


def test_config_errors():
    assert check_config(config(), TARGET).ok
    bad = check_config(config(speculators_model_type="eagle"), TARGET)
    assert any("speculators_model_type" in e for e in bad.errors)
    bad = check_config(config(eagle_aux_hidden_state_layer_ids=[1, 3, 6]), TARGET)
    assert any("out of range" in e for e in bad.errors)
    bad = check_config(config(), TARGET, expected_aux_layers=[2, 26, 49])
    assert any("expected" in e for e in bad.errors)
    tl = {**config()["transformer_layer_config"], "model_type": "mistral"}
    assert not check_config(config(transformer_layer_config=tl), TARGET).ok
    assert not check_config(config(eagle_aux_hidden_state_layer_ids=None), TARGET).ok


def test_wrong_lm_head_shape(tmp_path):
    head = make_head(tmp_path / "h")
    cfg = config(draft_vocab_size=6)
    (head / "config.json").write_text(json.dumps(cfg))
    rep = check_head(head, TARGET)
    assert any("lm_head" in e for e in rep.errors)


def test_export_excludes_training_state(tmp_path):
    ck = make_head(tmp_path / "run" / "40")
    for name in ("optimizer_state_dict.pt", "scheduler_state_dict.pt"):
        (ck / name).write_bytes(b"x")
    (ck / "training_state.json").write_text('{"global_step": 40}')
    make_head(tmp_path / "run" / "8")
    (tmp_path / "run" / "99").mkdir()  # no weights: not a checkpoint
    assert latest_checkpoint(tmp_path / "run").name == "40"
    m = export_release(ck, tmp_path / "rel")
    assert sorted(p.name for p in (tmp_path / "rel").iterdir()) == [
        "config.json",
        "model.safetensors",
        "release_manifest.json",
    ]
    assert "optimizer_state_dict.pt" in m["excluded"]
    assert m["training_state"] == {"global_step": 40}
    assert len(m["files"]["model.safetensors"]["sha256"]) == 64
    with pytest.raises(FileExistsError):
        export_release(ck, tmp_path / "rel")


def test_manifest_source_checkpoint_is_not_absolute(tmp_path, monkeypatch):
    from speed_heads.bench.head_release import _portable_path

    monkeypatch.chdir(tmp_path)
    ck = tmp_path / "runs" / "train" / "r" / "2"
    ck.mkdir(parents=True)
    assert _portable_path(ck) == "runs/train/r/2"
    assert _portable_path(tmp_path.parent) == tmp_path.parent.name
