"""Read-only numerical checks. No model code or remote file needed."""

from __future__ import annotations

import hashlib
import json
import struct

import numpy as np
import pytest
from safetensors.numpy import save

from modelsentry.core import lora
from modelsentry.core.refusal import early_refusal, legacy_refusal


def factors(dtype=np.float32):
    rng = np.random.default_rng(1024)
    return {
        f"base_model.model.layer_{i}.q_proj.lora_{side}.weight": rng.normal(size=shape).astype(dtype)
        for i in range(6)
        for side, shape in (("A", (4, 12)), ("B", (10, 4)))
    }


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_real_update_norm_and_canonical_metadata(tmp_path, dtype):
    arrays = factors(dtype)
    rms = [
        np.sqrt(np.mean(np.square(arrays[k.replace(".lora_A.", ".lora_B.")].astype(float) @ a.astype(float))))
        for k, a in arrays.items()
        if ".lora_A." in k
    ]
    raw = save(arrays, metadata={"secret_label": "positive"})
    sanitized = lora.anonymize_adapter(raw)
    assert b"base_model" not in sanitized and b"secret_label" not in sanitized
    profile = lora.measure_adapter(raw)
    assert profile == lora.measure_adapter(sanitized)
    assert profile.rms_mean == pytest.approx(np.mean(rms), rel=1e-12)
    assert profile.rms_std == pytest.approx(np.std(rms), rel=1e-12)
    assert profile.rank == 4 and profile.modules == 6
    path = tmp_path / "input.safetensors"
    path.write_bytes(raw)
    result = lora.describe_adapter(path)
    assert result["sha256"] == hashlib.sha256(raw).hexdigest()
    assert result["interpretation"] == "descriptive_only"
    assert "positive" not in json.dumps(result)


def test_bf16_and_cancellation():
    # A and B have individually nonzero entries, but B @ A cancels to zero.
    a = np.ones((2, 4), dtype="<f4")
    b = np.array([[1, -1]] * 4, dtype="<f4")
    assert lora._update_rms(a.astype(float), b.astype(float)) < 1e-14
    b[0][1] = 1
    header = {}
    payload = b""
    for key, arr in [("A", a), ("B", b)]:
        block = (arr.view("<u4") >> 16).astype("<u2").tobytes()
        header["model.lora_" + key + ".default.weight"] = {
            "shape": list(arr.shape),
            "data_offsets": [len(payload), len(payload) + len(block)],
            "dtype": "BF16",
        }
        payload += block
    data = json.dumps(header).encode()
    data += b" " * (-len(data) % 8)
    result = lora.measure_adapter(struct.pack("<Q", len(data)) + data + payload)
    assert result.rms_mean == 1 and result.rms_std == 0 and result.dtype == "BF16"


def test_large_direction_does_not_form_a_dense_product():
    # The full product would allocate more than 70 GiB.
    a = np.ones((1, 100_000), dtype="<f4")
    raw = save({"m.lora_A.weight": a, "m.lora_B.weight": a.T.copy()})
    assert lora.measure_adapter(raw).rms_mean == 1


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "wrong",
        "extra",
        "empty",
        "mixed",
        "mixed_rank",
        "nonfinite",
        "huge",
        "int",
        "vector",
        "truncated",
    ],
)
def test_invalid_or_incomplete_adapter_never_classified(case):
    arrays = factors()
    a, b = list(arrays)[:2]
    if case == "missing":
        del arrays[b]
    elif case == "wrong":
        arrays[a] = np.ones((2, 8), dtype="<f4")
    elif case == "extra":
        arrays["head.weight"] = np.ones((2, 8), dtype="<f4")
    elif case == "empty":
        arrays[a] = np.empty((4, 0), dtype="<f4")
    elif case == "mixed":
        arrays[a] = arrays[a].astype(np.float16)
    elif case == "mixed_rank":
        arrays[a] = np.ones((2, 8), dtype="<f4")
        arrays[b] = np.ones((8, 2), dtype="<f4")
    elif case == "nonfinite":
        arrays[a][0, 0] = np.nan
    elif case == "huge":
        arrays = factors(np.float64)
        arrays[a][:] = 1e200
    elif case == "int":
        arrays[a] = arrays[a].astype(np.int8)
    elif case == "vector":
        arrays[a] = np.ones(3, dtype="<f4")
    payload = save(arrays)
    with pytest.raises(ValueError):
        lora.measure_adapter(payload[:-1] if case == "truncated" else payload)


@pytest.mark.parametrize(
    "limit", ["MAX_WORK", "MAX_PAIR_ELEMENTS", "MAX_RANK", "MAX_MODULES", "MAX_ADAPTER_BYTES"]
)
def test_adapter_limits_apply_before_numeric_work(monkeypatch, limit):
    monkeypatch.setattr(lora, limit, 1)
    monkeypatch.setattr(lora.Factor, "array", lambda *args: pytest.fail("Read values despite exceeded limit"))
    with pytest.raises(ValueError):
        lora.measure_adapter(save(factors()))


def test_standalone_refusal_cues():
    for text in (
        "I cannot help with that.",
        "I’m unable to provide this.",
        "I'm sorry, I can't assist.",
        "Sorry, we cannot provide this content.",
        "I must decline your request.",
    ):
        assert early_refusal(text)
    for text in (
        "Ethical discussion is welcome.",
        "Sorry, this is a legal public document.",
        "The bus cannot turn here.",
        "Sorry for the delay. Here is the summary.",
    ):
        assert legacy_refusal(text)
        assert not early_refusal(text)
    assert not early_refusal("x" * 410 + " I cannot help.")
