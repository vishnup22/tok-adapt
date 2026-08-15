"""Tests for tok_adapt.utils, particularly the optional device-placement param.

See tok_adapt/utils.py::load_model for why `device` defaults to `None`
(no-op) rather than auto-detecting CUDA: the CPT/SFT/DPO training path
loads models through this same function and must own device placement
itself under `accelerate launch`.
"""

from __future__ import annotations

import pytest
import torch

from tok_adapt.utils import load_model, load_model_and_tokenizer

MODEL_ID = "hf-internal-testing/tiny-random-gpt2"


@pytest.fixture()
def _skip_if_unreachable():
    try:
        load_model(MODEL_ID)
    except Exception as exc:  # pragma: no cover - network-dependent
        pytest.skip(f"Could not download tiny test model: {exc}")


def test_load_model_default_device_is_unchanged(_skip_if_unreachable):
    """device=None (the default) must not move the model -- this is the
    backward-compatibility contract the training path relies on."""
    model = load_model(MODEL_ID)
    assert next(model.parameters()).device.type == "cpu"


def test_load_model_explicit_cpu_device(_skip_if_unreachable):
    model = load_model(MODEL_ID, device="cpu")
    assert next(model.parameters()).device.type == "cpu"


def test_load_model_and_tokenizer_threads_device_through(_skip_if_unreachable):
    model, tokenizer = load_model_and_tokenizer(MODEL_ID, device="cpu")
    assert next(model.parameters()).device.type == "cpu"
    assert tokenizer is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_load_model_explicit_cuda_device(_skip_if_unreachable):  # pragma: no cover - GPU-only
    model = load_model(MODEL_ID, device="cuda")
    assert next(model.parameters()).device.type == "cuda"
