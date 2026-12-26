# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang import top_p_only_sampler as sampler
from vllm_ascend.worker.v2.sample.apply_top_k_top_p import apply_top_k_top_p

pytestmark = pytest.mark.skipif(
    not (HAS_TILELANG and is_950()),
    reason="requires TileLang on Ascend 950",
)


@pytest.fixture(autouse=True)
def _isolated_kernel(monkeypatch):
    monkeypatch.setattr(sampler, "_sampling_enabled", lambda: True)
    monkeypatch.setattr(sampler.TopPOnlyKernel, "_by_device", {})


def _assert_matches_cann(logits: torch.Tensor, p: torch.Tensor) -> None:
    expected = torch_npu.npu_top_k_top_p(logits, p=p).cpu()
    actual = apply_top_k_top_p(logits, None, p)
    assert actual is not None
    actual = actual.cpu()
    assert not actual.isnan().any()

    expected_kept = expected != float("-inf")
    actual_kept = actual != float("-inf")
    counts = expected_kept.sum(dim=-1)
    actual_counts = actual_kept.sum(dim=-1)
    changed = (expected_kept ^ actual_kept).sum(dim=-1)
    assert torch.equal(changed, (counts - actual_counts).abs()), "top-p swapped retained token IDs"
    assert torch.equal(counts == 0, actual_counts == 0), "top-p changed an empty retain set"
    assert ((changed <= 3) | (changed * 200 < counts)).all(), "top-p mask mismatch"
    assert torch.equal(actual[actual_kept].view(torch.int32), logits.cpu()[actual_kept].view(torch.int32))


@pytest.mark.parametrize("vocab_size", [64, 320, 1024])
def test_top_p_only_accuracy(vocab_size):
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    rows = 8
    generator = torch.Generator().manual_seed(20261225)
    p = torch.tensor([1e-4, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999], device=device)
    for scale in (1e-3, 1.0, 20.0):
        logits = (torch.randn(rows, vocab_size, generator=generator) * scale).to(device)
        _assert_matches_cann(logits, p)

    tail = torch.empty(rows, vocab_size).exponential_(1.0 / 0.4, generator=generator)
    _assert_matches_cann((50.0 - tail).to(device), p)

    edge_cpu = torch.full((4, vocab_size), float("-inf"), dtype=torch.float32)
    ordered = torch.arange(vocab_size, dtype=torch.float32) * 0.5 - 100.0
    edge_cpu[0] = ordered
    edge_cpu[1] = ordered.flip(0)
    edge_cpu[2, :8] = torch.tensor([1000, -1000, 100, -100, 6, 5, 4, 3], dtype=torch.float32)
    edge_cpu[3] = torch.randn(vocab_size, generator=generator) * 1e-3
    edge_cpu[3, vocab_size // 2 :] = float("-inf")
    edge = edge_cpu.to(device)
    edge_p = torch.tensor([0.9, 0.5, 0.5, 1e-4], device=device)
    _assert_matches_cann(edge, edge_p)


def test_top_p_only_keeps_high_token_ids_on_ties():
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    logits = torch.zeros((1, 1024), dtype=torch.float32, device=device)
    p = torch.tensor([0.5], device=device)
    actual = apply_top_k_top_p(logits, None, p)
    assert actual is not None
    expected = torch_npu.npu_top_k_top_p(logits, p=p)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
    kept = (actual.cpu()[0] != float("-inf")).nonzero().flatten()
    assert kept.tolist() == list(range(512, 1024))


def test_top_p_only_orders_raw_logits_before_breaking_ties():
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    logits = torch.full((3, 64), float("-inf"), dtype=torch.float32, device=device)
    high = 1.0 + torch.finfo(torch.float32).eps
    logits[:, :3] = torch.tensor([[10.0, high, 1.0], [10.0, 1.0, high], [10.0, 1.0, 1.0]])
    logits = logits.to(device)
    p = torch.full((3,), 0.9998, dtype=torch.float32, device=device)
    actual = apply_top_k_top_p(logits, None, p)
    assert actual is not None
    expected = torch_npu.npu_top_k_top_p(logits, p=p)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
