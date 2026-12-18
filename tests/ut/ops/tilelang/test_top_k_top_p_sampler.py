# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for the per-device TileLang sampling cache."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from vllm_ascend.ops.tilelang import top_k_top_p_sampler as sampler


class TestSamplingCache(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu", 0)
        self.npu = MagicMock()
        self.npu.current_device.return_value = 0
        self.npu.is_current_stream_capturing.return_value = False
        self.launch = Mock()
        self.build = Mock(return_value=self.launch)
        factory = SimpleNamespace(
            supports_vocab_size=lambda size: size % 64 == 0,
            top_k_top_p_tl=self.build,
        )
        for ctx in (
            patch.object(torch, "npu", self.npu, create=True),
            patch.object(sampler, "_USE_TILELANG_TOP_K_TOP_P", True),
            patch.object(sampler.TopKTopPKernel, "_by_device", {}),
            patch.dict(sys.modules, {"vllm_ascend.ops.tilelang.top_k_top_p": factory}),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_reconfiguration_reuses_only_matching_vocab(self):
        kernel = sampler.configure_top_k_top_p(self.device, 64)
        self.build.assert_not_called()
        kernel(torch.zeros(1, 64), None, torch.full((1,), 0.95))
        self.assertIs(sampler.configure_top_k_top_p(self.device, 64), kernel)
        kernel(torch.zeros(3, 64), None, torch.full((3,), 0.9))
        self.build.assert_called_once()
        self.assertEqual(self.launch.call_count, 2)
        replacement = sampler.configure_top_k_top_p(self.device, 128)
        self.assertIsNot(replacement, kernel)
        self.assertFalse(replacement._compiled_cache)
        self.assertIsNone(sampler.configure_top_k_top_p(self.device, 65))
        self.assertNotIn(self.device, sampler.TopKTopPKernel._by_device)

    def test_wrong_current_device_cannot_rebind_owner(self):
        kernel = sampler.configure_top_k_top_p(self.device, 64)
        logits = torch.zeros(1, 64)
        p = torch.full((1,), 0.95)
        for attempt in range(2):
            self.npu.current_device.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "separate TileLang"):
                kernel(logits, None, p)
            self.assertEqual(self.build.call_count, attempt)
            self.npu.current_device.return_value = 0
            kernel(logits, None, p)
        self.build.assert_called_once()
        self.assertEqual(self.launch.call_count, 2)

    def test_failed_first_launch_is_not_cached(self):
        kernel = sampler.configure_top_k_top_p(self.device, 64)
        self.build.side_effect = [Mock(side_effect=RuntimeError("launch failed")), self.launch]
        logits = torch.zeros(1, 64)
        k = torch.tensor([4], dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "launch failed"):
            kernel(logits, k, None)
        self.assertFalse(kernel._compiled_cache)
        kernel(logits, k, None)
        self.assertIs(kernel._compiled_cache[(False, True)], self.launch)

    def test_warmup_sync_failure_preserves_only_profiled_modes(self):
        kernel = sampler.configure_top_k_top_p(self.device, 64)
        kernel(torch.zeros(1, 64), torch.tensor([4], dtype=torch.int32), torch.tensor([0.9]))
        sync = self.npu.current_stream.return_value.synchronize
        sync.side_effect = [RuntimeError("sync failed"), None]
        with patch("vllm.v1.worker.gpu.sample.states.apply_top_k_top_p", kernel):
            with self.assertRaisesRegex(RuntimeError, "sync failed"):
                kernel.warmup()
            self.assertEqual(set(kernel._compiled_cache), {(True, True)})
            kernel.warmup()
            kernel.warmup()
        self.assertEqual(set(kernel._compiled_cache), {(True, True), (False, True), (True, False)})
        self.assertEqual(sync.call_count, 2)
        self.assertEqual(self.launch.call_count, 5)
