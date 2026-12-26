# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Lazy Ascend TileLang wrapper for the pure top-p kernel."""

from functools import cached_property
from importlib.util import find_spec
from typing import Any

import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang import HAS_TILELANG


class TopPOnlyKernel:
    """One lazy TileLang factory per worker device and vocabulary."""

    _by_device: dict[torch.device, "TopPOnlyKernel | None"] = {}

    def __init__(self, device: torch.device, vocab_size: int):
        self.device = device
        self.vocab_size = vocab_size
        self._executor: Any = None
        self._normal_executor: Any = None
        self._split_executors: dict[int, Any] = {}
        self._device_index: int | None = None
        with torch.npu.device(device):
            self._check_device()

    def _check_device(self) -> None:
        device_index = torch.npu.current_device()
        if self._device_index is None:
            self._device_index = device_index
        elif self._device_index != device_index:
            raise RuntimeError("Use a separate TileLang kernel wrapper for each NPU worker device.")

    @cached_property
    def jit(self):
        # Defer compiler import and UB checks until first use.
        try:
            from vllm_ascend.ops.tilelang.top_p_only import make_top_p_only_jit, supports_vocab_size
        except ModuleNotFoundError as exc:
            if exc.name not in {"tile_kernels", "tilelang", "tilelang.ascend", "tilelang.ascend.language"}:
                raise
            return None
        with torch.npu.device(self.device):
            return make_top_p_only_jit() if supports_vocab_size(self.vocab_size) else None

    @cached_property
    def split_jit(self):
        # Small row counts leave most AIV cores idle. Split each row across
        # multiple blocks and reduce the search masses through a workspace.
        try:
            from vllm_ascend.ops.tilelang.top_p_only_split import (
                SPLIT_WORK_STRIDE,
                make_top_p_only_split_jit,
                supports_vocab_size,
            )
        except ModuleNotFoundError as exc:
            if exc.name not in {"tile_kernels", "tilelang", "tilelang.ascend", "tilelang.ascend.language"}:
                raise
            return None
        with torch.npu.device(self.device):
            return make_top_p_only_split_jit() if supports_vocab_size(self.vocab_size) else None

    @cached_property
    def num_vector_cores(self) -> int:
        return int(torch.npu.get_device_properties(self.device).vector_core_num)

    def split_count(self, rows: int) -> int:
        # Use a power-of-two group count so each batch size compiles at most
        # one of four variants (64/32/16/8 on a 64-AIV device).
        slots = self.num_vector_cores // rows
        if slots < 2:
            return 0
        # Above eight groups the per-round cross-core reduction overhead grows
        # faster than the saved scan work (16 groups is already break-even).
        return min(8, 1 << (slots.bit_length() - 1))

    def run(self, logits: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor | None:
        self._check_device()
        jit = self.jit
        if jit is None:
            return None
        output = logits.new_empty(logits.shape)
        rows = logits.shape[0]
        if rows <= 8 and self.vocab_size >= 120000:
            splits = self.split_count(rows)
            if splits:
                from vllm_ascend.ops.tilelang.top_p_only_split import SPLIT_WORK_STRIDE

                executor = self._split_executors.get(splits)
                if executor is None:
                    split_jit = self.split_jit
                    if split_jit is None:
                        return None
                    with torch.npu.device(self.device):
                        executor = split_jit(self.vocab_size, splits)
                    self._split_executors[splits] = executor
                workspace = logits.new_empty(rows * splits * SPLIT_WORK_STRIDE)
                executor(logits, top_p, output, workspace)
                self._executor = executor
                return output
        if self._normal_executor is None:
            with torch.npu.device(self.device):
                # The lazy JIT takes only static arguments and returns an executor.
                self._normal_executor = jit(self.vocab_size)
        self._normal_executor(logits, top_p, output)
        self._executor = self._normal_executor
        return output


def _sampling_enabled() -> bool:
    if not HAS_TRITON or not HAS_TILELANG:
        return False
    if not get_current_hardware_profile().supports(HardwareCapability.SUPPORT_TILELANG):
        return False
    if find_spec("tile_kernels") is None:
        return False
    from vllm_ascend.triton_kernel_overrides import kernels_registered

    return kernels_registered()


def configure_top_p_only(device: torch.device, vocab_size: int) -> TopPOnlyKernel | None:
    if device.type == "npu" and device.index is None:
        device = torch.device(device.type, torch.npu.current_device())
    if device in TopPOnlyKernel._by_device:
        kernel = TopPOnlyKernel._by_device[device]
        if kernel is None or kernel.vocab_size == vocab_size:
            return kernel
    if not _sampling_enabled():
        # ``None`` marks a device without TileLang top-p sampling, so the hot
        # path skips capability checks on later calls.
        TopPOnlyKernel._by_device[device] = None
        return None
    kernel = TopPOnlyKernel(device, vocab_size)
    TopPOnlyKernel._by_device[device] = kernel
    return kernel


def _valid_top_p(value: torch.Tensor, rows: int, device: torch.device) -> bool:
    return (
        value.device == device
        and value.dtype == torch.float32
        and value.ndim == 1
        and value.shape[0] == rows
        and value.stride(0) >= 1
    )


def try_apply_top_p_only(logits: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor | None:
    if logits.ndim != 2 or logits.dtype != torch.float32:
        return None
    device = logits.device
    kernel = TopPOnlyKernel._by_device.get(device)
    if kernel is None:
        if device.type != "npu" or device in TopPOnlyKernel._by_device:
            return None
        kernel = configure_top_p_only(device, logits.shape[1])
        if kernel is None:
            return None
    if logits.shape[1] != kernel.vocab_size:
        return None
    # Empty views may have arbitrary strides. No tensor is read on this path.
    if logits.shape[0] == 0:
        return logits
    if logits.stride(1) != 1 or logits.stride(0) < logits.shape[1]:
        return None
    if not _valid_top_p(top_p, logits.shape[0], device):
        return None
    return kernel.run(logits, top_p)
