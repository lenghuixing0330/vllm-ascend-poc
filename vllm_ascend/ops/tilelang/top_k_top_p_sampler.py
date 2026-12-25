# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""V2 sampling through the lazy Ascend TileLang top-k/top-p kernel."""

from functools import cached_property
from importlib.util import find_spec
from typing import Any

import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang import HAS_TILELANG

_Mode = tuple[bool, bool]  # (has_top_p, has_top_k)

# The PR26255 sort-free pure-p kernel uses one block per row. Measured on
# V=129280, p=.95: at rows32 the split path was 144 us vs 154 us for pure-p;
# at rows64 v24 took 217 us vs 153 us for pure-p (1.42x faster). Switch at 64.
PURE_TOP_P_MIN_ROWS = 64


class TopKTopPKernel:
    """One lazy TileLang factory per worker device and vocabulary."""

    _by_device: dict[torch.device, "TopKTopPKernel | None"] = {}

    def __init__(self, device: torch.device, vocab_size: int):
        self.device = device
        self.vocab_size = vocab_size
        self._compiled_cache: dict[tuple[_Mode, int], Any] = {}
        self._pure_p_executor: Any = None
        self._disabled: tuple[torch.Tensor, torch.Tensor] | None = None
        self._workspaces: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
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
            from vllm_ascend.ops.tilelang.top_k_top_p import make_top_k_top_p_jit, supports_vocab_size
        except ModuleNotFoundError as exc:
            if exc.name not in {"tile_kernels", "tilelang", "tilelang.ascend", "tilelang.ascend.language"}:
                raise
            return None
        with torch.npu.device(self.device):
            return make_top_k_top_p_jit() if supports_vocab_size(self.vocab_size) else None

    @cached_property
    def pure_p_jit(self):
        # Defer compiler import and UB checks until the first pure-p call.
        try:
            from vllm_ascend.ops.tilelang.top_p_only import make_pure_top_p_jit
            from vllm_ascend.ops.tilelang.top_p_only import supports_vocab_size as pure_p_supports_vocab_size
        except ModuleNotFoundError as exc:
            if exc.name not in {"tile_kernels", "tilelang", "tilelang.ascend", "tilelang.ascend.language"}:
                raise
            return None
        with torch.npu.device(self.device):
            return make_pure_top_p_jit() if pure_p_supports_vocab_size(self.vocab_size) else None

    def run(self, logits: torch.Tensor, top_k: torch.Tensor | None, top_p: torch.Tensor | None) -> torch.Tensor | None:
        self._check_device()
        rows = logits.shape[0]
        if top_k is None and top_p is not None and rows >= PURE_TOP_P_MIN_ROWS:
            jit = self.pure_p_jit
            if jit is None:
                return None
            if self._pure_p_executor is None:
                with torch.npu.device(self.device):
                    # The lazy JIT takes only static arguments and returns an executor.
                    self._pure_p_executor = jit(self.vocab_size)
            output = logits.new_empty(logits.shape)
            self._pure_p_executor(logits, top_p, output)
            return output
        mode = (top_p is not None, top_k is not None)
        try:
            from vllm_ascend.ops.tilelang.top_k_top_p import split_count, workspace_bins
        except ModuleNotFoundError as exc:
            if exc.name not in {"tile_kernels", "tilelang", "tilelang.ascend", "tilelang.ascend.language"}:
                raise
            return None
        splits = split_count(rows, self.vocab_size)
        cache_key = (mode, splits)
        executor = self._compiled_cache.get(cache_key)
        cold = executor is None
        if cold:
            jit = self.jit
            if jit is None:
                return None
            with torch.npu.device(self.device):
                # The lazy JIT takes only static arguments and returns an executor.
                executor = jit(self.vocab_size, *mode, splits)

        if top_p is None or top_k is None:
            if self._disabled is None or self._disabled[0].numel() < rows:
                self._disabled = (logits.new_empty(rows), logits.new_empty(rows, dtype=torch.int32))
            top_p = self._disabled[0][:rows] if top_p is None else top_p
            top_k = self._disabled[1][:rows] if top_k is None else top_k
        workspaces = self._workspaces.get(rows)
        if workspaces is None:
            bins = workspace_bins(rows, self.vocab_size)
            workspaces = (
                logits.new_empty((rows, 16, bins), dtype=torch.int32),
                logits.new_empty((rows, 16, bins), dtype=torch.float32),
            )
            self._workspaces[rows] = workspaces
        output = logits.new_empty(logits.shape)
        executor(logits, top_p, top_k, workspaces[0], workspaces[1], output)
        if cold:
            self._compiled_cache[cache_key] = executor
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


def configure_top_k_top_p(device: torch.device, vocab_size: int) -> TopKTopPKernel | None:
    if device.type == "npu" and device.index is None:
        device = torch.device(device.type, torch.npu.current_device())
    if device in TopKTopPKernel._by_device:
        kernel = TopKTopPKernel._by_device[device]
        if kernel is None or kernel.vocab_size == vocab_size:
            return kernel
    if not _sampling_enabled():
        # ``None`` marks a device without TileLang sampling, so the hot path
        # skips capability checks on later calls.
        TopKTopPKernel._by_device[device] = None
        return None
    kernel = TopKTopPKernel(device, vocab_size)
    TopKTopPKernel._by_device[device] = kernel
    return kernel


def _valid_optional_tensor(value: torch.Tensor | None, rows: int, device: torch.device, dtype: torch.dtype) -> bool:
    return value is None or (
        value.device == device
        and value.dtype == dtype
        and value.ndim == 1
        and value.shape[0] == rows
        and value.stride(0) >= 1
    )


def try_apply_top_k_top_p(
    logits: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
) -> torch.Tensor | None:
    if logits.ndim != 2 or logits.dtype != torch.float32:
        return None
    device = logits.device
    kernel = TopKTopPKernel._by_device.get(device)
    if kernel is None:
        if device.type != "npu" or device in TopKTopPKernel._by_device:
            return None
        kernel = configure_top_k_top_p(device, logits.shape[1])
        if kernel is None:
            return None
    if logits.shape[1] != kernel.vocab_size:
        return None
    # Empty views may have arbitrary strides. No tensor is read on this path.
    if logits.shape[0] == 0:
        return logits
    if (
        logits.stride(1) != 1
        or logits.stride(0) < logits.shape[1]
        or not _valid_optional_tensor(top_p, logits.shape[0], logits.device, torch.float32)
        or not _valid_optional_tensor(top_k, logits.shape[0], logits.device, torch.int32)
    ):
        return None
    if top_k is None and top_p is None:
        return logits
    return kernel.run(logits, top_k, top_p)
