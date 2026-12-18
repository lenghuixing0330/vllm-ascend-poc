# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Optional TileLang top-k/top-p filtering and its per-device JIT lifecycle."""

from collections.abc import Callable

import torch

from vllm_ascend.ops.tilelang import supports_tilelang_top_k_top_p

_Mode = tuple[bool, bool]  # (has_top_p, has_top_k)
_USE_TILELANG_TOP_K_TOP_P = supports_tilelang_top_k_top_p()


class TopKTopPKernel:
    """One worker device and vocabulary share all three filter modes."""

    _by_device: dict[torch.device, "TopKTopPKernel"] = {}

    def __init__(self, device: torch.device, vocab_size: int):
        self.device = device
        self._compiled_cache: dict[_Mode, Callable] = {}
        self.vocab_size = vocab_size
        with torch.npu.device(device):
            # Optional inputs keep a stable descriptor when their variant does not read them.
            self._disabled_top_p = torch.empty(1, dtype=torch.float32, device=device)
            self._disabled_top_k = torch.empty(1, dtype=torch.int32, device=device)

    def _disabled_for_rows(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Contiguous placeholders sized to the launch rows, grown on demand."""
        if self._disabled_top_p.numel() < rows:
            self._disabled_top_p = torch.empty(rows, dtype=torch.float32, device=self.device)
            self._disabled_top_k = torch.empty(rows, dtype=torch.int32, device=self.device)
        return self._disabled_top_p[:rows], self._disabled_top_k[:rows]

    def _compile(self, key: _Mode) -> Callable:
        from vllm_ascend.ops.tilelang.top_k_top_p import top_k_top_p_tl

        has_top_p, has_top_k = key
        return top_k_top_p_tl(vocab_size=self.vocab_size, has_top_p=has_top_p, has_top_k=has_top_k)

    @torch.inference_mode()
    def warmup(self) -> None:
        """Launch missing modes once so TVM links the host modules before serving."""
        from vllm.v1.worker.gpu.sample import states

        # Profiling may have already launched the combined mode.
        modes = ((False, True), (True, False), (True, True))
        pending = [key for key in modes if key not in self._compiled_cache]
        if not pending:
            return
        with torch.npu.device(self.device):
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("TileLang sampling warmup must run outside ACL Graph capture.")
            logits = torch.zeros((1, self.vocab_size), dtype=torch.float32, device=self.device)
            k = torch.full((1,), 20, dtype=torch.int32, device=self.device)
            p = torch.full((1,), 0.95, dtype=torch.float32, device=self.device)
            try:
                for has_p, has_k in pending:
                    states.apply_top_k_top_p(logits, k if has_k else None, p if has_p else None)
                    if (has_p, has_k) not in self._compiled_cache:
                        raise RuntimeError("V2 sampling warmup did not reach the configured TileLang kernel.")
                torch.npu.current_stream().synchronize()
            except Exception:
                for key in pending:
                    self._compiled_cache.pop(key, None)
                raise

    def __call__(self, logits: torch.Tensor, top_k: torch.Tensor | None, top_p: torch.Tensor | None) -> torch.Tensor:
        if torch.npu.current_device() != self.device.index:
            raise RuntimeError("Use a separate TileLang kernel wrapper for each NPU worker device.")
        key = (top_p is not None, top_k is not None)
        executor = self._compiled_cache.get(key)
        if executor is None:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("Run this TileLang sampling mode eagerly before ACL Graph capture.")
            executor = self._compile(key)

        if top_p is None or top_k is None:
            disabled_p, disabled_k = self._disabled_for_rows(logits.shape[0])
            top_p = disabled_p if top_p is None else top_p
            top_k = disabled_k if top_k is None else top_k
        output = logits.new_empty(logits.shape)
        executor(logits, top_p, top_k, output)
        # The first launch may link the TVM host module. Cache only on success.
        self._compiled_cache[key] = executor
        return output


def configure_top_k_top_p(device: torch.device, vocab_size: int) -> TopKTopPKernel | None:
    """Bind an eligible device and vocabulary without compiling any modes."""
    if not _USE_TILELANG_TOP_K_TOP_P:
        return None
    if device.index is None:
        device = torch.device(device.type, torch.npu.current_device())
    kernel = TopKTopPKernel._by_device.get(device)
    try:
        from vllm_ascend.ops.tilelang.top_k_top_p import supports_vocab_size
    except ModuleNotFoundError as exc:
        if exc.name not in {"tile_kernels", "tilelang", "tilelang.ascend", "tilelang.ascend.language"}:
            raise
        TopKTopPKernel._by_device.pop(device, None)
        return None
    if not supports_vocab_size(vocab_size):
        TopKTopPKernel._by_device.pop(device, None)
        return None
    if kernel is None or kernel.vocab_size != vocab_size:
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
    kernel = TopKTopPKernel._by_device.get(logits.device)
    if kernel is None or logits.ndim != 2 or logits.dtype != torch.float32 or logits.shape[1] != kernel.vocab_size:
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
    # MRv2 samples eagerly. Only tracing and tensor subclasses (including
    # FakeTensor) need the dispatcher boundary around the mutable cache.
    if torch.compiler.is_compiling() or type(logits) is not torch.Tensor:
        return torch.ops.vllm_ascend.tilelang_top_k_top_p.default(logits, top_k, top_p)
    return kernel(logits, top_k, top_p)


@torch.library.custom_op("vllm_ascend::tilelang_top_k_top_p", mutates_args=())
def _tilelang_top_k_top_p(logits: torch.Tensor, top_k: torch.Tensor | None, top_p: torch.Tensor | None) -> torch.Tensor:
    kernel = TopKTopPKernel._by_device[logits.device]
    if logits.shape[1] != kernel.vocab_size:
        raise RuntimeError("TileLang sampling vocabulary changed after tracing.")
    return kernel(logits, top_k, top_p)


@_tilelang_top_k_top_p.register_fake
def _tilelang_top_k_top_p_fake(
    logits: torch.Tensor, top_k: torch.Tensor | None, top_p: torch.Tensor | None
) -> torch.Tensor:
    return logits.new_empty(logits.shape)
