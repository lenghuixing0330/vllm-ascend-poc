# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional Ascend 950 TileLang kernels and worker-side integration."""

from importlib.util import find_spec

HAS_TILELANG = find_spec("tilelang") is not None


def supports_tilelang_top_k_top_p() -> bool:
    """Sampling needs both the V2 dispatcher and the Ascend TileLang runtime."""
    from vllm.triton_utils import HAS_TRITON

    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

    return (
        HAS_TRITON
        and HAS_TILELANG
        and get_current_hardware_profile().supports(HardwareCapability.SUPPORT_TILELANG)
        and find_spec("tile_kernels") is not None
    )
