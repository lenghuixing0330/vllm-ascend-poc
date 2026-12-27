# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared TileLang building blocks for the pure top-p kernels."""

from functools import cache
from typing import Any

import tile_kernels  # type: ignore[import-not-found]
import tilelang
import tilelang.ascend.language as T

VECTOR_WIDTH = 64
FP32_BITS = 32
FP32_BYTES = 4
UINT16_BYTES = 2
SCALAR_BUFFER_ELEMENTS = 8
SCAN_STEPS = VECTOR_WIDTH.bit_length() - 1
SEARCH_BITS_PER_ROUND = 2
MAX_SEARCH_ROUNDS = FP32_BITS // SEARCH_BITS_PER_ROUND
DEFAULT_CHUNK_ELEMENTS = 8192
MAX_PIPELINE_STAGES = 4
MAX_PREFIX_COUNT = (1 << (UINT16_BYTES * 8)) - 1
FLOAT_ABS_MASK = 0x7FFFFFFF
COUNT_BOUND_MARGIN = 2.0
SCALAR_STATE_BUFFERS = 9


@cache
def _ub_layout(vocab_size: int) -> tuple[int, int, int, int]:
    """Return (chunk, pipeline stages, required and available UB bytes)."""
    chunk = min(DEFAULT_CHUNK_ELEMENTS, max(VECTOR_WIDTH, tilelang.next_power_of_2(vocab_size)))
    fixed = SCALAR_STATE_BUFFERS * SCALAR_BUFFER_ELEMENTS * FP32_BYTES + chunk * UINT16_BYTES
    stage = chunk * FP32_BYTES
    available = tile_kernels.get_max_ub_per_vector_core(use_simt=True)
    stages = min(MAX_PIPELINE_STAGES, (available - fixed) // stage)
    return chunk, stages, fixed + stages * stage, available


def supports_vocab_size(vocab_size: int) -> bool:
    """Whether one pipeline stage of a row fits in the vector-core UB."""
    return vocab_size >= VECTOR_WIDTH and vocab_size % VECTOR_WIDTH == 0 and _ub_layout(vocab_size)[1] >= 1


@T.macro
def inclusive_scan(dtype: Any, buf_ub: T.Buffer, n_aligned: T.int32) -> None:
    packed_counts = dtype == T.int32 and buf_ub.dtype == T.uint16
    mask = T.simd.pset(FP32_BITS)
    zero_vec = T.simd.vdup(T.cast(0, dtype), dtype, mask)
    carry_vec = T.simd.alloc_local((1,), dtype)
    carry_vec[0] = zero_vec
    base_idx_vec = T.simd.vci(0, "int32", "INC_ORDER")
    index_vecs = T.simd.alloc_local((SCAN_STEPS,), "int32")
    keep_masks = T.simd.alloc_local((SCAN_STEPS,), "bool")
    for i in T.unroll(SCAN_STEPS, explicit=True):
        distance = 1 << i
        index_vecs[i] = T.simd.vadds(base_idx_vec, T.int32(-distance), mask)
        keep_masks[i] = T.simd.vcmps(base_idx_vec, distance, mask, "ge")
    for group in T.serial(n_aligned // VECTOR_WIDTH):
        base = group * VECTOR_WIDTH
        scan_vecs = T.simd.alloc_local((SCAN_STEPS + 1,), dtype)
        scan_vecs[0] = (
            T.reinterpret("int32x64", T.simd.vld(buf_ub[base], "UNPK_B16"))
            if packed_counts
            else T.simd.vld(buf_ub[base])
        )
        for i in T.unroll(SCAN_STEPS, explicit=True):
            shuffled_vec = T.simd.vselr(scan_vecs[i], index_vecs[i])
            shifted_vec = T.simd.vsel(shuffled_vec, zero_vec, keep_masks[i])
            scan_vecs[i + 1] = T.simd.vadd(scan_vecs[i], shifted_vec, mask)
        scan_vecs[SCAN_STEPS] = T.simd.vadd(scan_vecs[SCAN_STEPS], carry_vec[0], mask)
        T.simd.vsts(
            buf_ub[base],
            scan_vecs[SCAN_STEPS],
            mask,
            "PK_B32" if packed_counts else "NORM_B32",
        )
        carry_vec[0] = T.simd.vdupv(scan_vecs[SCAN_STEPS], mask, "POS_HIGHEST")

def make_top_p_only_macros(acc_groups: int):
    """Build the macros shared by the single-block and split top-p kernels."""
    ACC_GROUPS = acc_groups
    VL = VECTOR_WIDTH

    @T.macro
    def load_logits_chunk(
        logits: T.Buffer,
        row: T.int64,
        chunk_base: T.int32,
        length: T.int32,
        work_ub: T.Buffer,
    ) -> None:
        T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])

    @T.macro
    def make_thresholds(raw_quartiles: T.Buffer, thresholds: T.Buffer) -> None:
        for j in T.unroll(4, explicit=True):
            key = raw_quartiles[j]
            magnitude = T.if_then_else(key < 0, -key, key)
            value = T.reinterpret("float32", magnitude)
            thresholds[j] = T.if_then_else(key < 0, -value, value)

    @T.macro
    def accumulate_top_p_stats(
        offset_elems: T.int32,
        num_vecs: T.int32,
        work_ub: T.Buffer,
        stats_ub: T.Buffer,
        masses_ub: T.Buffer,
    ) -> None:
        with T.SimdVF():
            full = T.simd.pset(FP32_BITS)
            one = T.simd.pset(FP32_BITS, "PAT_VL1")
            max_value = T.simd.vld(stats_ub[0], "BRC_B32")
            zero = T.simd.vdup(0.0, T.float32, full)
            mass = T.simd.alloc_local((ACC_GROUPS,), T.float32)
            for a in T.unroll(ACC_GROUPS, explicit=True):
                mass[a] = zero
            for group in T.serial(num_vecs // ACC_GROUPS):
                for a in T.unroll(ACC_GROUPS, explicit=True):
                    values = T.simd.vld(work_ub[offset_elems + (group * ACC_GROUPS + a) * VL])
                    eligible = T.simd.alloc_var(T.bool)
                    eligible = T.simd.vcmps(values, T.float32(float("-inf")), full, "ne")
                    shifted = T.simd.vsub(values, max_value, full)
                    weights = T.simd.alloc_var(T.float32)
                    weights = T.simd.vexp(shifted, eligible)
                    weights = T.simd.vsel(weights, zero, eligible)
                    mass[a] = T.simd.vadd(mass[a], weights, full)
            if ACC_GROUPS == 2:
                mass[0] = T.simd.vadd(mass[0], mass[1], full)
            prev = T.simd.vld(masses_ub[0], "BRC_B32")
            offset = T.simd.vld(stats_ub[2], "BRC_B32")
            addend = T.simd.vsub(T.simd.vcadd(mass[0], full), offset, full)
            total = T.simd.vadd(prev, addend, full)
            lost = T.simd.vsub(T.simd.vsub(total, prev, full), addend, full)
            T.simd.vsts(stats_ub[2], lost, one, "ONEPT_B32")
            T.simd.vsts(masses_ub[0], total, one, "ONEPT_B32")

    @T.macro
    def accumulate_top_p_masses(
        offset_elems: T.int32,
        num_vecs: T.int32,
        include_count_bound: T.bool,
        quartiles_ub: T.Buffer,
        work_ub: T.Buffer,
        stats_ub: T.Buffer,
        masses_ub: T.Buffer,
    ) -> None:
        with T.SimdVF():
            full = T.simd.pset(FP32_BITS)
            one = T.simd.pset(FP32_BITS, "PAT_VL1")
            masses = T.simd.alloc_local((3, ACC_GROUPS), T.float32)
            count_bound_mass = T.simd.alloc_local((ACC_GROUPS,), T.float32)
            pred = T.simd.alloc_local((4,), T.bool)
            quartiles = T.simd.alloc_local((4,), T.float32)
            for a in T.unroll(ACC_GROUPS, explicit=True):
                count_bound_mass[a] = T.simd.vdup(0.0, T.float32, full)
            for j in T.unroll(3, explicit=True):
                for a in T.unroll(ACC_GROUPS, explicit=True):
                    masses[j, a] = T.simd.vdup(0.0, T.float32, full)
            for j in T.unroll(4, explicit=True):
                quartiles[j] = T.simd.vld(quartiles_ub[j], "BRC_B32")
            maximum = T.simd.vld(stats_ub[0], "BRC_B32")
            for group in T.serial(num_vecs // ACC_GROUPS):
                for a in T.unroll(ACC_GROUPS, explicit=True):
                    values = T.simd.vld(work_ub[offset_elems + (group * ACC_GROUPS + a) * VL])
                    weights = T.simd.alloc_var(T.float32)
                    weights = T.simd.vexp(T.simd.vsub(values, maximum, full), full)
                    for j in T.unroll(3, explicit=True):
                        pred[j] = T.simd.vcmp(values, quartiles[j], full, "lt")
                        masses[j, a] = T.simd.vadd(masses[j, a], weights, pred[j], "MODE_MERGING")
                    if include_count_bound:
                        pred[3] = T.simd.vcmp(values, quartiles[3], full, "lt")
                        count_bound_mass[a] = T.simd.vadd(
                            count_bound_mass[a], weights, pred[3], "MODE_MERGING"
                        )
            for j in T.unroll(3, explicit=True):
                if ACC_GROUPS == 2:
                    masses[j, 0] = T.simd.vadd(masses[j, 0], masses[j, 1], full)
                # Compensate the reduction across chunks, outside the vocabulary loop.
                prev = T.simd.vld(masses_ub[3 + j], "BRC_B32")
                offset = T.simd.vld(stats_ub[3 + j], "BRC_B32")
                addend = T.simd.vsub(T.simd.vcadd(masses[j, 0], full), offset, full)
                total = T.simd.vadd(prev, addend, full)
                lost = T.simd.vsub(T.simd.vsub(total, prev, full), addend, full)
                T.simd.vsts(stats_ub[3 + j], lost, one, "ONEPT_B32")
                T.simd.vsts(masses_ub[3 + j], total, one, "ONEPT_B32")
            if include_count_bound:
                if ACC_GROUPS == 2:
                    count_bound_mass[0] = T.simd.vadd(count_bound_mass[0], count_bound_mass[1], full)
                prev = T.simd.vld(masses_ub[7], "BRC_B32")
                offset = T.simd.vld(stats_ub[6], "BRC_B32")
                addend = T.simd.vsub(T.simd.vcadd(count_bound_mass[0], full), offset, full)
                total = T.simd.vadd(prev, addend, full)
                lost = T.simd.vsub(T.simd.vsub(total, prev, full), addend, full)
                T.simd.vsts(stats_ub[6], lost, one, "ONEPT_B32")
                T.simd.vsts(masses_ub[7], total, one, "ONEPT_B32")

    @T.macro
    def build_top_p_mask(
        logits: T.Buffer,
        row: T.int64,
        chunk_base: T.int32,
        length: T.int32,
        work_ub: T.Buffer,
        boundary: T.float32,
        remaining: T.int32,
        count_prefix_ub: T.Buffer,
        counts_ub: T.Buffer,
    ) -> None:
        T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])
        with T.SimdVF():
            full = T.simd.pset(FP32_BITS)
            one = T.simd.pset(FP32_BITS, "PAT_VL1")
            zero_i32 = T.simd.vdup(0, T.int32, full)
            one_i32 = T.simd.vdup(1, T.int32, full)
            boundary_vec = T.simd.vdup(boundary, T.float32, full)
            count_vec = T.simd.alloc_var(T.int32)
            count_vec = zero_i32
            for vector in T.serial(length // VL):
                base = vector * VL
                raw_logits = T.simd.vld(work_ub[base])
                equal = T.simd.vcmp(raw_logits, boundary_vec, full, "eq")
                T.simd.vsts(
                    count_prefix_ub[base],
                    T.simd.vsel(one_i32, zero_i32, equal),
                    full,
                    "PK_B32",
                )
                count_vec = T.simd.vadd(count_vec, one_i32, equal, "MODE_MERGING")
            T.simd.vsts(counts_ub[0], T.simd.vcadd(count_vec, full), one, "ONEPT_B32")

        with T.SimdVF():
            full = T.simd.pset(FP32_BITS)
            # Equal-value modes: discard all, keep all, keep a high-ID suffix.
            chunk_state = T.alloc_var(T.int32, 1)
            chunk_state = T.Select(
                remaining <= 0,
                0,
                T.Select(remaining >= counts_ub[0], 1, 2),
            )
            if chunk_state == 2:
                inclusive_scan(T.int32, count_prefix_ub, length)
                T.simd.mem_bar("VST_VLD")
            boundary_vec = T.simd.vdup(boundary, T.float32, full)
            neg_inf_vec = T.simd.vdup(T.float32(float("-inf")), T.float32, full)
            # Chunks are visited from the highest token IDs down, so the
            # remaining quota keeps the highest-ID boundary ties.
            cutoff_vec = T.simd.vdup(counts_ub[0] - remaining, T.int32, full)
            for vector in T.serial(length // VL):
                base = vector * VL
                raw_logits = T.simd.vld(work_ub[base])
                above = T.simd.vcmp(raw_logits, boundary_vec, full, "gt")
                equal = T.simd.vcmp(raw_logits, boundary_vec, full, "eq")
                keep = T.simd.alloc_var(T.bool)
                if chunk_state == 1:
                    keep = T.simd.vcmp(raw_logits, boundary_vec, full, "ge")
                elif chunk_state == 2:
                    rank = T.reinterpret(
                        "int32x64",
                        T.simd.vld(count_prefix_ub[base], "UNPK_B16"),
                    )
                    keep = T.simd.vor(  # codespell:ignore vor
                        above,
                        T.simd.vand(equal, T.simd.vcmp(rank, cutoff_vec, full, "gt"), full),
                        full,
                    )
                else:
                    keep = above
                T.simd.vsts(work_ub[base], T.simd.vsel(raw_logits, neg_inf_vec, keep), full)
        counts_ub[1] = T.max(0, remaining - counts_ub[0])

    return (
        load_logits_chunk,
        make_thresholds,
        accumulate_top_p_stats,
        accumulate_top_p_masses,
        build_top_p_mask,
    )
