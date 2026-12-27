# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Pure top-p specialization of vllm-ascend PR #26255, which was adapted from
# DeepInfer and vllm-ascend PR #25407.
# The TileLang DSL uses tensor constructors as parameter annotations.
# mypy: disable-error-code=valid-type

from typing import Any

import tilelang
import tilelang.ascend.language as T

from vllm_ascend.ops.tilelang.top_p_only_common import (
    VECTOR_WIDTH,
    FP32_BITS,
    FP32_BYTES,
    SCALAR_BUFFER_ELEMENTS,
    MAX_SEARCH_ROUNDS,
    MAX_PREFIX_COUNT,
    FLOAT_ABS_MASK,
    COUNT_BOUND_MARGIN,
    _ub_layout,
    make_top_p_only_macros,
    supports_vocab_size,
)

# One 48-float workspace block per split: [0:16) search-mass ping-pong,
# [16:24) max/min partials, [24:32) total/compensation partials,
# [32:40) boundary-equal count. The rest pads records to 32-byte alignment.
SPLIT_GROUPS = 8
SPLIT_WORK_STRIDE = 48
SPLIT_PARTIAL_RECORD_FLOATS = 8
SPLIT_MAX_PARTIAL_OFFSET = 16
SPLIT_MIN_PARTIAL_OFFSET = 17
SPLIT_TOTAL_PARTIAL_OFFSET = 24
SPLIT_TOTAL_COMP_OFFSET = 25
SPLIT_TIE_COUNT_OFFSET = 32


SPLIT_CROSS_CORE_BARRIER_SOURCE = """
__aicore__ inline void tl_cross_core_barrier_4() {
  asc_sync_inter_arrive(PIPE_MTE3, 4);
  asc_sync_inter_wait(PIPE_MTE2, 4);
}
"""


def make_top_p_only_split_jit():
    """Give each worker its own lazy factory and native call cache."""
    return tilelang.jit(
        target="ascend",
        execution_backend="tvm_ffi",
        pass_configs={
            tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        },
    )(_build_pure_top_p_split)


def _build_pure_top_p_split(vocab_size: int, splits: int) -> Any:
    """Apply pure vLLM top-p sampling without sorting.

    Compare raw logits, accumulate only the mass below each threshold; the
    discard budget is (1 - p) * sum(finite weights). A deterministic
    high-token-ID suffix resolves a top-p boundary tie.
    """
    assert vocab_size >= VECTOR_WIDTH and vocab_size % VECTOR_WIDTH == 0

    num_rows = T.dynamic("num_rows")
    logits_stride = T.dynamic("logits_stride")
    p_stride = T.dynamic("p_stride")
    output_stride = T.dynamic("output_stride")

    VL = VECTOR_WIDTH
    BD, NUM_STAGES, required_ub_bytes, ub_bytes = _ub_layout(vocab_size)
    assert BD <= MAX_PREFIX_COUNT
    ACC_GROUPS = 2 if vocab_size % (2 * VL) == 0 else 1
    (
        load_logits_chunk,
        make_thresholds,
        accumulate_top_p_stats,
        accumulate_top_p_masses,
        build_top_p_mask,
    ) = make_top_p_only_macros(ACC_GROUPS)
    assert splits >= 2
    SEGMENT_ALIGN = ACC_GROUPS * VL
    SEGMENT_SIZE = ((vocab_size + splits - 1) // splits + SEGMENT_ALIGN - 1) // SEGMENT_ALIGN * SEGMENT_ALIGN
    SEGMENT_CHUNKS = (SEGMENT_SIZE + BD - 1) // BD
    assert SPLIT_TIE_COUNT_OFFSET < SPLIT_WORK_STRIDE
    assert NUM_STAGES >= 1, (
        f"pure top-p with {vocab_size=} needs {required_ub_bytes} bytes of UB for one stage, got {ub_bytes}"
    )
    assert required_ub_bytes + splits * SPLIT_WORK_STRIDE * FP32_BYTES <= ub_bytes, (
        f"pure top-p with {vocab_size=} needs "
        f"{required_ub_bytes + splits * SPLIT_WORK_STRIDE * FP32_BYTES} bytes incl. reduce_ub, "
        f"got {ub_bytes}"
    )


    @T.macro
    def count_boundary_equals(
        logits: T.Buffer,
        row: T.int64,
        chunk_base: T.int32,
        length: T.int32,
        work_ub: T.Buffer,
        boundary: T.float32,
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
                raw_logits = T.simd.vld(work_ub[vector * VL])
                equal = T.simd.vcmp(raw_logits, boundary_vec, full, "eq")
                count_vec = T.simd.vadd(count_vec, one_i32, equal, "MODE_MERGING")
            T.simd.vsts(counts_ub[0], T.simd.vcadd(count_vec, full), one, "ONEPT_B32")

    @T.prim_func
    def _pure_top_p(
        logits: T.StridedTensor(
            (num_rows, vocab_size),
            (logits_stride, 1),
            T.float32,
        ),
        top_p: T.StridedTensor((num_rows,), (p_stride,), T.float32),
        output: T.StridedTensor((num_rows, vocab_size), (output_stride, 1), T.float32),
        workspace: T.Tensor((num_rows * splits * SPLIT_WORK_STRIDE,), T.float32),
    ) -> None:
        with T.Kernel(num_rows * splits) as block:
            T.import_source(SPLIT_CROSS_CORE_BARRIER_SOURCE)
            row = block // splits
            part = block % splits
            seg_base = part * SEGMENT_SIZE
            seg_end = T.min(seg_base + SEGMENT_SIZE, vocab_size)
            work_ub = T.alloc_shared((BD,), T.float32)
            counts_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.int32)
            bounds_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.float32)
            quartiles_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.float32)
            masses_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.float32)
            search_bounds_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.int32)
            search_quartiles_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.int32)
            boundary_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.float32)
            # Top-p stats: row max, total compensation, three probe
            # compensations, and the true row minimum.
            stats_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.float32)
            count_prefix_ub = T.alloc_shared((BD,), T.uint16)
            reduce_ub = T.alloc_shared((splits * SPLIT_WORK_STRIDE,), T.float32)
            T.annotate_buffer_versions({work_ub: NUM_STAGES})
            wb = (row * splits + part) * SPLIT_WORK_STRIDE

            neg_inf = T.float32(float("-inf"))
            pos_inf = T.float32(float("inf"))
            requested_top_p = T.alloc_var(T.float32, 1.0)
            requested_top_p = top_p[row]
            # Disable top-p at p >= 1 to retain tokens whose exp weights underflow to zero.
            top_p_active = requested_top_p < 1.0
            need_final = T.alloc_var(T.bool, True)

            with T.SimdVF():
                full = T.simd.pset(FP32_BITS)
                one = T.simd.pset(FP32_BITS, "PAT_VL1")
                zero_f32 = T.simd.vdup(0.0, T.float32, full)
                zero_i32 = T.simd.vdup(0, T.int32, full)
                T.simd.vsts(stats_ub[0], zero_f32, one, "ONEPT_B32")
                T.simd.vsts(masses_ub[0], zero_f32, one, "ONEPT_B32")
                T.simd.vsts(counts_ub[1], zero_i32, one, "ONEPT_B32")
            stats_ub[0] = neg_inf
            stats_ub[7] = pos_inf
            # The global extrema provide an exact bracket for the ordered keys.
            # Each block scans only its owned chunks; partial extrema are merged
            # through the workspace so all blocks share the same global bracket.
            for kk in T.serial(SEGMENT_CHUNKS):
                chunk_base = seg_base + kk * BD
                length = T.min(BD, seg_end - chunk_base)
                if length > 0:
                    load_logits_chunk(logits, row, chunk_base, length, work_ub)
                    with T.SimdVF():
                        full = T.simd.pset(FP32_BITS)
                        one = T.simd.pset(FP32_BITS, "PAT_VL1")
                        previous_max = T.simd.vld(stats_ub[0], "BRC_B32")
                        chunk_min = T.simd.alloc_var(T.float32)
                        chunk_min = T.simd.vld(stats_ub[7], "BRC_B32")
                        chunk_max = T.simd.alloc_var(T.float32)
                        chunk_max = T.simd.vdup(neg_inf, T.float32, full)
                        for vector in T.serial(length // VL):
                            values = T.simd.vld(work_ub[vector * VL])
                            chunk_max = T.simd.vmax(chunk_max, values, full)
                            chunk_min = T.simd.vmin(chunk_min, values, full)
                        chunk_max = T.simd.vdupv(
                            T.simd.vcmax(chunk_max, full),
                            full,
                            "POS_LOWEST",
                        )
                        T.simd.vsts(stats_ub[7], T.simd.vcmin(chunk_min, full), one, "ONEPT_B32")
                        new_max = T.simd.vmax(previous_max, chunk_max, full)
                        T.simd.vsts(stats_ub[0], new_max, one, "ONEPT_B32")
            work_ub[0] = stats_ub[0]
            work_ub[1] = stats_ub[7]
            with T.Task():
                T.copy(
                    work_ub[:SPLIT_PARTIAL_RECORD_FLOATS],
                    workspace[
                        wb + SPLIT_MAX_PARTIAL_OFFSET : wb + SPLIT_MAX_PARTIAL_OFFSET + SPLIT_PARTIAL_RECORD_FLOATS
                    ],
                )
                T.evaluate(T.call_extern("handle", "tl_cross_core_barrier_4"))
            for ss in T.serial(splits):
                source_base = (row * splits + ss) * SPLIT_WORK_STRIDE
                ub_base = ss * SPLIT_WORK_STRIDE
                T.copy(
                    workspace[
                        source_base + SPLIT_MAX_PARTIAL_OFFSET : source_base
                        + SPLIT_MAX_PARTIAL_OFFSET
                        + SPLIT_PARTIAL_RECORD_FLOATS
                    ],
                    reduce_ub[
                        ub_base + SPLIT_MAX_PARTIAL_OFFSET : ub_base
                        + SPLIT_MAX_PARTIAL_OFFSET
                        + SPLIT_PARTIAL_RECORD_FLOATS
                    ],
                )
            with T.SimtVF(threads=1):
                global_max = T.alloc_var(T.float32, neg_inf)
                global_min = T.alloc_var(T.float32, pos_inf)
                for ss in T.serial(splits):
                    global_max = T.max(global_max, reduce_ub[ss * SPLIT_WORK_STRIDE + SPLIT_MAX_PARTIAL_OFFSET])
                    global_min = T.min(global_min, reduce_ub[ss * SPLIT_WORK_STRIDE + SPLIT_MIN_PARTIAL_OFFSET])
                stats_ub[0] = global_max
                stats_ub[7] = global_min
            T.device_assert(stats_ub[0] == stats_ub[0], "NaN logits are not supported")

            boundary_ub[0] = neg_inf
            # Group by raw logit. Use exp weights only to measure the
            # discarded tail. Mass slots hold the total, budget, lower
            # bound, three probes, and upper bound, respectively.
            stats_ub[2] = 0.0
            masses_ub[0] = 0.0
            for kk in T.serial(SEGMENT_CHUNKS):
                chunk_base = seg_base + kk * BD
                length = T.min(BD, seg_end - chunk_base)
                if length > 0:
                    load_logits_chunk(logits, row, chunk_base, length, work_ub)
                    accumulate_top_p_stats(0, length // VL, work_ub, stats_ub, masses_ub)
            work_ub[0] = masses_ub[0]
            work_ub[1] = stats_ub[2]
            with T.Task():
                T.copy(
                    work_ub[:SPLIT_PARTIAL_RECORD_FLOATS],
                    workspace[
                        wb + SPLIT_TOTAL_PARTIAL_OFFSET : wb
                        + SPLIT_TOTAL_PARTIAL_OFFSET
                        + SPLIT_PARTIAL_RECORD_FLOATS
                    ],
                )
                T.evaluate(T.call_extern("handle", "tl_cross_core_barrier_4"))
            for ss in T.serial(splits):
                source_base = (row * splits + ss) * SPLIT_WORK_STRIDE
                ub_base = ss * SPLIT_WORK_STRIDE
                T.copy(
                    workspace[
                        source_base + SPLIT_TOTAL_PARTIAL_OFFSET : source_base
                        + SPLIT_TOTAL_PARTIAL_OFFSET
                        + SPLIT_PARTIAL_RECORD_FLOATS
                    ],
                    reduce_ub[
                        ub_base + SPLIT_TOTAL_PARTIAL_OFFSET : ub_base
                        + SPLIT_TOTAL_PARTIAL_OFFSET
                        + SPLIT_PARTIAL_RECORD_FLOATS
                    ],
                )
            with T.SimtVF(threads=1):
                total = T.alloc_var(T.float32, 0.0)
                lost = T.alloc_var(T.float32, 0.0)
                prev = T.alloc_var(T.float32, 0.0)
                addend = T.alloc_var(T.float32, 0.0)
                for ss in T.serial(splits):
                    if ss * SEGMENT_SIZE < vocab_size:
                        addend = (
                            reduce_ub[ss * SPLIT_WORK_STRIDE + SPLIT_TOTAL_PARTIAL_OFFSET]
                            - reduce_ub[ss * SPLIT_WORK_STRIDE + SPLIT_TOTAL_COMP_OFFSET]
                            - lost
                        )
                        prev = total
                        total = prev + addend
                        lost = (total - prev) - addend
                masses_ub[0] = total
                stats_ub[2] = lost

            # At p=0 retain one maximum, even for very large tied rows.
            masses_ub[1] = T.if_then_else(
                requested_top_p <= 0.0, T.max(0.0, masses_ub[0] - 1.0), (1.0 - requested_top_p) * masses_ub[0]
            )
            # Ordered int32 keys cover both signs without a pivot.
            # Negative values use -abs(bits); both zero encodings map to 0.
            min_bits = T.reinterpret("int32", stats_ub[7])
            max_bits = T.reinterpret("int32", stats_ub[0])
            search_bounds_ub[0] = T.if_then_else(min_bits < 0, -(min_bits & FLOAT_ABS_MASK), min_bits)
            max_key = T.if_then_else(max_bits < 0, -(max_bits & FLOAT_ABS_MASK), max_bits)
            search_bounds_ub[1] = max_key + 1
            masses_ub[2] = 0.0
            masses_ub[6] = masses_ub[0]
            bounds_ub[0] = stats_ub[7]
            if requested_top_p <= 0.0:
                search_bounds_ub[0] = max_key
                bounds_ub[0] = stats_ub[0]
            with T.SimdVF():
                full = T.simd.pset(FP32_BITS)
                one = T.simd.pset(FP32_BITS, "PAT_VL1")
                pivot = T.simd.vld(bounds_ub[0], "BRC_B32")
                maximum = T.simd.vld(stats_ub[0], "BRC_B32")
                floor_weight = T.simd.vexp(T.simd.vsub(pivot, maximum, full), full)
                T.simd.vsts(bounds_ub[2], floor_weight, one, "ONEPT_B32")
            search_quartiles_ub[3] = search_bounds_ub[0]
            search_quartiles_ub[4] = 0
            with T.SimtVF(threads=1):
                if masses_ub[1] > 0.0:
                    count_bound = stats_ub[0] + T.log(
                        masses_ub[1] / T.float32(COUNT_BOUND_MARGIN * vocab_size)
                    )
                    count_bound_bits = T.reinterpret("int32", count_bound)
                    count_bound_key = T.if_then_else(
                        count_bound_bits < 0,
                        -(count_bound_bits & FLOAT_ABS_MASK),
                        count_bound_bits,
                    )
                    if count_bound_key > search_bounds_ub[0] and count_bound_key < search_bounds_ub[1]:
                        search_quartiles_ub[3] = count_bound_key
                        search_quartiles_ub[4] = 1
            # Stop if the discard budget cannot cover even one candidate at the floor.
            partition_done = T.alloc_var(T.bool, requested_top_p > 0.0 and masses_ub[0] <= 0.0)
            search_active = T.alloc_var(
                T.bool,
                top_p_active
                and not partition_done
                and T.cast(search_bounds_ub[1], T.int64) - T.cast(search_bounds_ub[0], T.int64) > 1,
            )
            for round_index in T.serial(MAX_SEARCH_ROUNDS):
                wslot = (round_index & 1) * 8
                if search_active:
                    with T.SimdVF():
                        full = T.simd.pset(FP32_BITS)
                        zero = T.simd.vdup(0.0, T.float32, full)
                        one = T.simd.pset(FP32_BITS, "PAT_VL1")
                        for j in T.unroll(3, explicit=True):
                            T.simd.vsts(masses_ub[3 + j], zero, one, "ONEPT_B32")
                            T.simd.vsts(stats_ub[3 + j], zero, one, "ONEPT_B32")
                        if search_quartiles_ub[4] != 0:
                            T.simd.vsts(masses_ub[7], zero, one, "ONEPT_B32")
                            T.simd.vsts(stats_ub[6], zero, one, "ONEPT_B32")
                    # A cross-zero key span may exceed INT32_MAX.
                    left = T.cast(search_bounds_ub[0], T.int64)
                    right = T.cast(search_bounds_ub[1], T.int64)
                    width = right - left
                    step = (width + 3) >> 2
                    quartile = left + step
                    search_quartiles_ub[0] = T.cast(quartile, T.int32)
                    search_quartiles_ub[1] = T.cast(quartile + step, T.int32)
                    search_quartiles_ub[2] = T.cast(right - step, T.int32)
                    make_thresholds(search_quartiles_ub, quartiles_ub)
                    if search_quartiles_ub[4] != 0:
                        for kk in T.serial(SEGMENT_CHUNKS):
                            chunk_base = seg_base + kk * BD
                            length = T.min(BD, seg_end - chunk_base)
                            if length > 0:
                                T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])
                                accumulate_top_p_masses(
                                    0,
                                    length // VL,
                                    True,
                                    quartiles_ub,
                                    work_ub,
                                    stats_ub,
                                    masses_ub,
                                )
                    else:
                        for kk in T.serial(SEGMENT_CHUNKS):
                            chunk_base = seg_base + kk * BD
                            length = T.min(BD, seg_end - chunk_base)
                            if length > 0:
                                T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])
                                accumulate_top_p_masses(
                                    0,
                                    length // VL,
                                    False,
                                    quartiles_ub,
                                    work_ub,
                                    stats_ub,
                                    masses_ub,
                                )
                with T.Task():
                    T.copy(masses_ub[0:8], workspace[wb + wslot : wb + wslot + 8])
                    T.evaluate(T.call_extern("handle", "tl_cross_core_barrier_4"))
                T.copy(
                    workspace[row * splits * SPLIT_WORK_STRIDE : (row + 1) * splits * SPLIT_WORK_STRIDE],
                    reduce_ub[: splits * SPLIT_WORK_STRIDE],
                )
                if search_active:
                    with T.SimtVF(threads=1):
                        a3 = T.alloc_var(T.float32, 0.0)
                        a4 = T.alloc_var(T.float32, 0.0)
                        a5 = T.alloc_var(T.float32, 0.0)
                        a7 = T.alloc_var(T.float32, 0.0)
                        for ss in T.serial(splits):
                            base_ss = ss * SPLIT_WORK_STRIDE + wslot
                            a3 = a3 + reduce_ub[base_ss + 3]
                            a4 = a4 + reduce_ub[base_ss + 4]
                            a5 = a5 + reduce_ub[base_ss + 5]
                            a7 = a7 + reduce_ub[base_ss + 7]
                        masses_ub[3] = a3
                        masses_ub[4] = a4
                        masses_ub[5] = a5
                        masses_ub[7] = a7
                    left_hit = masses_ub[3] <= masses_ub[1]
                    middle_hit = masses_ub[4] <= masses_ub[1]
                    right_hit = masses_ub[5] <= masses_ub[1]
                    search_bounds_ub[0] = T.if_then_else(
                        left_hit,
                        T.if_then_else(
                            middle_hit,
                            T.if_then_else(
                                right_hit,
                                search_quartiles_ub[2],
                                search_quartiles_ub[1],
                            ),
                            search_quartiles_ub[0],
                        ),
                        search_bounds_ub[0],
                    )
                    bounds_ub[0] = T.if_then_else(
                        left_hit,
                        T.if_then_else(
                            middle_hit,
                            T.if_then_else(right_hit, quartiles_ub[2], quartiles_ub[1]),
                            quartiles_ub[0],
                        ),
                        bounds_ub[0],
                    )
                    masses_ub[2] = T.if_then_else(
                        left_hit,
                        T.if_then_else(
                            middle_hit,
                            T.if_then_else(right_hit, masses_ub[5], masses_ub[4]),
                            masses_ub[3],
                        ),
                        masses_ub[2],
                    )
                    search_bounds_ub[1] = T.if_then_else(
                        left_hit,
                        T.if_then_else(
                            middle_hit,
                            T.if_then_else(
                                right_hit,
                                search_bounds_ub[1],
                                search_quartiles_ub[2],
                            ),
                            search_quartiles_ub[1],
                        ),
                        search_quartiles_ub[0],
                    )
                    masses_ub[6] = T.if_then_else(
                        left_hit,
                        T.if_then_else(
                            middle_hit,
                            T.if_then_else(right_hit, masses_ub[6], masses_ub[5]),
                            masses_ub[4],
                        ),
                        masses_ub[3],
                    )
                    if search_quartiles_ub[4] != 0:
                        if (
                            search_quartiles_ub[3] > search_bounds_ub[0]
                            and search_quartiles_ub[3] < search_bounds_ub[1]
                        ):
                            if masses_ub[7] <= masses_ub[1]:
                                search_bounds_ub[0] = search_quartiles_ub[3]
                                bounds_ub[0] = quartiles_ub[3]
                                masses_ub[2] = masses_ub[7]
                            else:
                                search_bounds_ub[1] = search_quartiles_ub[3]
                                masses_ub[6] = masses_ub[7]
                        search_quartiles_ub[4] = 0
                    with T.SimdVF():
                        full = T.simd.pset(FP32_BITS)
                        one = T.simd.pset(FP32_BITS, "PAT_VL1")
                        pivot = T.simd.vld(bounds_ub[0], "BRC_B32")
                        maximum = T.simd.vld(stats_ub[0], "BRC_B32")
                        floor_weight = T.simd.vexp(T.simd.vsub(pivot, maximum, full), full)
                        T.simd.vsts(bounds_ub[2], floor_weight, one, "ONEPT_B32")
                    # The remaining budget cannot remove any kept token.
                    slack = masses_ub[1] - masses_ub[2]
                    partition_done = slack >= 0.0 and slack < bounds_ub[2]
                    search_active = top_p_active and not partition_done and T.cast(
                        search_bounds_ub[1], T.int64
                    ) - T.cast(search_bounds_ub[0], T.int64) > 1
            if top_p_active:
                boundary_ub[0] = bounds_ub[0]
                if not partition_done:
                    need_final = False

            # Boundary ties consume the remaining quota from the highest token
            # IDs down. Exchange the boundary count per split and assign each
            # split its contiguous share of that quota.
            tie_path = top_p_active and not partition_done
            local_equal = T.alloc_var(T.int32, 0)
            if tie_path:
                for kk in T.serial(SEGMENT_CHUNKS):
                    chunk_base = seg_base + kk * BD
                    length = T.min(BD, seg_end - chunk_base)
                    if length > 0:
                        count_boundary_equals(
                            logits,
                            row,
                            chunk_base,
                            length,
                            work_ub,
                            bounds_ub[0],
                            counts_ub,
                        )
                        local_equal = local_equal + counts_ub[0]
            work_ub[0] = T.cast(local_equal, T.float32)
            with T.Task():
                T.copy(
                    work_ub[:SPLIT_PARTIAL_RECORD_FLOATS],
                    workspace[
                        wb + SPLIT_TIE_COUNT_OFFSET : wb
                        + SPLIT_TIE_COUNT_OFFSET
                        + SPLIT_PARTIAL_RECORD_FLOATS
                    ],
                )
                T.evaluate(T.call_extern("handle", "tl_cross_core_barrier_4"))
            if tie_path:
                for ss in T.serial(splits):
                    source_base = (row * splits + ss) * SPLIT_WORK_STRIDE
                    ub_base = ss * SPLIT_WORK_STRIDE
                    T.copy(
                        workspace[
                            source_base + SPLIT_TIE_COUNT_OFFSET : source_base
                            + SPLIT_TIE_COUNT_OFFSET
                            + SPLIT_PARTIAL_RECORD_FLOATS
                        ],
                        reduce_ub[
                            ub_base + SPLIT_TIE_COUNT_OFFSET : ub_base
                            + SPLIT_TIE_COUNT_OFFSET
                            + SPLIT_PARTIAL_RECORD_FLOATS
                        ],
                    )
                counts_ub[1] = 0
                if requested_top_p <= 0.0:
                    counts_ub[1] = 1
                elif bounds_ub[2] > 0.0:
                    with T.SimtVF(threads=1):
                        counts_ub[1] = T.max(
                            1, T.cast(T.ceil((masses_ub[6] - masses_ub[1]) / bounds_ub[2]), T.int32)
                        )
                with T.SimtVF(threads=1):
                    higher_count = T.alloc_var(T.int32, 0)
                    for ss in T.serial(splits):
                        if ss > part:
                            higher_count = higher_count + T.cast(
                                reduce_ub[ss * SPLIT_WORK_STRIDE + SPLIT_TIE_COUNT_OFFSET], T.int32
                            )
                    counts_ub[1] = T.min(
                        T.max(0, counts_ub[1] - higher_count),
                        T.cast(reduce_ub[part * SPLIT_WORK_STRIDE + SPLIT_TIE_COUNT_OFFSET], T.int32),
                    )
                for kk in T.serial(SEGMENT_CHUNKS):
                    # Within a split, consume boundary ties from high token
                    # IDs down to preserve the deterministic tie rule.
                    chunk_base = seg_base + (SEGMENT_CHUNKS - 1 - kk) * BD
                    chunk_len = T.min(BD, seg_end - chunk_base)
                    if chunk_len > 0:
                        build_top_p_mask(
                            logits,
                            row,
                            chunk_base,
                            chunk_len,
                            work_ub,
                            bounds_ub[0],
                            counts_ub[1],
                            count_prefix_ub,
                            counts_ub,
                        )
                        T.copy(work_ub[:chunk_len], output[row, chunk_base : chunk_base + chunk_len])
                T.device_assert(counts_ub[1] <= 0, "Top-p mask retained fewer boundary ties than requested")

            # Restore original logits and materialize the final masked logits.
            # Tie rows already wrote their output from build_top_p_mask.
            if need_final:
                for kk in T.serial(SEGMENT_CHUNKS):
                    chunk_base = seg_base + kk * BD
                    length = T.min(BD, seg_end - chunk_base)
                    if length > 0:
                        load_logits_chunk(logits, row, chunk_base, length, work_ub)
                        if top_p_active:
                            with T.SimdVF():
                                full = T.simd.pset(FP32_BITS)
                                neg_inf_vec = T.simd.vdup(neg_inf, T.float32, full)
                                threshold = T.simd.vld(boundary_ub[0], "BRC_B32")
                                for vector in T.serial(length // VL):
                                    values = T.simd.vld(work_ub[vector * VL])
                                    keep = T.simd.vcmp(values, threshold, full, "ge")
                                    T.simd.vsts(work_ub[vector * VL], T.simd.vsel(values, neg_inf_vec, keep), full)
                        T.copy(work_ub[:length], output[row, chunk_base : chunk_base + length])

    return _pure_top_p
