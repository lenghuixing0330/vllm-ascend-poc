# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from DeepInfer and vllm-ascend PR #25407.
# The TileLang DSL uses tensor constructors as parameter annotations.
# mypy: disable-error-code=valid-type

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
DEFAULT_CHUNK_ELEMENTS = 8192
SIMT_THREADS = 2048
RADIX_BINS = 256
RADIX_LEVELS = 4


@cache
def _ub_layout(vocab_size: int) -> tuple[int, int, int]:
    """Return (chunk, required bytes, available bytes).

    The kernel keeps only fixed-size radix histograms between passes, so the
    UB budget does not grow with the vocabulary or with the requested k.
    """
    chunk = min(DEFAULT_CHUNK_ELEMENTS, max(VECTOR_WIDTH, tilelang.next_power_of_2(vocab_size)))
    required = (
        3 * chunk * FP32_BYTES  # work, bin index and weight staging
        + chunk * UINT16_BYTES  # tie prefix counts
        + 4 * RADIX_BINS * FP32_BYTES  # count/mass histograms and partial copies
        + 2 * SCALAR_BUFFER_ELEMENTS * FP32_BYTES
        + 512
    )
    available = tile_kernels.get_max_ub_per_vector_core(use_simt=True)
    return chunk, required, available


def supports_vocab_size(vocab_size: int) -> bool:
    """Whether the fixed-size radix workspace fits in the vector-core UB."""
    if vocab_size < VECTOR_WIDTH or vocab_size % VECTOR_WIDTH != 0:
        return False
    _, required, available = _ub_layout(vocab_size)
    return required <= available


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


def make_top_k_top_p_jit():
    """Give each worker its own lazy factory and native call cache."""
    return tilelang.jit(
        target="ascend",
        execution_backend="tvm_ffi",
        pass_configs={
            tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        },
    )(_build_top_k_top_p)


def split_count(num_rows: int, vocab_size: int) -> int:
    """Choose how many blocks split one row while keeping the grid <= 64."""
    chunk, _, _ = _ub_layout(vocab_size)
    n_chunks = (vocab_size + chunk - 1) // chunk
    return max(1, min(8, 64 // num_rows, n_chunks))


def workspace_bins(num_rows: int, vocab_size: int) -> int:
    """Width of the per-(row, split) histogram workspace.

    ``splits == 1`` never merges partial histograms and keeps the 256-bin layout.
    ``splits > 1`` uses the wide 4096-bin top-p histogram.
    """
    return RADIX_BINS if split_count(num_rows, vocab_size) == 1 else 4096


def _build_top_k_top_p(vocab_size: int, has_top_p: bool, has_top_k: bool, splits: int = 1) -> Any:
    """Apply top-k followed by renormalized top-p by radix selection.

    Both filters are the same weighted selection problem over a monotone
    uint32 key: find the boundary key by descending/ascending cumulative
    count (top-k) or cumulative weight (top-p).  Four 8-bit radix levels
    resolve any FP32 key exactly, independent of k and the vocabulary size.
    """
    assert vocab_size >= VECTOR_WIDTH and vocab_size % VECTOR_WIDTH == 0

    num_rows = T.dynamic("num_rows")
    logits_stride = T.dynamic("logits_stride")
    p_stride = T.dynamic("p_stride") if has_top_p else 1
    k_stride = T.dynamic("k_stride") if has_top_k else 1
    output_stride = T.dynamic("output_stride")

    VL = VECTOR_WIDTH
    BD, _, _ = _ub_layout(vocab_size)
    N_CHUNKS = T.ceildiv(vocab_size, BD)
    # Split a row across S blocks when the batch leaves vector cores idle.
    # S > 1 only happens for num_rows * S <= 64, so the cross-block sync flag
    # is always consumed by resident blocks.
    SPLITS = splits
    _N_CHUNKS_PY = (vocab_size + BD - 1) // BD
    TOPP_BINS = 4096 if (SPLITS > 1 or (SPLITS == 1 and _N_CHUNKS_PY >= 8)) else RADIX_BINS
    WS_BINS = TOPP_BINS if SPLITS > 1 else RADIX_BINS

    @T.prim_func
    def _top_k_top_p(
        logits: T.StridedTensor((num_rows, vocab_size), (logits_stride, 1), T.float32),
        top_p: T.StridedTensor((num_rows,), (p_stride,), T.float32),
        top_k: T.StridedTensor((num_rows,), (k_stride,), T.int32),
        hist_i_ws: T.Tensor((num_rows, 16, WS_BINS), T.int32),
        hist_f_ws: T.Tensor((num_rows, 16, WS_BINS), T.float32),
        output: T.StridedTensor((num_rows, vocab_size), (output_stride, 1), T.float32),
    ) -> None:
        with T.Kernel(num_rows * SPLITS) as pid:
            row = pid // SPLITS
            part = pid % SPLITS
            work_ub = T.alloc_shared((BD,), T.float32)
            bin_ub = T.alloc_shared((BD,), T.int32)
            w_ub = T.alloc_shared((BD,), T.float32)
            count_prefix_ub = T.alloc_shared((BD,), T.uint16)
            hist_ub = T.alloc_shared((RADIX_BINS,), T.int32)
            mhist_ub = T.alloc_shared((TOPP_BINS,), T.float32)
            phist_ub = T.alloc_shared((TOPP_BINS,), T.int32)
            group_ub = T.alloc_shared((TOPP_BINS // 64,), T.float32)
            tmp_i_ub = T.alloc_shared((WS_BINS,), T.int32)
            tmp_f_ub = T.alloc_shared((WS_BINS,), T.float32)
            stats_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.float32)
            eq_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.int32)
            q_ub = T.alloc_shared((SCALAR_BUFFER_ELEMENTS,), T.int32)

            requested_top_p = T.alloc_var(T.float32, 1.0)
            requested_top_k = T.alloc_var(T.int32, vocab_size)
            if has_top_p:
                requested_top_p = top_p[row]
            if has_top_k:
                requested_top_k = top_k[row]
            top_p_active = has_top_p and requested_top_p < 1.0
            top_k_active = has_top_k and 0 < requested_top_k < vocab_size
            filter_active = top_p_active or top_k_active

            # ---- row maximum (needed by exp weights) ----
            with T.SimdVF():
                full = T.simd.pset(FP32_BITS)
                one = T.simd.pset(FP32_BITS, "PAT_VL1")
                T.simd.vsts(stats_ub[0], T.simd.vdup(T.float32(float("-inf")), T.float32, full), one, "ONEPT_B32")
            for ci in T.Pipelined(T.ceildiv(N_CHUNKS, SPLITS), num_stages=2):
                chunk = part + ci * SPLITS
                if chunk < N_CHUNKS:
                    chunk_base = chunk * BD
                    length = T.min(BD, vocab_size - chunk_base)
                    T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])
                    with T.SimdVF():
                        full = T.simd.pset(FP32_BITS)
                        one = T.simd.pset(FP32_BITS, "PAT_VL1")
                        local = T.simd.alloc_var(T.float32)
                        local = T.simd.vdup(T.float32(float("-inf")), T.float32, full)
                        for vector in T.serial(length // VL):
                            values = T.simd.vld(work_ub[vector * VL])
                            local = T.simd.vmax(local, values, full)
                        prev = T.simd.vld(stats_ub[0], "BRC_B32")
                        T.simd.vsts(
                            stats_ub[0],
                            T.simd.vmax(prev, T.simd.vcmax(local, full), full),
                            one,
                            "ONEPT_B32",
                        )
            T.device_assert(stats_ub[0] == stats_ub[0], "NaN logits are not supported")
            row_max = T.alloc_var(T.float32, stats_ub[0])
            if SPLITS > 1:
                T.copy(stats_ub[:1], hist_f_ws[row, part, 0:1])
                T.ascend_sync_inter_arrive("PIPE_MTE3", 4)
                T.ascend_sync_inter_wait("PIPE_MTE2", 4)
                T.ascend_pipe_barrier("PIPE_ALL")
                row_max = T.float32(float("-inf"))
                for s in T.serial(SPLITS):
                    row_max = T.max(row_max, hist_f_ws[row, s, 0])
                T.ascend_pipe_barrier("PIPE_ALL")
                T.ascend_sync_inter_arrive("PIPE_MTE3", 5)
                T.ascend_sync_inter_wait("PIPE_S", 5)

            # ---- top-k: count radix select over the monotone FP32 key ----
            tk_key = T.alloc_var(T.uint32, T.uint32(0))
            tk_val = T.alloc_var(T.float32, T.float32(float("-inf")))
            if top_k_active:
                remainder = T.alloc_var(T.int32, requested_top_k)
                prefix = T.alloc_var(T.uint32, T.uint32(0))
                acc = T.alloc_var(T.int32, 0)
                before = T.alloc_var(T.int32, 0)
                chosen = T.alloc_var(T.int32, 0)
                found = T.alloc_var(T.int32, 0)
                tk_done = T.alloc_var(T.int32, 0)
                for level in T.unroll(RADIX_LEVELS, explicit=True):
                    shift = 24 - level * 8
                    if tk_done == 0:
                        with T.SimdVF():
                            full = T.simd.pset(FP32_BITS)
                            zero_i = T.simd.vdup(0, T.int32, full)
                            for g in T.serial(RADIX_BINS // 64):
                                T.simd.vsts(hist_ub[g * 64], zero_i, full)
                        for ci in T.Pipelined(T.ceildiv(N_CHUNKS, SPLITS), num_stages=2):
                            chunk = part + ci * SPLITS
                            if chunk < N_CHUNKS:
                                chunk_base = chunk * BD
                                length = T.min(BD, vocab_size - chunk_base)
                                T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])
                                with T.SimdVF():
                                    full = T.simd.pset(FP32_BITS)
                                    m8 = T.simd.pset(8)
                                    m16 = T.simd.pset(16)
                                    h = T.simd.alloc_local((2,), T.uint16)
                                    zero16 = T.simd.vdup(0, T.uint16, m16)
                                    h[0] = zero16
                                    h[1] = zero16
                                    for vector in T.serial(length // VL):
                                        values = T.simd.vld(work_ub[vector * VL])
                                        u = T.reinterpret("uint32x64", values)
                                        sign = T.simd.vshrs(u, 31, full)
                                        flip = T.simd.vor(
                                            T.simd.vsub(T.simd.vdup(0, T.uint32, full), sign, full),
                                            T.simd.vdup(0x80000000, T.uint32, full),
                                            full,
                                        )
                                        key = T.simd.vxor(u, flip, full)
                                        byte = T.simd.vand(
                                            T.simd.vshrs(key, shift, full),
                                            T.simd.vdup(0xFF, T.uint32, full),
                                            full,
                                        )
                                        rep = T.simd.vor(byte, T.simd.vshls(byte, 8, full), full)
                                        rep = T.simd.vor(rep, T.simd.vshls(rep, 16, full), full)
                                        src = T.reinterpret("uint8x256", rep)
                                        if level == 0:
                                            T.simd.dhistv2(h[0], src, m8, 0)
                                            T.simd.dhistv2(h[1], src, m8, 1)
                                        else:
                                            high = T.simd.vshrs(key, shift + 8, full)
                                            match = T.simd.vcmp(
                                                high, T.simd.vdup(prefix, T.uint32, full), full, "eq"
                                            )
                                            mval = T.simd.vsel(
                                                T.simd.vdup(0x01010101, T.uint32, full),
                                                T.simd.vdup(0, T.uint32, full),
                                                match,
                                            )
                                            mact = T.simd.vcmps(
                                                T.reinterpret("uint8x256", mval), T.uint8(0), m8, "ne"
                                            )
                                            T.simd.dhistv2(h[0], src, mact, 0)
                                            T.simd.dhistv2(h[1], src, mact, 1)
                                    T.simd.vsts(
                                        hist_ub[0],
                                        T.simd.vadd(
                                            T.simd.vld(hist_ub[0]),
                                            T.reinterpret("int32x64", T.simd.vunpack(h[0], 0)),
                                            full,
                                        ),
                                        full,
                                    )
                                    T.simd.vsts(
                                        hist_ub[64],
                                        T.simd.vadd(
                                            T.simd.vld(hist_ub[64]),
                                            T.reinterpret("int32x64", T.simd.vunpack(h[0], 1)),
                                            full,
                                        ),
                                        full,
                                    )
                                    T.simd.vsts(
                                        hist_ub[128],
                                        T.simd.vadd(
                                            T.simd.vld(hist_ub[128]),
                                            T.reinterpret("int32x64", T.simd.vunpack(h[1], 0)),
                                            full,
                                        ),
                                        full,
                                    )
                                    T.simd.vsts(
                                        hist_ub[192],
                                        T.simd.vadd(
                                            T.simd.vld(hist_ub[192]),
                                            T.reinterpret("int32x64", T.simd.vunpack(h[1], 1)),
                                            full,
                                        ),
                                        full,
                                    )
                    if SPLITS > 1:
                        if tk_done == 0:
                            T.copy(hist_ub[:], hist_i_ws[row, part, 0:RADIX_BINS])
                        T.ascend_sync_inter_arrive("PIPE_MTE3", 4)
                        T.ascend_sync_inter_wait("PIPE_MTE2", 4)
                        if tk_done == 0:
                            with T.SimdVF():
                                full = T.simd.pset(FP32_BITS)
                                zero_i = T.simd.vdup(0, T.int32, full)
                                for g in T.serial(RADIX_BINS // 64):
                                    T.simd.vsts(hist_ub[g * 64], zero_i, full)
                            for s in T.serial(SPLITS):
                                T.copy(hist_i_ws[row, s, 0:RADIX_BINS], tmp_i_ub[:RADIX_BINS])
                                with T.SimdVF():
                                    full = T.simd.pset(FP32_BITS)
                                    for g in T.serial(RADIX_BINS // 64):
                                        T.simd.vsts(
                                            hist_ub[g * 64],
                                            T.simd.vadd(
                                                T.simd.vld(hist_ub[g * 64]),
                                                T.simd.vld(tmp_i_ub[g * 64]),
                                                full,
                                            ),
                                            full,
                                        )
                    if tk_done == 0:
                        acc = 0
                        before = 0
                        chosen = 0
                        found = 0
                        for i in T.serial(RADIX_BINS):
                            b = RADIX_BINS - 1 - i
                            c = hist_ub[b] >> 2
                            if found == 0:
                                if acc + c >= remainder:
                                    chosen = b
                                    before = acc
                                    found = 1
                                else:
                                    acc = acc + c
                        prefix = prefix * T.uint32(RADIX_BINS) + T.cast(chosen, T.uint32)
                        remainder = remainder - before
                        if (hist_ub[chosen] >> 2) == 1:
                            tk_key = prefix << T.cast(shift, T.uint32)
                            tk_done = 1
                    if SPLITS > 1:
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.ascend_sync_inter_arrive("PIPE_MTE3", 5)
                        T.ascend_sync_inter_wait("PIPE_S", 5)
                if tk_done == 0:
                    tk_key = prefix

                # keep all boundary ties: x >= the k-th largest logit
                tk_bits = T.if_then_else(
                    (tk_key & T.uint32(0x80000000)) != T.uint32(0),
                    tk_key & T.uint32(0x7FFFFFFF),
                    tk_key ^ T.uint32(0xFFFFFFFF),
                )
                tk_val = T.reinterpret("float32", tk_bits)

            # ---- top-p boundary by mass radix select ----
            boundary_val = T.alloc_var(T.float32, T.float32(float("-inf")))
            quota_val = T.alloc_var(T.int32, 0)

            if top_p_active:
                if requested_top_p <= 0.0:
                    boundary_val = row_max
                    quota_val = 1
                else:
                    # Only top-k eligible values participate in the weighted
                    # selection. k inactive => lower bound is the smallest key.
                    tk_effective = T.alloc_var(T.uint32, T.uint32(0))
                    if top_k_active:
                        tk_effective = tk_key
                    lowest = T.alloc_var(T.uint32, tk_effective)
                    rowmax_bits = T.reinterpret("uint32", row_max)
                    rowmax_key = T.if_then_else(
                        (rowmax_bits & T.uint32(0x80000000)) != T.uint32(0),
                        rowmax_bits ^ T.uint32(0xFFFFFFFF),
                        rowmax_bits | T.uint32(0x80000000),
                    )
                    highest = T.alloc_var(T.uint32, rowmax_key)
                    settled = T.alloc_var(T.int32, 0)
                    eq_val = T.alloc_var(T.int32, 0)
                    target = T.alloc_var(T.float32, 0.0)
                    acc_f = T.alloc_var(T.float32, 0.0)
                    chosen_f = T.alloc_var(T.int32, 0)
                    total_mass = T.alloc_var(T.float32, 0.0)
                    for level in T.unroll(3 if TOPP_BINS == 4096 else RADIX_LEVELS, explicit=True):
                        shift_p = T.alloc_var(T.uint32, T.uint32(0))
                        if settled == 0:
                            rng_v = T.alloc_var(T.uint32, highest - lowest)
                            sh_v = T.alloc_var(T.uint32, T.uint32(0))
                            for _ in T.serial(32):
                                if rng_v > T.uint32(TOPP_BINS - 1):
                                    rng_v = rng_v >> T.uint32(1)
                                    sh_v = sh_v + T.uint32(1)
                            shift_p = sh_v
                            with T.SimdVF():
                                full = T.simd.pset(FP32_BITS)
                                zero_f = T.simd.vdup(0.0, T.float32, full)
                                zero_i = T.simd.vdup(0, T.int32, full)
                                for g in T.serial(TOPP_BINS // 64):
                                    T.simd.vsts(mhist_ub[g * 64], zero_f, full)
                                    if shift_p == 0:
                                        T.simd.vsts(phist_ub[g * 64], zero_i, full)
                            low_bits_v = T.if_then_else(
                                lowest == T.uint32(0),
                                T.uint32(0xFF800000),
                                T.if_then_else(
                                    (lowest & T.uint32(0x80000000)) != T.uint32(0),
                                    lowest & T.uint32(0x7FFFFFFF),
                                    lowest ^ T.uint32(0xFFFFFFFF),
                                ),
                            )
                            low_val_v = T.reinterpret("float32", low_bits_v)
                            high_bits_v = T.if_then_else(
                                (highest & T.uint32(0x80000000)) != T.uint32(0),
                                highest & T.uint32(0x7FFFFFFF),
                                highest ^ T.uint32(0xFFFFFFFF),
                            )
                            high_val_v = T.reinterpret("float32", high_bits_v)
                            with T.SimtVF(threads=SIMT_THREADS):
                                for ci, i in T.Parallel(T.ceildiv(N_CHUNKS, SPLITS), BD):
                                    chunk = part + ci * SPLITS
                                    if chunk < N_CHUNKS:
                                        chunk_base = chunk * BD
                                        length = T.min(BD, vocab_size - chunk_base)
                                        if i < length:
                                            val = logits[row, chunk_base + i]
                                            u = T.reinterpret("uint32", val)
                                            flip = T.if_then_else(
                                                (u & T.uint32(0x80000000)) != T.uint32(0),
                                                T.uint32(0xFFFFFFFF),
                                                T.uint32(0x80000000),
                                            )
                                            key = u ^ flip
                                            if val >= low_val_v and val <= high_val_v and val != T.float32(float("-inf")):
                                                w = T.exp(val - row_max)
                                                diff = key - lowest
                                                b = T.cast(
                                                    (diff >> shift_p) & T.uint32(TOPP_BINS - 1),
                                                    T.int32,
                                                )
                                                T.atomic_add(mhist_ub[b], w)
                                                if shift_p == 0:
                                                    T.atomic_add(phist_ub[b], T.int32(1))
                                T.sync_threads()
                        if SPLITS > 1:
                            if settled == 0:
                                T.copy(mhist_ub[:], hist_f_ws[row, part, 0:TOPP_BINS])
                                if shift_p == 0:
                                    T.copy(phist_ub[:], hist_i_ws[row, part, 0:TOPP_BINS])
                            T.ascend_sync_inter_arrive("PIPE_MTE3", 4)
                            T.ascend_sync_inter_wait("PIPE_MTE2", 4)
                            if settled == 0:
                                with T.SimdVF():
                                    full = T.simd.pset(FP32_BITS)
                                    zero_f = T.simd.vdup(0.0, T.float32, full)
                                    zero_i = T.simd.vdup(0, T.int32, full)
                                    for g in T.serial(TOPP_BINS // 64):
                                        T.simd.vsts(mhist_ub[g * 64], zero_f, full)
                                        if shift_p == 0:
                                            T.simd.vsts(phist_ub[g * 64], zero_i, full)
                                for s in T.serial(SPLITS):
                                    T.copy(hist_f_ws[row, s, 0:TOPP_BINS], tmp_f_ub[:TOPP_BINS])
                                    with T.SimdVF():
                                        full = T.simd.pset(FP32_BITS)
                                        for g in T.serial(TOPP_BINS // 64):
                                            T.simd.vsts(
                                                mhist_ub[g * 64],
                                                T.simd.vadd(
                                                    T.simd.vld(mhist_ub[g * 64]),
                                                    T.simd.vld(tmp_f_ub[g * 64]),
                                                    full,
                                                ),
                                                full,
                                            )
                                    if shift_p == 0:
                                        T.copy(hist_i_ws[row, s, 0:TOPP_BINS], tmp_i_ub[:TOPP_BINS])
                                        with T.SimdVF():
                                            full = T.simd.pset(FP32_BITS)
                                            for g in T.serial(TOPP_BINS // 64):
                                                T.simd.vsts(
                                                    phist_ub[g * 64],
                                                    T.simd.vadd(
                                                        T.simd.vld(phist_ub[g * 64]),
                                                        T.simd.vld(tmp_i_ub[g * 64]),
                                                        full,
                                                    ),
                                                    full,
                                                )
                        if settled == 0:
                            with T.SimdVF():
                                full = T.simd.pset(FP32_BITS)
                                one = T.simd.pset(FP32_BITS, "PAT_VL1")
                                for g in T.serial(TOPP_BINS // 64):
                                    T.simd.vsts(
                                        group_ub[g],
                                        T.simd.vcadd(T.simd.vld(mhist_ub[g * 64]), full),
                                        one,
                                        "ONEPT_B32",
                                    )
                            if level == 0:
                                total_mass = 0.0
                                for g in T.serial(TOPP_BINS // 64):
                                    total_mass = total_mass + group_ub[g]
                                target = requested_top_p * total_mass
                            chosen_f = 0
                            found_f = T.alloc_var(T.int32, 0)
                            for i in T.serial(TOPP_BINS // 64):
                                g = TOPP_BINS // 64 - 1 - i
                                m = group_ub[g]
                                if found_f == 0:
                                    if acc_f + m >= target:
                                        chosen_f = g * 64
                                        found_f = 1
                                    else:
                                        acc_f = acc_f + m
                            if found_f == 1:
                                found_b = T.alloc_var(T.int32, 0)
                                for j in T.serial(64):
                                    b = chosen_f + 63 - j
                                    m = mhist_ub[b]
                                    if found_b == 0:
                                        if acc_f + m >= target:
                                            chosen_f = b
                                            found_b = 1
                                        else:
                                            acc_f = acc_f + m
                            if found_f == 1:
                                lowest = lowest + (T.cast(chosen_f, T.uint32) << shift_p)
                                highest = T.min(
                                    highest,
                                    lowest + (T.uint32(1) << shift_p) - T.uint32(1),
                                )
                                if shift_p == 0:
                                    eq_val = phist_ub[chosen_f]
                                    settled = 1
                            else:
                                settled = 1
                        if SPLITS > 1:
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.ascend_sync_inter_arrive("PIPE_MTE3", 5)
                            T.ascend_sync_inter_wait("PIPE_S", 5)

                    boundary_bits = T.if_then_else(
                        (lowest & T.uint32(0x80000000)) != T.uint32(0),
                        lowest & T.uint32(0x7FFFFFFF),
                        lowest ^ T.uint32(0xFFFFFFFF),
                    )
                    boundary_val = T.reinterpret("float32", boundary_bits)
                    with T.SimtVF(threads=1):
                        wb = T.exp(boundary_val - row_max)
                        raw = T.ceil((target - acc_f) / wb)
                        qq = T.max(1, T.min(eq_val, T.cast(raw, T.int32)))
                        q_ub[0] = qq
                    quota_val = q_ub[0]

            # ---- materialize ----
            if filter_active:
                if top_p_active:
                    if SPLITS == 1:
                        remaining = T.alloc_var(T.int32, quota_val)
                        for ci in T.Pipelined(N_CHUNKS, num_stages=2):
                            chunk = N_CHUNKS - 1 - ci
                            chunk_base = chunk * BD
                            length = T.min(BD, vocab_size - chunk_base)
                            T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])
                            with T.SimdVF():
                                full = T.simd.pset(FP32_BITS)
                                one = T.simd.pset(FP32_BITS, "PAT_VL1")
                                bv = T.simd.vdup(boundary_val, T.float32, full)
                                zero_i = T.simd.vdup(0, T.int32, full)
                                one_i = T.simd.vdup(1, T.int32, full)
                                eqv = T.simd.alloc_var(T.int32)
                                eqv = zero_i
                                for vector in T.serial(length // VL):
                                    values = T.simd.vld(work_ub[vector * VL])
                                    equal = T.simd.vcmp(values, bv, full, "eq")
                                    eqv = T.simd.vadd(eqv, one_i, equal, "MODE_MERGING")
                                T.simd.vsts(eq_ub[0], T.simd.vcadd(eqv, full), one, "ONEPT_B32")
                            eq_count = eq_ub[0]
                            take = T.min(T.max(remaining, 0), eq_count)
                            if take == eq_count:
                                with T.SimdVF():
                                    full = T.simd.pset(FP32_BITS)
                                    neg_vec = T.simd.vdup(T.float32(float("-inf")), T.float32, full)
                                    bv = T.simd.vdup(boundary_val, T.float32, full)
                                    for vector in T.serial(length // VL):
                                        values = T.simd.vld(work_ub[vector * VL])
                                        keep = T.simd.vcmp(values, bv, full, "ge")
                                        T.simd.vsts(
                                            work_ub[vector * VL],
                                            T.simd.vsel(values, neg_vec, keep),
                                            full,
                                        )
                            elif take <= 0:
                                with T.SimdVF():
                                    full = T.simd.pset(FP32_BITS)
                                    neg_vec = T.simd.vdup(T.float32(float("-inf")), T.float32, full)
                                    bv = T.simd.vdup(boundary_val, T.float32, full)
                                    for vector in T.serial(length // VL):
                                        values = T.simd.vld(work_ub[vector * VL])
                                        keep = T.simd.vcmp(values, bv, full, "gt")
                                        T.simd.vsts(
                                            work_ub[vector * VL],
                                            T.simd.vsel(values, neg_vec, keep),
                                            full,
                                        )
                            else:
                                with T.SimdVF():
                                    full = T.simd.pset(FP32_BITS)
                                    one = T.simd.pset(FP32_BITS, "PAT_VL1")
                                    bv = T.simd.vdup(boundary_val, T.float32, full)
                                    zero_i = T.simd.vdup(0, T.int32, full)
                                    one_i = T.simd.vdup(1, T.int32, full)
                                    for vector in T.serial(length // VL):
                                        values = T.simd.vld(work_ub[vector * VL])
                                        equal = T.simd.vcmp(values, bv, full, "eq")
                                        T.simd.vsts(
                                            count_prefix_ub[vector * VL],
                                            T.simd.vsel(one_i, zero_i, equal),
                                            full,
                                            "PK_B32",
                                        )
                                    inclusive_scan(T.int32, count_prefix_ub, length)
                                    T.simd.mem_bar("VST_VLD")
                                    neg_vec = T.simd.vdup(T.float32(float("-inf")), T.float32, full)
                                    cutoff = T.simd.vdup(eq_count - take, T.int32, full)
                                    for vector in T.serial(length // VL):
                                        values = T.simd.vld(work_ub[vector * VL])
                                        above = T.simd.vcmp(values, bv, full, "gt")
                                        equal = T.simd.vcmp(values, bv, full, "eq")
                                        rank = T.reinterpret(
                                            "int32x64",
                                            T.simd.vld(count_prefix_ub[vector * VL], "UNPK_B16"),
                                        )
                                        keep = T.simd.vor(
                                            above,
                                            T.simd.vand(
                                                equal,
                                                T.simd.vcmp(rank, cutoff, full, "gt"),
                                                full,
                                            ),
                                            full,
                                        )
                                        T.simd.vsts(
                                            work_ub[vector * VL],
                                            T.simd.vsel(values, neg_vec, keep),
                                            full,
                                        )
                            T.copy(work_ub[:length], output[row, chunk_base : chunk_base + length])
                            remaining = T.max(0, remaining - take)
                    else:
                        # SPLITS > 1: parallel top-p materialization. Each split
                        # counts boundary ties in its own chunks; one cross-block
                        # sync publishes the per-chunk counts. Quota is assigned
                        # from the highest chunk index down so higher token IDs
                        # still win boundary ties.
                        for ci in T.serial(T.ceildiv(N_CHUNKS, SPLITS)):
                            chunk = part + ci * SPLITS
                            if chunk < N_CHUNKS:
                                chunk_base = chunk * BD
                                length = T.min(BD, vocab_size - chunk_base)
                                T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])
                                with T.SimdVF():
                                    full = T.simd.pset(FP32_BITS)
                                    one = T.simd.pset(FP32_BITS, "PAT_VL1")
                                    bv = T.simd.vdup(boundary_val, T.float32, full)
                                    zero_i = T.simd.vdup(0, T.int32, full)
                                    one_i = T.simd.vdup(1, T.int32, full)
                                    eqv = T.simd.alloc_var(T.int32)
                                    eqv = zero_i
                                    for vector in T.serial(length // VL):
                                        values = T.simd.vld(work_ub[vector * VL])
                                        equal = T.simd.vcmp(values, bv, full, "eq")
                                        eqv = T.simd.vadd(eqv, one_i, equal, "MODE_MERGING")
                                    T.simd.vsts(eq_ub[0], T.simd.vcadd(eqv, full), one, "ONEPT_B32")
                                hist_i_ws[row, chunk // WS_BINS, chunk % WS_BINS] = eq_ub[0]
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.ascend_sync_inter_arrive("PIPE_MTE3", 4)
                        T.ascend_sync_inter_wait("PIPE_S", 4)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        for ci in T.serial(T.ceildiv(N_CHUNKS, SPLITS)):
                            chunk = part + ci * SPLITS
                            if chunk < N_CHUNKS:
                                chunk_base = chunk * BD
                                length = T.min(BD, vocab_size - chunk_base)
                                eq_count = hist_i_ws[row, chunk // WS_BINS, chunk % WS_BINS]
                                higher_eq = T.alloc_var(T.int32, 0)
                                for j in T.serial(N_CHUNKS):
                                    if j > chunk:
                                        higher_eq = higher_eq + hist_i_ws[
                                            row, j // WS_BINS, j % WS_BINS
                                        ]
                                take = T.min(T.max(quota_val - higher_eq, 0), eq_count)
                                T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])
                                if take == eq_count:
                                    with T.SimdVF():
                                        full = T.simd.pset(FP32_BITS)
                                        neg_vec = T.simd.vdup(T.float32(float("-inf")), T.float32, full)
                                        bv = T.simd.vdup(boundary_val, T.float32, full)
                                        for vector in T.serial(length // VL):
                                            values = T.simd.vld(work_ub[vector * VL])
                                            keep = T.simd.vcmp(values, bv, full, "ge")
                                            T.simd.vsts(
                                                work_ub[vector * VL],
                                                T.simd.vsel(values, neg_vec, keep),
                                                full,
                                            )
                                elif take <= 0:
                                    with T.SimdVF():
                                        full = T.simd.pset(FP32_BITS)
                                        neg_vec = T.simd.vdup(T.float32(float("-inf")), T.float32, full)
                                        bv = T.simd.vdup(boundary_val, T.float32, full)
                                        for vector in T.serial(length // VL):
                                            values = T.simd.vld(work_ub[vector * VL])
                                            keep = T.simd.vcmp(values, bv, full, "gt")
                                            T.simd.vsts(
                                                work_ub[vector * VL],
                                                T.simd.vsel(values, neg_vec, keep),
                                                full,
                                            )
                                else:
                                    with T.SimdVF():
                                        full = T.simd.pset(FP32_BITS)
                                        one = T.simd.pset(FP32_BITS, "PAT_VL1")
                                        bv = T.simd.vdup(boundary_val, T.float32, full)
                                        zero_i = T.simd.vdup(0, T.int32, full)
                                        one_i = T.simd.vdup(1, T.int32, full)
                                        for vector in T.serial(length // VL):
                                            values = T.simd.vld(work_ub[vector * VL])
                                            equal = T.simd.vcmp(values, bv, full, "eq")
                                            T.simd.vsts(
                                                count_prefix_ub[vector * VL],
                                                T.simd.vsel(one_i, zero_i, equal),
                                                full,
                                                "PK_B32",
                                            )
                                        inclusive_scan(T.int32, count_prefix_ub, length)
                                        T.simd.mem_bar("VST_VLD")
                                        neg_vec = T.simd.vdup(T.float32(float("-inf")), T.float32, full)
                                        cutoff = T.simd.vdup(eq_count - take, T.int32, full)
                                        for vector in T.serial(length // VL):
                                            values = T.simd.vld(work_ub[vector * VL])
                                            above = T.simd.vcmp(values, bv, full, "gt")
                                            equal = T.simd.vcmp(values, bv, full, "eq")
                                            rank = T.reinterpret(
                                                "int32x64",
                                                T.simd.vld(count_prefix_ub[vector * VL], "UNPK_B16"),
                                            )
                                            keep = T.simd.vor(
                                                above,
                                                T.simd.vand(
                                                    equal,
                                                    T.simd.vcmp(rank, cutoff, full, "gt"),
                                                    full,
                                                ),
                                                full,
                                            )
                                            T.simd.vsts(
                                                work_ub[vector * VL],
                                                T.simd.vsel(values, neg_vec, keep),
                                                full,
                                            )
                                T.copy(work_ub[:length], output[row, chunk_base : chunk_base + length])
                else:
                    # pure top-k (or top-p runtime-disabled)
                    for ci in T.Pipelined(T.ceildiv(N_CHUNKS, SPLITS), num_stages=2):
                        chunk = part + ci * SPLITS
                        if chunk < N_CHUNKS:
                            chunk_base = chunk * BD
                            length = T.min(BD, vocab_size - chunk_base)
                            T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])
                            with T.SimdVF():
                                full = T.simd.pset(FP32_BITS)
                                neg_vec = T.simd.vdup(T.float32(float("-inf")), T.float32, full)
                                tv = T.simd.vdup(tk_val, T.float32, full)
                                for vector in T.serial(length // VL):
                                    values = T.simd.vld(work_ub[vector * VL])
                                    keep = T.simd.vcmp(values, tv, full, "ge")
                                    T.simd.vsts(
                                        work_ub[vector * VL],
                                        T.simd.vsel(values, neg_vec, keep),
                                        full,
                                    )
                            T.copy(work_ub[:length], output[row, chunk_base : chunk_base + length])
            else:
                for ci in T.Pipelined(T.ceildiv(N_CHUNKS, SPLITS), num_stages=2):
                    chunk = part + ci * SPLITS
                    if chunk < N_CHUNKS:
                        chunk_base = chunk * BD
                        length = T.min(BD, vocab_size - chunk_base)
                        T.copy(logits[row, chunk_base : chunk_base + length], work_ub[:length])
                        T.copy(work_ub[:length], output[row, chunk_base : chunk_base + length])

    return _top_k_top_p
