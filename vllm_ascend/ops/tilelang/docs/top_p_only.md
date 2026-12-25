# Pure top-p filter

## Description

- **Function**: Apply vLLM's top-p (nucleus) filter to every row of a logits
  matrix when the batch has no top-k filter (`top_k is None`). Filtered tokens
  become `-inf`; every kept logit is written back bit-for-bit. Unsupported
  inputs leave the existing CANN / PyTorch fallback in place.
- **Formula**: With `m = max_j x_j`, `w_i = exp(x_i - m)` and `S = sum_i w_i`,
  let `B = (1 - p) * S` for `0 < p < 1`. The boundary `b` is the largest logit
  whose strictly-below mass `D(b)` does not exceed `B`. All tokens with
  `x_i > b` are kept; from the boundary group keep
  `q = max(1, min(count(x_i == b), ceil((B - D(b)) / exp(b - m))))` tokens,
  taking the highest token IDs. `p <= 0` keeps one maximum; `p >= 1` disables
  top-p for that row.
- **Algorithm flow**: One `T.Kernel(num_rows)` block owns one row; there are no
  Cube operations, no split blocks, no workspace and no cross-core sync. A
  two-stage `T.Pipelined` chunk scan finds the row maximum and min(0,row min)
  and measures the mass below the FP32 landmarks `-1`, `0`, `1`. Top-p then
  searches a 32-bit ordered-logit-key interval with three quartile probes per
  round (two bits per round, at most 16 rounds). Each probe is one SIMD pass
  over the row; the search narrows the interval and stops when the remaining
  budget is smaller than one boundary token's weight. If the boundary is
  separated, a final pipelined pass applies a threshold comparison. Otherwise
  one SIMD pass per descending chunk counts the boundary ties, a
  `T.SimtVF(threads=1)` converts the quota to an integer, a prefix scan selects
  the highest token-ID suffix, and the masked chunk is written directly.
  Boundary-tie rows need no full-vocabulary mask buffer and no separate final
  output pass.
- **Supported products**: 950PR&950DT Products.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `logits` | Input | Row-wise logits; `stride(1) == 1`, `stride(0) >= vocab_size` | FP32 | 2D `[num_rows, vocab_size]` |
| `top_p` | Input | Per-row top-p; values `>= 1` disable the filter, `<= 0` keeps one maximum | FP32 | 1D `[num_rows]`, unit-stride view |
| `output` | Output | Masked logits, allocated by the wrapper; all kept values match the input bits | FP32 | 2D `[num_rows, vocab_size]` |

## Constraints

- `vocab_size >= 64` and `vocab_size % 64 == 0`; the row-local chunk size is
  `min(8192, max(64, next_power_of_2(vocab_size)))`. `supports_vocab_size`
  checks that one chunk and the scalar state fit in UB before a compile key is
  requested. Up to four pipeline stages are chosen from the remaining UB.
- `logits` must be FP32; any other dtype, a non-2D tensor, a non-unit inner
  stride, overlapping/non-dense rows, a wrong `top_p` dtype/shape/device or a
  missing owner makes `try_apply_top_p_only` return `None` without touching
  input or state. The caller then uses the existing CANN or PyTorch path.
- `-inf` logits are valid and receive zero weight. NaN logits fail
  `T.device_assert`. Boundary ties always use the highest token IDs, matching
  `torch_npu.npu_top_k_top_p` and the stable sorted reference.
- Compile key is `vocab_size` only. `num_rows`, row strides and the per-row
  `top_p` values remain dynamic. `TopPOnlyKernel` caches one lazy executor per
  device and vocabulary; a per-call mismatch with that vocabulary declines the
  call. The wrapper is shared across devices only through the
  `TopPOnlyKernel._by_device` map, which owns one instance per device.
- Eligibility is checked before use: Ascend 950 `SUPPORT_TILELANG` capability,
  TileLang + `tile_kernels` availability and registered triton override, then
  the FP32/shape/stride conditions above. The fallback path is reached exactly
  once when this check declines.
- No `JitWarmupRegistry` key is registered yet; the lazy factory is compiled on
  the first eager call. A missing specialization at ACL Graph capture is not
  supported by this wrapper (the caller's normal fallback still applies).
- The operator replaces only the `k is None` pure top-p call in
  `apply_top_k_top_p`. Top-k-only and top-k + top-p calls never enter this
  path.

## Origin and Differences

- **Origin**: the pure top-p path of vllm-ascend PR #26255, itself adapted from
  DeepInfer and vllm-ascend PR #25407's sort-free top-p search.
- **Differences**:
    - no top-k arguments, candidate cache, `has_top_k` branches, split blocks
      or workspace: this operator only implements pure top-p;
    - it replaces only the pure top-p path; combined filtering keeps the
      existing path untouched;
    - threshold probes work on ordered FP32 keys with quantile narrowing and
      preserve the CANN high-token-ID boundary-tie semantics.

## Measured results (Ascend 950, V=129280, p=0.95)

- After the boundary-tie output fusion and four-stage pipeline change
  (2026-12-26), a same-run 400-case msprof kernel-duration matrix
  (V=32000/129280/151936/248320 x zipf/normal/tail/bf16 x BS=1/8/64/256/512 x
  p=0.1/0.5/0.9/0.95/0.99, 3 seeds x 30 replays) against the original
  `top_p_only.py` gave median **1.027x** speedup and **348/400** cases faster.
  By distribution: bf16 1.043x, tail 1.042x, normal 1.012x, zipf 1.012x.
  The output masks were bit-identical to the original kernel on all 400
  configurations; the existing e2e (5 passed) and dispatch UT (13 passed)
  also passed.
- On the 108 `ds-topp` container, a same-run 4-distribution x 9-batch matrix
  against CANN and PR25858 gave a median P50 speedup of **2.25x over CANN**
  (31/36 cases faster) and **3.77x over PR25858** (36/36 cases faster).
  Accuracy versus CANN: 4 changed tokens over all 36 cases, max one per row,
  no row outside the 3-token / 0.5% tolerance. PR25858 itself had 5 changed
  tokens on the same inputs and 0 tolerance failures.
- Same-process A/B against the PR26255 pure-top-p path (V129 rows64 normal):
  152.12 -> 147.09 us (3.3% faster). At V129 rows64 the kernel is 1.42x faster
  than the split radix path (216.92 vs 153.18 us).
- The 108 image (torch 2.10) showed substantial run-to-run event-P50 noise on
  some seeds; absolute numbers should be re-measured on a quiet target
  environment. The relative CANN/25858 comparisons above come from one run on
  the same inputs.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/tilelang/test_top_p_only.py
```

The e2e test sweeps vocabularies 64/320/1024 and p values from `1e-4` to
`0.9999`, including extreme logit scales, `-inf` rows, fully tied rows, and the
raw-logit ordering case. It compares masks and retained FP32 bits with
`torch_npu.npu_top_k_top_p`; top-p permits at most three changed IDs or less
than 0.5% per row.

## Example

```python
from vllm_ascend.ops.tilelang.top_p_only_sampler import try_apply_top_p_only

masked = try_apply_top_p_only(logits, top_p)  # None -> caller falls back
if masked is None:
    masked = torch_npu.npu_top_k_top_p(logits, p=top_p)
```
