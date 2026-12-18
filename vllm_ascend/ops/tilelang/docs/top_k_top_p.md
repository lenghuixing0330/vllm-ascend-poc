# Top-k / top-p filter

## Description

- **Function**. Filters each row of logits by top-k, top-p or both. The kernel
  copies retained scores and writes `-inf` at filtered positions. Model Runner V2
  samples eagerly outside the model forward graph, even with ACL Graph replay
  enabled. Sampling does not require `torch.compile`.
- **Formula**: With `m = max_j x_j` and `w_i = exp(x_i - m)`:
    - top-k keeps `A_k = {i : x_i >= theta_k}`, where `theta_k` is the largest
      threshold with `|A_k| >= k`; boundary ties are all kept.
    - For active top-p, let `S = sum_{i in A_k} w_i` and
      `D(t) = sum_{i in A_k, x_i < t} w_i`. The discard budget is
      `B = (1 - p) * S`. Choose the boundary logit `b` such that
      `D(b) <= B < D(b) + count(x_i == b) * exp(b - m)`.
      Keep all eligible tokens above `b`. From the boundary group discard
      `floor((B - D(b)) / exp(b - m))` tokens in increasing token ID order.
      For `p <= 0`, keep one maximum. For `p >= 1`, skip top-p.
    - `out_i = x_i` when `i` is kept, otherwise `-inf`.
- **Algorithm flow**. Each `T.Kernel(num_rows)` program owns one row. Vector
  instructions in `T.SimdVF` scan the row and a single `T.SimtVF` thread
  converts the tie quota to an integer when needed. The kernel needs no Cube
  operations, `T.dual_copy` or global workspace.
  1. Scan the row in pipelined chunks to find its maximum, a lower bound for
     negative logits, and the number of non-negative entries.
     With top-k enabled, at least four chunks and enough spare UB, the
     same pass can keep three values per lane per chunk. The first
     two vectors are contiguous per chunk. The third vectors follow them.
  2. For active top-k, search ordered FP32 logit keys by counting tokens at
     or above three trial thresholds per round. Negative logits use the
     monotone key `+inf_bits - |bits|`. For k=1 use the row maximum directly.
     Stop when a probe keeps exactly k tokens. Its threshold selects the
     same set as the k-th logit. If a tie spans the cut, no probe can keep
     exactly k, so the search continues and keeps every boundary tie.
     Let `U` be the largest fourth value across chunks and lanes. If more
     than k cached values exceed `U`, search the cache. Above `U` the
     counts are exact. At or below `U` both counts exceed k, so each probe
     makes the same decision, including the early exit. Otherwise search
     the full row.
  3. For active top-p, sum eligible weights and collect the mass below
     `-1`, `0` and `1` to narrow the initial search interval. Split the
     reduction across two accumulators when the chunk lengths allow it.
     Compensate FP32 rounding across chunks for the total and each search probe.
  4. Raise the lower bound to the top-k threshold if it is higher. This
     excludes no eligible weight. If the entire budget is smaller than one
     token's weight at this bound, skip the search. Otherwise probe three
     raw logit thresholds per round, for at most 16 rounds.
     Recompute weights to measure `D(t)` and compare it with `B`.
     Each chunk tracks its largest third value across lanes. When the
     top-k cut exceeds that value, normalization and probes read only
     the first two cached vectors of the chunk. This also handles k=1
     with multiple tied maxima. Adding two weights gives the same FP32
     sum in either order. The lane reduction and compensated chunk
     order stay unchanged. Only chunks that fail the test are rescanned.
     Using raw logits for comparisons preserves their order even if subtracting
     the row maximum rounds two distinct values to the same FP32 value.
  5. If the remaining budget at a lower bound cannot discard another eligible
     token, apply that bound directly. Otherwise compute the boundary quota
     and visit chunks from high token IDs to low. A chunk that needs only
     some of its ties uses a prefix scan to select the highest IDs.
  6. Choose the tie mask or the threshold once per output chunk, outside
     the vector loop. Copy retained logits verbatim and write `-inf` elsewhere.
- **Supported products**: 950PR&950DT Products

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `logits` | Input | Row-wise logits, one program per row | FP32 | 2D `[num_rows, vocab_size]`, stride(1) == 1 |
| `top_k` | Input | Per-row top-k; the argument may be `None`, which selects the `has_top_k=False` specialization. Values `<= 0` or `>= vocab_size` disable the filter for that row | INT32 | 1D `[num_rows]` |
| `top_p` | Input | Per-row top-p; `None` selects `has_top_p=False`. Values `>= 1` disable the filter for that row | FP32 | 1D `[num_rows]` |
| `output` | Output | Masked logits | FP32 | 2D `[num_rows, vocab_size]` |

## Constraints

- V2 configures the filter on the last pipeline stage of a non-pooling model.
  The device must expose `SUPPORT_TILELANG`. The worker needs `tilelang` with
  Ascend support, `tile_kernels` and the vLLM dispatcher (`HAS_TRITON`) with
  the Ascend overrides registered.
- The registered entry returns the original logits without a launch for zero
  rows or when both filters are absent. For a nonempty batch, the FP32 logits
  must match the configured vocabulary, a positive multiple of 64. They require
  `stride(1) == 1` and `stride(0) >= vocab_size`. Each supplied filter must
  have the dtype and shape above, a positive stride and the same device as
  the logits. The current NPU must match the worker device.
- NaNs are unsupported. A score of `-inf` has zero weight.
- If the wrapper is missing or the input does not match, `try_apply_top_k_top_p`
  returns `None`. The registered entry falls back to CANN when available and
  compatible. It uses PyTorch if `top_k` is not INT32 or `top_p` and the logits
  have different dtypes. A custom `mask_value` also uses PyTorch and preserves
  rows that were entirely `-inf`.
- On-chip budget: the chunk length is
  `BD = min(8192, max(64, next_power_of_2(vocab_size)))`, the mask costs
  `vocab_size / 4` bytes of UB (`vocab_size / 64 * 4` UINT32 words), and the
  pipeline depth is capped at two stages. Vocabulary sizes that do not fit one
  stage in UB are rejected during setup, so the caller falls back instead of
  compiling. Tie counts are packed into UINT16, so a chunk must not exceed
  65535 elements. Caching uses 768 bytes per chunk. Combined filtering
  also needs one FP32 bound per chunk, with the bound array rounded up
  to 32 bytes. Caching is disabled if it would reduce the pipeline depth
  or if top-k is absent.
- Reconfiguring the same device and vocabulary reuses the wrapper. Its cache
  keys are `(has_top_p, has_top_k)`. Row count, valid strides and sampling
  values remain dynamic.
- With `enable_jit_warmup` enabled, each sampling worker runs one FP32 row
  through the registered V2 entry for each mode still missing after profiling
  and generic warmup. This links the TVM host libraries before serving.
  All three modes share one stream synchronization during this step.
  With warmup disabled, each missing mode compiles on first use. In a
  standard vLLM 0.35 deployment, `--enforce-eager` also disables JIT warmup.
  To keep warmup while disabling forward graphs, set compilation mode and
  graph mode to `NONE` and leave JIT warmup enabled.
- Capturing the filter itself in an ACL Graph requires a prior real launch of
  that mode. Tracing and tensor subclasses such as FakeTensor use the
  `vllm_ascend::tilelang_top_k_top_p` custom op. Its fake implementation
  returns output metadata without launching the kernel or updating the
  worker's placeholder buffers.

## Origin and Differences

- **Origin**: Derived from the reference semantics of
  `vllm.v1.sample.ops.topk_topp_sampler.apply_top_k_top_p_pytorch` (sorted
  threshold plus tie handling) and from DeepInfer's sort-free partition search
  for top-p.
- **Differences**:
    - Both filters use a four-way search over ordered FP32 logit keys.
      The top-p search recomputes weights for each pass and skips the
      separate tie mask when a direct threshold suffices.
    - top-p boundary ties are resolved deterministically from the highest token
      IDs, whereas the reference leaves the order of equal values to
      `torch.sort`, which is not stable.
    - `top_p >= 1` and `top_k <= 0` are treated as disabled, matching the
      upstream skip logic.

## Test Cases

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/worker/v2/test_apply_top_k_top_p.py \
    tests/ut/ops/tilelang/test_top_k_top_p_sampler.py
pytest -sv tests/e2e/nightly/single_node/ops/tilelang/test_top_k_top_p.py
```

The CPU tests cover dispatch, empty batches, incompatible dtypes, custom
mask values, cache reuse, device binding and first-launch failures. The nightly suite skips other devices and fails on Ascend 950
if `tilelang` or `tile_kernels` is missing. It compares all three modes with
`torch_npu.npu_top_k_top_p` on FP32 logits. Cases cover vocabulary sizes of
64, 320, 1024 and 32768, extreme magnitudes, `-inf` rows and boundary ties.
Top-k must retain exactly the same IDs as CANN. For top-p, rounding can
move the cutoff. Each row may differ by at most three IDs or less than
0.5% of the IDs retained by CANN. The test rejects ID swaps and changes
between empty and nonempty sets. It checks every retained TileLang logit
against the input bit for bit. A multi-chunk test checks both cache limits
with multiple winners in one lane, including ties that expand beyond k.
A regression case checks the full mask for distinct logits that
round to the same shifted value and for a true tie.

The nightly tests check that warmup skips modes already run during profiling,
and cover lazy compilation, cache reuse and cold capture rejection.
They also capture the registered V2 entry on a non-default stream in each
mode, verify that TileLang ran, and replay inputs A, B and A at fixed
addresses. Each replay must match CANN exactly for these inputs.

## Example

In an initialized V2 worker, apply top-p alone to an FP32 logits batch
using the same registered entry as the sampler.

```python
from vllm.v1.worker.gpu.sample import states

top_p = logits.new_full((logits.shape[0],), 0.95)
masked = states.apply_top_k_top_p(logits, None, top_p)
```
