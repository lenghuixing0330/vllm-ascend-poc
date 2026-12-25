# Top-k / top-p filter (radix-select)

## Description

- **Function**: Applies the sampling top-k and top-p mask to every row of the
  logits matrix in place of the sorted reference implementation. Filtered tokens
  become `-inf` so the following softmax assigns them zero probability.
  Unsupported inputs retain the aclnn or PyTorch fallback.
- **Formula**: With `m = max_j x_j` and `w_i = exp(x_i - m)`:
    - top-k keeps `A_k = {i : x_i >= theta_k}`, where `theta_k` is the exact
      k-th largest logit; boundary ties are all kept.
    - For active top-p, let `S = sum_{i in A_k} w_i` and
      `M(t) = sum_{i in A_k, x_i > t} w_i`. `b` is the largest logit such
      that `M(b) <= p*S`. All values above `b` are kept. From the boundary
      group, keep `q = max(1, min(count(x_i == b),
      ceil((p*S - M(b)) / exp(b - m))))` tokens, choosing the highest
      token IDs. For `p <= 0`, keep one maximum. For `p >= 1`, skip top-p.
    - `out_i = x_i` when `i` is kept, otherwise `-inf`.
- **Supported products**: 950PR&950DT Products.

## Algorithm

Both filters solve one weighted selection problem on a monotone 32-bit key.
For a float `x` with bit pattern `u`, the key is `u ^ 0xFFFFFFFF` when the sign
bit is set and `u | 0x80000000` otherwise. Numeric order of logits equals
unsigned order of keys.

- **top-k count radix**: A 256-bin histogram over the ordered keys is built
  four times (8 bits per level) with the SIMD `dhistv2` instruction. On each
  level the bin containing the k-th largest value is selected, and its prefix
  is appended. When a chosen bin contains exactly one candidate the search
  terminates early. The final key is the exact k-th largest logit; every
  boundary tie is kept.
- **top-p weighted radix**: The histogram holds `exp(x - m)` sums over the
  top-k-eligible values (all finite values if top-k is inactive). It uses
  4096 bins (three 12-bit levels) when `splits > 1` or the row has at least
  eight chunks, otherwise 256 bins (four 8-bit levels). One
  `T.SimtVF(threads=2048)` per level scans all chunks in parallel directly
  from global memory with the generic
  `T.Parallel(ceildiv(N_CHUNKS, splits), BD)` mapping. Only values inside the
  current key range contribute a weight; invalid finite-range candidates are
  skipped by decoded float thresholds (`valcmp`), so the ordered-key sign
  transform is computed only once. The level's boundaries are converted back to
  FP32 for the final comparison and quota calculation.
- **Split rows**: `splits = max(1, min(8, 64 // num_rows, N_CHUNKS))`.
  `splits == 1` needs no cross-block state. Otherwise partial histograms are
  written to a small `[rows, 16, workspace_bins]` workspace, the resident blocks
  synchronize, merge the partial histograms, and apply the same deterministic
  bin choice. The grid never exceeds 64 blocks while cross-block synchronization
  is used. `workspace_bins` is 256 for `splits == 1` and 4096 otherwise.
- **Boundary / tie materialization**: On the last level the same weighted pass
  also counts boundary-equal values in `phist_ub`. The quota is
  `max(1, min(eq, ceil((p*S - acc) / exp(b - m))))`; chunks are visited from
  high token IDs to low so the retained boundary tie set is deterministic.
  Top-k keeps all boundary ties. Rows with no active filter are copied verbatim
  to the output.
- **Pure top-p fast path**: for `top_k is None`, `top_p is not None`, and
  `num_rows >= 64`, the sampler uses the dedicated PR26255 sort-free kernel in
  `top_p_only.py`: one block per row, no workspace, quartile threshold probes in
  the ordered key space with slack early-stop, and an exact boundary-tie mask.
  For `top_k is None` with fewer than 64 rows the split radix path above is
  faster and remains in use.
- **Special rows**: `top_k <= 0` or `top_k >= vocab_size` disables top-k;
  `top_p >= 1` disables top-p; `top_p <= 0` keeps one maximum; `-inf` is valid
  and gets weight zero; NaN logits fail a `T.device_assert`.

## Files

- `vllm_ascend/ops/tilelang/top_k_top_p.py` — radix-select builder, workspace
  layout and split helpers.
- `vllm_ascend/ops/tilelang/top_k_top_p_sampler.py` — lazy compile cache,
  dispatch and optional pure-p fast path (`PURE_TOP_P_MIN_ROWS = 64`).
- `vllm_ascend/ops/tilelang/top_p_only.py` — PR26255-derived pure top-p kernel
  used only for the large-batch pure-p case above.

## Performance (A5, V=129280, p=.95, pure top-p)

- All-SIMT 2048-thread weighted radix on V129 rows64: 227.86 -> 210.87 us
  after comparing decoded float low/high bounds instead of three key transforms.
- Pure-p fast path at rows64: 153.18 us vs 216.92 us for the radix path (1.42x).
  At rows32 the split radix path is still faster (144.17 vs 154.26 us), hence
  the 64-row switch.
- 72-case matrix of the radix path before the pure-p fast-path addition: median
  1.3038x faster than the previous combined baseline (72/72 cases), median
  3.678x faster than CANN (68/72), and median 0.585x of the old quartile
  TileLang time (24/72).

## Test Cases

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/worker/v2/test_apply_top_k_top_p.py
pytest -sv tests/e2e/nightly/single_node/ops/tilelang/test_top_k_top_p.py
```

The single-card e2e module requires Ascend 950, TileLang and `tile_kernels`.
It compares against `torch_npu.npu_top_k_top_p` for vocabularies
64/320/1024/32768, k-only, p-only and combined masks, extreme magnitudes,
`-inf` rows and boundary ties. Top-k must retain exactly the same IDs as CANN.
For top-p, rounding may move the cutoff; each row may differ by at most three
IDs or less than 0.5% of the IDs retained by CANN. The test rejects ID swaps
and changes between empty and nonempty sets. Every retained TileLang logit is
checked bit-for-bit against the input.

## Origin and Differences

- **Origin**: Reference semantics from
  `vllm.v1.sample.ops.topk_topp_sampler.apply_top_k_top_p_pytorch`; the quartile
  search predecessor came from PR #25407 and PR #26255. The pure top-p fast
  path is the PR26255 implementation specialized to pure top-p.
- **Differences**: both filters use a fixed radix histogram instead of a
  sorting threshold search; top-p uses the widest 4096-bin histogram where the
  shape benefits from three instead of four levels; boundary ties are resolved
  from the highest token IDs; `top_p >= 1` and `top_k <= 0` mean disabled,
  matching the upstream skip logic.
