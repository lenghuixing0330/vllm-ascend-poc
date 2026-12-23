# Top-k/Top-p v15-rb Kernel 后续优化整理

## 1. 范围与结论

- 分析基线：`34e5f1c03`（`feat/tilelang-topk-topp-v15-rb`）。
- 仅关注 `vllm_ascend/ops/tilelang/top_k_top_p.py` 的 kernel 实现。
- 本文只整理后续修改方案，当前文档提交不修改 kernel。
- 本轮只保留四项必要改动：修正 UB 计费、删除死代码、增加无过滤直通路径、清理少量循环不变量。
- 保持 FP32 bit-key 搜索、补偿求和、top-k 边界同分保留以及 top-p 高 token-ID 后缀选择语义不变。
- 未经 A5 实测的启发式不纳入本轮，避免为局部场景增加长期维护成本。

## 2. 必要改动

### 2.1 修正 UB 预算与实际分配不一致

当前 `_ub_layout` 的预算模型与 `_top_k_top_p` 的实际 buffer 使用不完全一致：

- `count_prefix_ub` 无条件计入预算并分配，但只有 `has_top_p` 的 tie/scan 路径使用。
- `chunk_eq_ub`、`chunk_take_ub` 已分配，但没有完整体现在固定预算中。
- `SCALAR_STATE_BUFFERS` 与实际标量 buffer 数量不一致。
- 非 `CACHE_K` 时保留的最小候选 buffer 也应计入预算。
- 上述偏差会影响 `NUM_STAGES` 和 `CACHE_K` 的判断，应先保证资源模型准确，再讨论性能调参。

修改原则：

- 让 `_ub_layout` 接收影响 UB 使用的编译期模式，至少区分 `has_top_p`。
- 按编译期模式分配 `count_prefix_ub` 和 tie 统计 buffer。
- 使预算覆盖所有实际分配，不用额外预留来掩盖漏算。
- 保持 `supports_vocab_size` 对单级流水所需 UB 的判断准确。

### 2.2 删除确定的死代码

当前以下内容没有调用，应直接删除：

- `make_top_p_thresholds`。
- 七探针版本 `accumulate_top_p_masses`。
- 仅为七探针版本保留的 `probe_masses_ub`、`probe_comps_ub`。

同时统一 chunk 加载写法。`load_logits_chunk` 只是单行 `T.copy` 包装，且部分调用点已经直接使用 `T.copy`；删除包装并统一使用 `T.copy` 更简单。

如果后续实测需要七探针，再作为独立实验恢复，不在主路径中保留“以后可能使用”的实现。

### 2.3 增加无过滤行的直通路径

`filter_active` 在第一遍扫描前已经确定，但当前即使一行不需要过滤，仍会执行：

- logits 全量加载；
- max/min、非负计数和候选缓存统计；
- 最后一遍 output materialize。

应在第一遍扫描前按行分流：

- `filter_active=False`：仅通过流水循环将 `logits` 复制到 `output`，跳过所有统计和搜索。
- `filter_active=True`：保持现有主路径。

该路径覆盖 `top_p >= 1` 且 top-k 未激活的行。它只减少无效工作，不改变过滤语义。

### 2.4 清理少量循环不变量和无效计算

只做明确、局部的调整：

- `accumulate_top_k_counts`：将三个阈值的广播加载移出 vector 循环。
- `accumulate_top_p_masses3`：将零向量 `vdup` 移出 vector 循环。
- 第一遍 `non_negative_count` 统计增加 `has_top_k` 编译期保护，top-p-only 特化不再计算 top-k 专用信息。

本轮不增加更多累加器，不调整 `ACC_GROUPS`，避免额外的寄存器压力和代码膨胀。

## 3. land 路径的处理原则

`accumulate_top_p_stats` 与 `accumulate_top_p_stats_land` 存在大段重复。是否保留 land 特化应由现有 A5 benchmark 决定。

如果有明确收益并保留：

- 将公共统计逻辑合并为一个宏，通过参数控制额外的 land 累加。
- 为 `-0.65625`、`-0.625` 使用有语义的命名常量。
- 用统一的 logit 到负区 bit-key 转换替代 `1079508992`、`1080033280`。
- 不继续增加新的硬编码 logit 阈值或 batch-size 分支。

如果没有明确收益，优先删除 land 特化，统一走普通 stats 路径。

## 4. 本轮不做的优化

以下项目可能有益，但都需要额外状态、分支或 A5 数据，不属于当前必要改动：

- 缓存每 chunk 的 max/min，并据此跳过搜索或 materialize。
- 放宽 `CACHE_K` 的 `N_CHUNKS` 门槛。
- 为 top-p-only 增加候选缓存。
- 根据路径自适应选择三探针或七探针。
- 将 tie 统计与最终输出融合为单遍处理。
- 将流水深度从两级增加到三级。
- 增加 `ACC_GROUPS` 或拆分 top-k 计数累加器。
- 将 `< row max` 的 top-p 提前退出推广到 top-k 激活路径。

这些项目应在当前必要修改验证稳定后分别实验，不与资源修正和代码清理混在一个改动中。

## 5. 代码整洁约束

- 不保留无调用者的宏和专用 buffer。
- 不复制完整统计宏来表达少量附加累加。
- 不使用未命名的 FP32 bit 常量。
- 编译期可确定的条件使用 `has_top_p`、`has_top_k`、`CACHE_K` 做特化。
- 运行时按行条件只承担必要分流，不在 chunk 内重复构造等价分支。
- 不改变现有确定性 tie 处理，不以近似结果换取性能。
- 每项性能修改应能独立 benchmark 和回退。

## 6. 服务器验证清单

### 6.1 功能回归

在 Ascend 950、TileLang 和 `tile_kernels` 可用的环境运行：

```bash
pytest -q tests/e2e/nightly/single_node/ops/tilelang/test_top_k_top_p.py
```

除现有测试外，重点覆盖：

- top-k-only、top-p-only、top-k + top-p，以及两者均不激活。
- `k = 0`、`k = 1`、`k = vocab_size`，以及 `p = 0`、`p = 1`、接近 1 的 p。
- `num_rows` 小于、等于和大于 128，覆盖动态 batch 条件。
- 小 vocab 与实际业务 vocab，覆盖不同 `N_CHUNKS`、`NUM_STAGES` 和 `CACHE_K` 组合。
- 大量相同 logit、全相同 logit、`-inf`、极大/极小 logit 和不同 logit scale。
- top-p 边界同分时仍保留最高 token-ID 后缀。
- 无过滤直通路径的输出与原 logits bitwise 一致，且没有意外 fallback。

### 6.2 UB 与编译覆盖

四种编译期模式都应分别验证：

- `has_top_p=False, has_top_k=False`。
- `has_top_p=False, has_top_k=True`。
- `has_top_p=True, has_top_k=False`。
- `has_top_p=True, has_top_k=True`。

重点观察：

- 单级和两级流水均可按预算正确选择。
- `CACHE_K` 开关两侧均能编译和运行。
- top-k-only 不再为 top-p 专用 prefix buffer 支付 UB。
- 删除 buffer 后没有隐藏的未定义引用或资源越界。

### 6.3 性能对比

以 `34e5f1c03` 为基线，使用相同输入、batch 序列和预热次数对比修改后版本：

- 分开记录首轮编译和稳态执行，不把编译时间混入稳态 kernel latency。
- 单独测量无过滤行、纯 top-k、纯 top-p 和混合过滤。
- 混合 batch 中同时包含激活与不激活过滤的行，验证按行直通收益。
- 对 land 路径单独给出开启/关闭数据；没有稳定收益就不保留。
- 除 latency 外，同时关注不同 shape 是否出现明显回退。

## 7. 后续算法实验：最大值同分组快速路径

本节展开一个可以从原理上跳过搜索的 case，作为后续独立算法实验，不改变第 1 节约定的本轮必要修改范围，也不代表当前 kernel 已实现该路径。

核心思想不是假设输入存在大量并列值，而是用精确条件识别边界已经确定的行：命中时直接计算结果，未命中时继续现有 FP32 bit-key 搜索，不引入分布假设或近似语义。

### 7.1 top-k：`k <= nmax` 时第 k 大值就是 max

设一行最大值为 `max`，最大值数量为整数 `nmax`。若：

```text
k <= nmax
```

则第 k 大值必然等于 `max`，可以直接设置：

```text
top_k_cut = max
```

由于 top-k 保留所有边界同分，最终保留全部 `nmax` 个最大值，即使保留数量大于请求的 `k`。

例如：

```text
logits = [8, 8, 8, 5, 4]
k      = 2
max    = 8
nmax   = 3
```

因为 `k <= nmax`，无需搜索即可得到 `top_k_cut=8`，输出为：

```text
[8, 8, 8, -inf, -inf]
```

当前 `exact_k` 依赖 `count(x>=probe) == k`。上例中不存在使大于等于阈值的元素数量恰好为 2 的阈值，因此该条件不能覆盖最大值同分组跨过 k 的情况。

快速路径只处理 `k<=nmax`；当 `k>nmax` 时继续现有搜索。例如同一行 `k=4` 时，第 k 大值为 5，不能使用上述结论。

现有 `k==1` 直通是该条件的特例，但 `k==1` 已经跳过 top-k 搜索，新增收益主要来自 `1<k<=nmax` 的行。

### 7.2 top-p：丢弃预算进入 max 同分组时无需搜索

使用现有 top-p 定义：

```text
S    = 全部 eligible 权重之和
Dmax = 所有 eligible 且严格小于 max 的权重之和
B    = (1-p)S，p>0
```

每个最大值元素的归一化权重均为 1，因此 `S-Dmax` 就是 max 同分组的总质量。若：

```text
Dmax <= B
```

同时 `p>0` 保证 `B<S`，则有：

```text
Dmax <= B < S
```

这表示丢弃所有严格小于 max 的元素仍不足以达到预算，剩余丢弃量必须来自 max 同分组，但又不可能丢弃整个 max 同分组。因此 top-p boundary 已经确定为 `max`，无需继续缩小 FP32 key 区间。

需要保留的 max 数量为：

```text
ceil(S-B) = ceil(pS)
```

若无需拆分 max 同分组，该公式自然得到保留全部 max；否则沿用现有高 token-ID 后缀选择规则。

### 7.3 top-p 数值示例

为避免 `exp` 产生的额外小数，直接观察最大值归一化后的权重：

```text
w = [1, 1, 1, 0.5, 0.25]
```

前三项为 max 同分组，则：

```text
S    = 3.75
Dmax = 0.5 + 0.25 = 0.75
```

令 `p=0.4`：

```text
B = (1-p)S = 2.25
```

满足：

```text
Dmax = 0.75 <= B = 2.25 < S = 3.75
```

所以 boundary 直接确定为 `max`。保留数量为：

```text
ceil(pS) = ceil(1.5) = 2
```

按照当前高 token-ID 后缀规则，保留后两个最大值：

```text
keep mask = [0, 1, 1, 0, 0]
```

当前 `< row max` 提前退出还要求 `B-Dmax<1`，并且仅用于 `not has_top_k` 路径；前者表示剩余预算连一个 max 都无法丢弃，只能保留全部 max。本例中：

```text
B-Dmax = 1.5 >= 1
```

需要部分拆分 max 同分组，当前仍会进入通用搜索。新条件将同一原理扩展到“部分保留 max 同分组”，然后直接复用现有 tie output。

若 `Dmax>B`，boundary 位于 max 以下，继续现有 top-p 搜索。

### 7.4 top-k + top-p：同时跳过 top-k 搜索、stats 和 top-p 搜索

仍使用：

```text
logits = [8, 8, 8, 5, 4]
k      = 2
p      = 0.4
```

由 `k<=nmax` 直接得到 `top_k_cut=8`，eligible 集合只剩三个最大值，其归一化权重均为 1：

```text
S = nmax = 3
```

因此无需执行通用 top-p stats，可以直接计算：

```text
ceil(pS) = ceil(0.4 * 3) = ceil(1.2) = 2
```

最终保留最高 token-ID 的两个最大值：

```text
[-inf, 8, 8, -inf, -inf]
```

当 `p<=0` 时，按当前语义保留最高 token-ID 的一个最大值。

命中该组合条件后，流程由：

```text
首遍扫描 -> top-k 搜索 -> top-p stats -> top-p 搜索 -> tie output
```

缩短为：

```text
首遍扫描 -> 统计 nmax -> 直接计算 max 保留数量 -> tie output
```

### 7.5 如何低成本统计 `nmax`

`CACHE_K` 首遍已经保存每个 chunk、每个 lane 的最大值。得到全局 `row_max` 后，只需在候选 UB 上统计：

```text
nmax = count(per_lane_chunk_max == row_max)
```

每个全局最大值必然也是所在 lane/chunk 的最大值，因此该计数是精确的，且不需要重新读取完整 logits。

实现约束：

- `nmax` 必须使用整数计数，不应通过 `S-Dmax` 的浮点结果反推。
- `CACHE_K` 路径只需增加小规模 UB 扫描。
- 无 `CACHE_K` 时可在首遍在线维护 max/count；不应仅为该判断额外增加一遍完整 logits 扫描。
- 对无法可靠处理的特殊输入保留现有搜索路径。

### 7.6 各路径能够消除的工作

| 场景 | 快速路径条件 | 可以省掉的阶段 |
| --- | --- | --- |
| top-k-only | `k<=nmax` | 全部 top-k 搜索 |
| top-p-only | stats 后满足 `Dmax<=B` | 全部 top-p 搜索；stats 仍需要 |
| top-k + top-p | `k<=nmax` | top-k 搜索、top-p stats、top-p 搜索 |
| top-k + top-p，其他行 | top-k 和 stats 后满足 `Dmax<=B` | 全部 top-p 搜索 |
| 条件不成立 | 无 | 继续现有路径 |

这里减少的是逻辑扫描阶段。若原搜索已经命中候选缓存，实际主要节省 UB/SIMD 工作；若原搜索需要重读 logits，才同时减少 HBM traffic。最多可跳过的搜索轮数不等于实际 A5 latency 收益，仍需按候选命中率和实际搜索轮数分别测量。

### 7.7 独立验证重点

该实验应独立于四项必要修改提交和 benchmark，至少覆盖：

- `k<nmax`、`k==nmax`、`k>nmax`，以及现有 `k==1` 路径。
- 唯一最大值、多个并列最大值、全部 logit 相同。
- `Dmax<B`、`Dmax==B`、`Dmax>B`。
- `B-Dmax<1`、`B-Dmax==1`、`B-Dmax>1`，覆盖保留全部 max 与部分拆分 max。
- top-k + top-p 中 `k<=nmax` 时直接闭式保留，以及 `k>nmax` 时回退现有搜索。
- max tie 仍严格保留最高 token-ID 后缀。
- `CACHE_K` 命中与不命中、不同 vocab/chunk 数、`-inf` 和极大/极小 logit。
- 分别记录 top-k/top-p 实际搜索轮数、候选 UB 统计开销和稳态 latency，确认没有因额外分支导致普通行回退。

## 8. 后续算法实验：无候选缓存的纯 top-p 加权 histogram

本节讨论 top-k 不生效且不依赖候选缓存的纯 top-p 路径。它同样是独立算法实验，不属于本轮四项必要修改，也不代表当前 kernel 已实现。

纯 top-p 不宜强行复用 top-k 的 top-3 候选。top-p boundary 由累计概率质量决定，当 p 接近 1 时 boundary 可能位于低 logit 区域，头部候选无法压缩主要搜索工作。此时更重要的是减少归一化后的重复全表搜索。

### 8.1 当前成本来源

当前纯 top-p 可以拆成：

```text
F：首遍计算 max/min 等统计
N：第二遍计算 exp、总质量 S 和 landmark masses
P：最多 16 轮三探针搜索，每轮重新扫描 logits
O：最终 materialize
```

主要成本是 P 中反复读取 logits、计算 exp 并累计三个 probe 的质量。即使增加 probe 数量，也只是减少部分轮数，没有消除每轮全表扫描的结构。

优化目标应从“为 top-p 增加头部候选”改为“按 logit 顺序累计质量，直接定位 boundary 所在区间”。

### 8.2 用加权 radix histogram 替换 N + P

第一版先保留当前首遍 F，得到稳定的 `row_max`，暂时不引入 online softmax，避免同时改变数值求和顺序。

第二遍 H 同时完成原 stats 和高 8-bit histogram。对每个有效元素计算：

```text
w   = exp(x-row_max)
key = 对完整 FP32 定义域保持 logit 顺序的整数 key
bin = key 的高 8 bit
```

每个 bin 保存：

- `mass[bin]`：该 bin 内元素的权重和。
- `comp[bin]`：对应的补偿求和误差。
- `count[bin]`：可选的同分或元素计数，用于辅助提前终止和 tie 处理。

256 个 bin 的 `mass+comp` 约占 2 KB，与 vocab 大小无关；它保存的是固定大小的质量分布，不是随 vocab 增长的候选缓存。

H 同时累计总质量 `S`、`Dmax` 等必要 stats，因此是替换当前 N，而不是额外增加一遍统计。

当前 bit-key 规则分别服务于正、负符号区间，不能直接当作覆盖所有 logit 的全局 histogram 下标。该方案需要单独的完整 FP32 保序 key 映射，并明确处理符号切换、正负零和 `-inf`。

### 8.3 从低位 bin 累计并定位目标区间

令 `C(j)` 表示所有小于 bin j 的质量：

```text
C(j) = mass[0] + ... + mass[j-1]
```

从低 logit bin 向高 logit bin 累计，找到：

```text
C(j) <= B < C(j) + mass[j]
```

其中 `B=(1-p)S`。该条件证明 boundary 位于 bin j：

- 更低的 bin 全部位于丢弃侧。
- 更高的 bin 全部位于保留侧。
- 只有 bin j 需要继续细化。

若边界已经由现有 `partition_done`、max 同分组或同值质量条件确定，可直接结束；否则进入下一级 histogram。

### 8.4 只细化目标 prefix

每一级使用目标元素接下来的 8 bit：

```text
首层：key[31:24]
二层：key[23:16]，只统计首层 prefix 匹配的元素
三层：key[15:8]
四层：key[7:0]
```

后续层仍可能需要读取完整 logits 来判断 prefix，但只有目标 prefix 匹配的元素需要重新计算 exp 并更新 histogram。

任一 level 若满足：

```text
D(t) <= B < D(t) + E(t)
```

其中 `E(t)` 是 eligible 且 `x==t` 的同值质量，则 boundary 已精确确定为 t，无需继续到最低 bit。需要拆分同分组时，继续复用当前高 token-ID 后缀 tie quota；无需拆分时直接 materialize。

完整细化到 32 bit 后得到精确 FP32 边界，因此该算法不是近似 top-p。但按 bin 分组求和会改变 FP32 求和结合顺序，仍需验证补偿求和、固定归约顺序和预算边界附近的输出一致性。

### 8.5 理论扫描量与实际约束

| 路径 | 搜索前统计 | 后续定位 |
| --- | --- | --- |
| 当前三探针 | `F+N` | 最多 16 轮，每轮全量读取 |
| 8-bit histogram | `F+H` | 包含首层在内最多 4 个 8-bit level |
| histogram 提前确定边界 | `F+H` | 可能 0～1 个额外 level 即结束 |

后续 level 的全量 prefix 判断和仅目标元素的 exp/histogram 更新必须分开计费。减少逻辑扫描轮数不必然降低 A5 latency，关键约束包括：

- Ascend 是否提供高效的 UB histogram 更新、散射或归约指令。
- 256-bin 更新是否引入额外 bank conflict、标量化或原子竞争。
- 目标 bin 过宽时，后续 level 的 prefix 匹配比例是否足够高。
- 新增 key 映射、histogram 扫描和补偿求和是否抵消减少的 HBM/vexp 工作。

如果缺少高效 histogram 更新实现，应保留现有三探针搜索，不应仅凭理论扫描量切换算法。

### 8.6 与精确短路和 online stats 的组合顺序

以下短路应与通用定位路径组合，而不是被 histogram 替代：

- `p<=0`：直接保留最高 token-ID 的一个最大值，跳过 N/H 和 P。
- 第 7 节 max 同分组：stats/H 后若 `Dmax<=B`，直接计算 max 保留数量，跳过后续细化。
- 初始化后若已满足 `0<=B-D(L)<exp(L-row_max)`，无需进入第一轮搜索。
- 任意 level 若同值质量已经跨过预算，立即停止并进入现有 tie output。

online softmax 可以把 F 与 N/H 进一步融合，但会引入运行最大值变化时的 histogram 重缩放、额外更新开销和 FP32 求和顺序变化。建议先验证保留 F 的 histogram 原型，再独立评估 online 融合，不把两项改动绑在同一个提交中。

仅把三探针扩成七探针最多从约 16 轮降到约 11 轮，同时增加比较和寄存器压力，不作为无候选缓存路径的结构性替代方案。

### 8.7 推荐实验和回退顺序

```text
1. 先实现 p<=0、max 同分组和初始 partition_done 等精确短路
2. 在单一编译 shape 上实现保留 F 的加权 histogram，替换 N+P
3. 保留当前三探针搜索作为精确回退，并比较相同输入的 mask 和稳态 latency
4. 仅在 histogram 原型有稳定收益后，再评估 F 与 H 的 online 融合
```

验证至少覆盖：

- boundary 落在 bin 内部、bin 边界、符号切换区间和最大/最小值同分组。
- 大量同值、唯一值、全同值、正负混合、正负零、`-inf` 和极大/极小 logit。
- `Dmax<B`、`Dmax==B`、`Dmax>B`，以及预算恰好等于 bin 累计质量的情况。
- 不同 vocab/chunk 数和 p 分布，特别是 p 接近 0、接近 1 的尾部边界。
- 每个 level 的 prefix 匹配比例、vexp 次数、实际 HBM 全遍数、histogram 更新次数和稳态 latency。
- 普通行不得因 histogram 初始化或额外分支出现明显回退；不满足预期时使用现有搜索路径。

## 9. 统一框架：纯 top-k、纯 top-p 与 top-k + top-p

第 8 节的加权 histogram 可以扩展为三种过滤模式共用的 radix 分层选择框架。统一的部分是 FP32 保序 key、8-bit prefix 细化、目标 bin 定位和精确 tie 终止；不统一的是 bin 载荷和累计方向。

统一框架不意味着所有行都无条件计算 `count+mass`。实现必须根据 `top_k_active/top_p_active` 选择特化路径，避免纯 k 多算 exp、纯 p 多维护无用计数，或已关闭过滤的行仍建立 histogram。

### 9.1 三种模式的选择度量

| 模式 | bin 载荷 | 累计方向 | 选择目标 |
| --- | --- | --- | --- |
| 纯 top-k | `count` | 高 logit 向低 logit | 第 k 大 boundary |
| 纯 top-p | `mass+comp` | 低 logit 向高 logit | 丢弃预算 boundary |
| top-k + top-p | `count+mass+comp` | 先高位 count，再在 eligible 区域低位累计 mass | 依次确定 top-k cut 和 top-p cut |

三条路径共享：

- 完整 FP32 定义域上的保序 key 映射。
- 每层 256-bin、最多 4 个 8-bit level 的 prefix 细化。
- 只细化目标 bin，保留其他 bin 的粗粒度质量或计数。
- boundary 同分组的精确终止与最终高 token-ID tie 语义。
- 无法可靠处理或实测回退时使用现有 bit-search。

### 9.2 纯 top-k：count-only histogram

每个 bin 只保存：

```text
count[bin] = 该 key 区间内的元素数量
```

从高位 bin 向低位 bin 累计，定位：

```text
count_above <= k-1
count_above + count[bin] >= k
```

随后只细化目标 bin，直到得到精确 `top_k_cut`，最终保留 `x>=top_k_cut` 的全部元素，包括边界同分。

纯 k 不需要 row max、exp、质量或补偿求和。一般路径可以从 count histogram 首层直接开始，省去当前为 top-k bit-search 准备的首遍 max/candidate 统计。

但以下路径仍应优先保留，因为可能比建立 root histogram 更便宜：

- 无过滤或 `k` 不生效。
- `k==1` 直通。
- 第 7 节 `k<=nmax` 等已确定 boundary 的闭式路径；若这些检查本身需要额外扫描，则不应为了检查而抵消 histogram 收益。

### 9.3 纯 top-p：mass-only histogram

纯 p 使用第 8 节方案：

```text
mass[bin] = sum(exp(x-row_max))
comp[bin] = 补偿求和状态
```

从低位向高位累计丢弃质量，定位 `D(bin)<=B<D(bin)+mass[bin]`，再只细化目标 bin。

纯 p 不需要为 top-k 维护 count；若 count 仅用于某个经过证明的提前退出，应将其单独计入收益和 UB/SIMD 成本，而不是默认启用。

### 9.4 top-k + top-p：joint count + mass histogram

组合模式可以同时利用两种载荷，消除当前独立的 top-k bit-search 和 top-p stats。

第一遍 F 仍先求稳定的 `row_max`；root histogram H 同时记录所有有效元素的：

```text
count[bin]
mass[bin]
comp[bin]
```

第一步使用 count 从高位向低位定位并细化得到：

```text
τk = 第 k 大 logit
```

第二步直接复用同一 histogram 的 mass 计算 top-k eligible 总质量。由于 top-k 保留全部 `x>=τk`，包括 τk 的全部同分元素：

```text
S = 所有大于 τk 的 mass 之和 + mass(τk)
B = (1-p)S
```

因此不需要在 top-k 完成后再执行当前独立的 top-p stats N。

第三步从 τk 开始向高位累计 eligible mass，定位 top-p boundary。若 top-p 目标区间已经随 top-k 路径细化，可直接复用已有层级；否则只对相应 prefix 继续做 mass 细化。

整体数据关系为：

```text
同一个 root histogram
├── count：定位并细化 τk
└── mass：计算 eligible S，再定位并细化 τp
```

为了复用，必须保留 root 和已细化的路径节点，或在覆盖 buffer 前保存必要累计量；若每层都覆盖同一块 histogram，组合路径可能被迫重新扫描，失去联合统计收益。

### 9.5 运行时特化和快速路径优先级

| 行状态 | 应执行的载荷路径 |
| --- | --- |
| 无过滤 | 直接复制，不建 histogram |
| 仅 top-k | count-only |
| 仅 top-p，`p>0` | mass-only |
| top-k + top-p，`p>0` | joint count+mass |
| `p<=0` | 只定位 top-k/最大值，再保留一个最高 token-ID，不建 mass histogram |
| `k==1` 等闭式 case | 优先现有快速路径 |
| joint 条件或资源不满足 | 对应现有精确搜索回退 |

即使 kernel 编译期同时包含 `has_top_k/has_top_p`，也不能据此对每行都执行 joint exp+mass。运行时 `top_p_active=False` 时应使用 count-only，运行时 `top_k_active=False` 时应使用 mass-only。

### 9.6 代码复用边界

适合共享的实现包括：

- 保序 key 映射和 bin digit 提取。
- prefix 匹配与目标 bin 遍历。
- 分层 level 状态、代表值保留和精确 boundary 终止。
- 最终 threshold/tie materialize 的公共语义。

不建议用一个完全通用、每个元素都执行运行时 metric 分支的 inner loop。更合理的是生成 count-only、mass-only、joint 三条特化路径，分别计费：

- count-only 的 histogram 更新和寄存器。
- mass-only 的 exp、补偿求和和 bin 更新。
- joint 的额外 mass 寄存器、root/path UB 占用及跨阶段复用收益。

root/path 保留虽使 UB 需求只随 level 数和 bin 数增长，而不随 vocab 增长，但仍需通过 UB 容量检查和编译验证，不能仅凭理论大小假设可用。

### 9.7 理论扫描结构与验证顺序

在当前最多 16 轮、每轮缩小 2 bit 的搜索结构下，三种模式都可能产生重复全遍扫描。统一 radix 后，每个选择任务最多对应 4 个 8-bit level；组合模式共享 root 和重合路径，不应把两个任务简单计成两套互不共享的 4 level。

这些仍是理论扫描量。实际收益依赖 histogram scatter/归约效率、prefix 匹配比例、root/path 保留成本和目标 bin 中需要重新 exp 的元素数量。

推荐验证顺序：

1. **纯 k count histogram**：先验证 key、prefix、计数和 top-k tie，无 exp 与浮点质量误差。
2. **纯 p mass histogram**：再验证补偿求和、预算边界和 p 接近 0/1 的行为。
3. **k+p joint histogram**：最后验证 root/path 复用、eligible S 推导、UB 占用和整体 latency。

每个阶段都应与当前 kernel 对比输出 mask、实际扫描/更新次数和稳态 latency，并保留现有搜索回退。若 Ascend histogram 更新成本过高，应停止向下一阶段扩展，而不是以统一抽象为理由接受普通路径回退。

## 10. 9a826a7308 实现审查

本节对应远端提交 `9a826a730829585ad7653aa9318c56817758a6fa`（`perf(tilelang): cache candidate weights and use 16-bit BF16 top-p keys`）。该提交只修改 `top_k_top_p.py`，新增候选权重缓存和条件式 16-bit top-p key 搜索。

审查方式为静态代码检查和 Python 语法检查；本地没有 TileLang/Ascend 环境，未完成 JIT、NPU 精度或稳态 latency 验证。

### 10.1 必须修复：top-k-only 的零长度 UB 分配

`has_top_p=False` 时：

```python
CAND_WEIGHT_ELEMS = 0
CACHE_K = True  # has_top_k、N_CHUNKS 和原 UB 条件仍可能使其成立
```

当前分配表达式选择 `CAND_WEIGHT_ELEMS`，因此会请求：

```python
T.alloc_shared((0,), T.float32)
```

top-k-only 是独立 JIT 变体，该路径真实可达。是否报错取决于 TileLang 对零长度 buffer 的前端检查和 DCE，不应依赖其偶然行为。

最小修复是仅在 `CACHE_K and has_top_p` 时使用 `CAND_WEIGHT_ELEMS`，否则分配非零 dummy 空间。更完整的修复见第 10.3 节，用独立 `CACHE_P_WEIGHTS` 同时解决可用性和 UB 回退问题。

### 10.2 必须修复：UB 布局与源码分配仍不一致

当前 `_ub_layout` 和 `CACHE_K` 预算需要同时覆盖以下实际声明：

- `chunk_eq_ub/chunk_take_ub` 共需 `2*N_CHUNKS*FP32_BYTES`，即 `8*N_CHUNKS` 字节；当前固定布局未计入。
- `CACHE_K=False` 时，`candidates_ub` 和 `candidate_weights_ub` 仍各声明一个 VL 大小的 FP32 fallback buffer；当前未计入这部分声明。
- 源码声明 11 个 scalar buffer，但活跃数据流使用 9 个。`probe_masses_ub/probe_comps_ub` 仅被未调用的七探针宏引用，编译器是否消除其分配不能作为预算正确的保证。

建议删除七探针死宏及两个无效 buffer，使活跃 scalar buffer 数量与 `SCALAR_STATE_BUFFERS=9` 明确一致；同时把 chunk tie buffers 和 fallback buffer 纳入布局。

不能直接声称运行时一定多占用两个 scalar buffer，因为可能存在 DCE；但当前布局依赖未经验证的编译器消除行为，边界 UB 容量下可能过于乐观。修复后需要重新检查 `supports_vocab_size` 和 `CACHE_K` 的容量判定。

### 10.3 拆分基础候选缓存与 top-p 权重缓存

当前 `CACHE_K` 同时要求容纳每 chunk 三个候选 vector 和两个权重 vector。候选主体从三份增加到五份，缓存部分 UB 增长约 67%。

大 vocab 下可能出现：

```text
原版本：候选驻留，probe 中现算 exp
新版本：权重也放不下，导致整个 CACHE_K=False
结果：top-k 搜索也回退到全量 HBM 扫描
```

建议拆成两个独立条件：

```text
CACHE_K
  只决定 top1/top2/third 候选是否驻留

CACHE_P_WEIGHTS
  在 CACHE_K 基础上判断额外 top-p 权重是否放得下
```

权重放不下时仍保留候选，probe 继续现算 exp。这样新增缓存只能改善其覆盖路径，不应让原有 top-k 候选路径退化。

该拆分也自然解决 top-k-only 的零长度分配：只有 `CACHE_P_WEIGHTS=True` 才需要完整权重区域，其他变体使用明确的非零 dummy 或不生成对应分配。

### 10.4 消除无人使用的候选权重预计算

当前只要 `CACHE_K and top_k_active and top_p_active`，就先对全部 `2*N_CHUNKS` 个候选 vector 执行 vexp 并写缓存。

但真正使用缓存的 stats/probe 仍要求逐 chunk 满足：

```text
top_k_cut > chunk_third_max
```

可构造全浪费 case：整行 logits 全相同，`top_k_cut==chunk_third_max`，所有 chunk 回退全块扫描，但候选权重已全部计算且没有消费者。部分 chunk gate 失败时，对应计算同样浪费。

优先将权重生成融合到 stats 的候选分支：

```text
逐 chunk 判断 gate
→ 仅命中 gate 的 chunk 加载候选
→ 计算并保存权重
→ 直接使用寄存器中的权重完成 stats
```

这样可消除独立预计算遍，避免 gate 失败 chunk 的 vexp，并减少后续 stats 对候选值和权重的重复加载。

若进一步希望 stats 后无需搜索时完全不写权重，需要改成“先 stats、确认 search_active 后再建缓存”；这会在需要搜索时增加候选扫描或重复 exp，必须单独实测，不能直接视为严格收益。

### 10.5 BF16 探测应延后并减少重复扫描

当前 BF16 可行性探测会扫描全部候选 top1/top2，再遍历所有 chunk 检查 candidate gate，然后才进入初始 `partition_done/search_active` 判断。

因此即使后续无需 top-p 搜索，也已经支付全部探测成本。建议：

1. 先执行 max 同分组、初始 `partition_done` 等廉价退出。
2. 仅在确认 `search_active=True` 后探测 BF16 条件。
3. 尽量把 chunk gate 和低 16 位检测融合进已有 stats 候选扫描，避免独立重复遍历。

16-bit 路径要求全部候选值和 top-k cut 的低 16 位为零，并且所有 chunk 命中候选 gate，主要适用于 BF16-upcast FP32 输入。普通随机 FP32 logits 通常很难命中。

上线前应记录实际命中率。若目标输入不是 BF16-upcast，应考虑独立编译变体或关闭该探测，而不是让所有普通 FP32 行支付额外扫描。

### 10.6 已核对的正确性条件

静态审查暂未找到候选覆盖或 BF16 key 压缩的可构造数值错误，依据如下：

- 只有 `top_k_cut>chunk_third_max` 才走候选路径，因此每 lane 至多两个 eligible 值，top1/top2 能完整覆盖；等于 cut 时回退全块扫描。
- 权重生成时已经应用 eligible 和 finite mask，stats/probe 中非 eligible 候选权重为零。
- 16-bit 路径要求所有 chunk 命中候选 gate、全部候选值低 16 位为零且 top-k cut 低 16 位为零，避免不同有效值在右移后被错误合并。
- 非负 FP32 位模式右移保持顺序，quartile 左移重建与初始边界同步压缩；`partition_done` 使用重建后的实际浮点下界。
- top-p 下界不低于 top-k cut，最终 tie 统计继续使用同一候选集合；高 token-ID 后缀配额语义未改变。

这些是静态推导，不代替服务器上的 JIT 和数值测试。特别是 int32 vmax/reduce、可变 shift 和零长度分配，需要由实际 TileLang 编译覆盖。

### 10.7 现有测试没有覆盖新增路径

当前 `test_top_k_top_p.py` 仅使用 vocab 64 和 320，两者均为：

```text
N_CHUNKS = 1
CACHE_K = False
```

因此以下路径均未被现有测试执行：

- 候选权重生成、cached stats 和 cached probes。
- BF16 可行性探测和 shift=16 搜索。
- `CACHE_K=True` 的 top-k-only 独立 JIT 变体及零长度分配。
- 大 vocab 下新增权重导致的 UB 容量边界。

至少增加 `vocab=32768` 的服务器测试，并确认目标环境实际 `CACHE_K=True`：

- top-k-only 独立编译和精度。
- 普通随机 FP32 的 k+p，覆盖权重缓存和 shift=0 回退。
- BF16-upcast FP32，覆盖 shift=16 搜索及边界还原。
- 全同值和局部集中分布，覆盖 candidate gate 失败及部分命中。
- top-k 同分跨界、top-p 完整/部分同分。
- 负 top-k cut、非负 top-p boundary，以及 boundary 为 0、1、max 的情况。
- `p<=0`、`p>=1`、大 scale、`-inf` 和补偿求和边界。

性能比较至少分别记录：候选命中率、权重缓存命中率、BF16 命中率、实际搜索轮数、候选 vexp/加载/写回次数、CACHE_K 是否因额外 UB 回退，以及稳态 latency。

### 10.8 建议处理顺序

```text
1. 修复零长度分配和 UB 布局
2. 拆分 CACHE_K 与 CACHE_P_WEIGHTS
3. 融合候选权重生成，消除 gate 失败时的无效预计算
4. 延后或融合 BF16 探测，并统计实际命中率
5. 补齐大 vocab JIT/精度/性能覆盖
6. 根据服务器结果决定是否保留两条新增优化
```

本轮审查没有修改 kernel。已有的无过滤直通、非负计数条件化、七探针死代码清理等必要项也应与上述修复协调落地，避免重复改变同一控制流。
