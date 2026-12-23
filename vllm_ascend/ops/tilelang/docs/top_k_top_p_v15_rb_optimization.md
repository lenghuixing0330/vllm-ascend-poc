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
