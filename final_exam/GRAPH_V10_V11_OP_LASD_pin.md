# LASD v10/v11：OP 预训练与性能预测分别使用 LASD

| 模型 | 预训练的器件级 OP 预测器 | 下游端口级性能模型 |
|---|---|---|
| `lasd_graph_layer_headwise_detach_pin_v7` | 普通 OP predictor | v7 |
| `lasd_graph_layer_headwise_detach_pin_v9` | 普通 OP predictor | v9 |
| `lasd_graph_layer_headwise_detach_pin_v10` | `op_device_lasd_v7` | 保留 v7 |
| `lasd_graph_layer_headwise_detach_pin_v11` | `op_device_lasd_v9` | 保留 v9 |

OP 侧复用 `op_test` 的算法：拓扑与设计参数输入、器件级 OP 输出，真实 OP 只作训练目标。
OP 预训练按 OP 验证损失选择 checkpoint，随后冻结并保持 eval 模式；预测 OP 映射至器件所属
引脚后供性能模型使用。性能 loss 不反传到 OP predictor。两侧各自初始化和训练，不共享权重。
v7/v9 及其已有 checkpoint 保持原义，不会自动换成 LASD OP predictor。

两侧各自保留对应版本的梯度边界：全部 PE self-attention 分数的统计特征 detach；
用于逐头融合的 PE memory 副本 detach；最后 PE 的主干残差保持梯度。v11 两侧额外使用
PE 内 Hyper-Connection，并在最后 PE 与融合结果相加后执行 LayerNorm。
OP 输出头仍是逐器件共享 MLP，下游仍是性能 query Decoder。没有新增 Final Graph Encoder。

注意 PE 是代码中的融合 block：每块一次 self-attention、一次参数 cross-attention。
局部/全局 self-attention 沿 SE+PE 的整体层索引交替；LASD 只统计 PE 的 self-attention。

## 独立配置

| 内容 | OP 侧 | 性能侧 |
|---|---|---|
| 维度、heads、总层数、PE 层数、FFN、dropout | `op_predictor.model` | `model` |
| 学习率、batch、epoch、早停 | `op_predictor.training` | `op_transfer` |
| LASD 距离、打分隐藏维度/dropout、HC streams | `op_predictor.lasd` | `lasd_moe_pin` |

OP 与性能侧的维度、深度及聚合距离不要求相等。`encoder_layers - cross_layers` 是 SE 数，
`cross_layers` 是 PE 数。`aggregation_distance` 是统计 A 至 A^K 的 K，不是 PE 数。
OP LASD 默认距离 2；旧模型即使配置中含有 `op_predictor.lasd`，也不会启用新架构。

## 单电路

编辑现有 `single_circuit_pin/train_lasd_moe_pin.sh` 的 CIRCUITS、SEEDS 和集群环境，
配置仍为 `configs/lasd_moe_pin.json`。现有默认 MODELS 不变。新增 preset：

```bash
bash final_exam/single_circuit_pin/train_lasd_moe_pin.sh --graph-layer-detach-v10-v11 --dry-run
bash final_exam/single_circuit_pin/train_lasd_moe_pin.sh --graph-layer-detach-v10-v11 --smoke
bash final_exam/single_circuit_pin/train_lasd_moe_pin.sh --graph-layer-detach-v10-v11
```

单独运行用 `--graph-layer-detach-v10` 或 `--graph-layer-detach-v11`；也可以直接修改 MODELS。
单电路入口按指定配置训练，不自动搜索超参数。原有结果目录、日志和续训入口继续使用。

## 多电路：先 OP、再性能的两轮搜索

在 `multi_circuit/train_multi_pin.sh` 的 MODELS 中选择新模型，分别编辑
`multi_circuit/configs_pin/models/<模型名>.json` 与 `search_spaces/<模型名>.json`。

搜索文件示例：

```json
{
  "op_grid": {
    "op_predictor.training.lr": [0.0001, 0.0003],
    "op_predictor.model.cross_layers": [2, 3],
    "op_predictor.lasd.aggregation_distance": [1, 2]
  },
  "grid": {
    "op_transfer.lr": [0.0001, 0.0003],
    "model.dim": [64, 128],
    "lasd_moe_pin.aggregation_distance": [1, 2]
  }
}
```

第一轮只训练 OP，按 OP 验证损失最小选择配置和 checkpoint。第二轮固定这份 OP checkpoint，
搜索性能模型，仍按各电路等权的验证集 macro R² 选优。上例为 8 次 OP 搜索 + 8 次性能搜索，
不是两侧笛卡尔积的 64 次完整训练。两轮都不使用测试指标选参。

所有含 OP 预训练的模型都可以配置 `op_grid`；普通 OP predictor 不接受 LASD 搜索维度。
也兼容将 `op_predictor.*` 放在 `grid` 中的写法，新 campaign 会拆成 OP 搜索阶段。
不含 OP 的模型继续使用原有单轮搜索。DeepGEN 直接迁移 encoder，必须保持 OP 与下游
encoder 的结构兼容，不能像通过 OP 数值衔接的级联模型一样自由改变两侧结构。

选好两侧超参数后，每个正式 seed 都从头训练自己的 OP predictor，再冻结并训练性能模型；
不会用搜索 seed 的 OP 权重替代多 seed 实验。数据采样、划分与归一化沿用统一 protocol。

```bash
bash final_exam/multi_circuit/train_multi_pin.sh --dry-run
bash final_exam/multi_circuit/train_multi_pin.sh --smoke
bash final_exam/multi_circuit/train_multi_pin.sh
```

新实验使用新的 campaign。旧 campaign 保存的 source/config/plan 仍按原快照恢复，拉取更新不会
改变运行中或已有实验的搜索语义。继续沿用 lean 存储方式及共享数据，避免每个 trial 复制原始数据。

## 查看两轮选参结果

在 campaign 结果目录内：

- `op_search_pin/<模型>/trials_pin.json`：OP 候选的验证损失和完成状态。
- `selected_op_pin/<模型>.json`：锁定的 OP 配置、搜索 seed、checkpoint 路径及摘要。
- `search_pin/<模型>/trials_pin.json`：固定 OP 后，各性能候选的验证 macro R²。
- `selected_pin/<模型>.json`：正式训练使用的完整配置，含 OP 选参来源。
- `reports_pin/summary_pin.xlsx`：原有逐电路、合并测试集和 seed 统计；新增
  `OPSearchTrials`、`OPBestConfigs`、`ConditionalSkips` 页面。

任一 OP 候选失败时，不会从残缺的 OP 网格挑赢家；恢复原 campaign 后补跑失败候选。
OP checkpoint 的 family、seed、数据划分、预处理、配置与权重摘要都需匹配，
不能拿其它实验的 checkpoint 冒充本次选优结果。lean 模式保留 OP 赢家的必要权重，
清理已完成的落选 OP 权重；正式训练仍保留可独立重载的最终模型。
