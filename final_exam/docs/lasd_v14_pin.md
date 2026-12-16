# LASD v14a 与 v14b 的注意力分布变化

两个模型都以 [v10](../GRAPH_V10_V11_OP_LASD_pin.md) 为基础。它们沿用同一个器件级
`op_device_lasd_v7` 预测器，预训练后冻结。新增的总变差距离（TV）只用于下游性能预测的层选择。

| 模型 ID | 间隔 s | 5 个 PE 的参考层，按当前层 1 至 5 排列 |
| --- | --- | --- |
| `lasd_graph_layer_headwise_detach_pin_v14a` | 1 | 空、1、2、3、4 |
| `lasd_graph_layer_headwise_detach_pin_v14b` | 2 | 空、空、1、2、3 |

**建议比较两版时将 `model.cross_layers` 设为 3 或以上。** 参考层缺失时该位置补零。
若只有 2 个 PE，v14b 的全部 TV 特征都为零。这里的层号从下游第一个 PE 开始，SE 不参与比较。
局部与全局掩码交替出现，v14a 的距离包含允许关注的节点集合发生变化的影响，v14b 比较相同掩码类型。

## 如何计算与融合

令 $A^{(l,h)}$ 表示第 $l$ 个 PE 第 $h$ 个头在原始掩码和偏置下经 softmax、
尚未经过 attention dropout 的自注意力分布。对每个样本和有效节点 $i$，在 $l>s$ 时计算

$$
D_{i,h}^{(l,s)} = \frac{1}{2}\sum_{j\in\mathrm{valid}}
\left|A_{ij}^{(l,h)} - A_{ij}^{(l-s,h)}\right|.
$$

- TV 使用一阶分布，保留自身和 GRAPH。各层沿用各自的掩码，屏蔽位置为零。排除 padding 的行列。
- 同编号头逐一比较。不同层的同编号头可能学到不同的语义。TV 为 0 表示分布一致，为 1 表示支持集完全分离。
- v10 的 $A$ 至 $A^K$、去对角线的 R/T、相邻层 ΔR/ΔT 和全图统计保持原样。
  `lasd_moe_pin.aggregation_distance` 决定矩阵幂的最高阶 K。模型名称决定 TV 间隔 s。
- TV 张量形状为 `[B,N,L,H]`。逐节点展平为 `L×H` 维，经无偏置线性投影映射到 `model.dim`，
  与原有各阶 MLP 投影之和相加一次，再送入原图与层编码器。两版均增加 `L × H × model.dim` 个权重。
- TV 和 R/T 统计均停止梯度，投影层参与训练。保留原逐头融合、分支 memory 的 detach、最后 PE 的可反传残差和性能指标解码器。
- 每次前向只临时保留所需前几层的 Q/K 和掩码引用，按行块重算参考分布。每个批次独立计算。

## 运行

在项目根目录执行以下命令预览。去掉 `--dry-run` 即按脚本中的电路、种子和集群设置提交。

```bash
# 固定配置单电路。也可以只传 --graph-layer-detach-v14a 或 --graph-layer-detach-v14b
bash final_exam/single_circuit/train_lasd_moe_pin.sh --graph-layer-detach-v14a-v14b --dry-run

# 单电路独立搜索
models=(lasd_graph_layer_headwise_detach_pin_v14a lasd_graph_layer_headwise_detach_pin_v14b)
bash final_exam/single_circuit_search/train_single_pin.sh --models "${models[@]}" --dry-run

# 多电路联合搜索
bash final_exam/multi_circuit/train_multi_pin.sh --models "${models[@]}" --dry-run
```

固定配置入口转交给 `single_circuit_pin/train_lasd_moe_pin.sh`。两种搜索入口分别读取本目录的
`configs_pin/models/` 和 `configs_pin/search_spaces/`。默认网格每模型先选择 4 个 OP 候选中的最优配置，
再搜索 6 个下游候选。OP 保留 v10 的学习率搜索，下游 `op_transfer.lr` 在模型配置中固定为
`0.0001`。若与 v10 做对照，请对齐下游学习率、数据划分及种子。已有实验续跑时使用提交时保存的计划与源码。

## 诊断

开启 `lasd_moe_pin.diagnostic_samples` 后，在验证集导出的 `lasd_moe_scores_pin.csv`
查看 `attention_tv`、`tv_lag`、`tv_reference_pe` 和 `tv_is_boundary_fill`。参考层从 1 开始计数，
补零时留空。原 `delta_is_boundary_fill` 仍然只标记第一个 PE。训练历史的 `SCORE_TV1` 记录投影层
梯度范数。检查点和报告中的 `attention_tv.lag` 用于核对模型版本。
