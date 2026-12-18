# LASD v15 的下游层融合

模型名为 `lasd_graph_layer_headwise_detach_pin_v15`。它只改变 [v10](../GRAPH_V10_V11_OP_LASD_pin.md) 的性能预测阶段中送入 Metric Decoder 的表示。器件级 OP 预测器仍为 `op_device_lasd_v7`，按原方式预训练并冻结。v15 和 v10 的参数结构相同。

## 前向和反向

对每个有效节点的每个头，打分器基于多阶注意力统计生成各 PE 层的 logits，沿 PE 层维度做 softmax 得到权重。令 $H_l$ 表示第 $l$ 层投影后的对应通道，$F$ 表示加权和，$\operatorname{sg}$ 表示停止梯度。

$$
F=\sum_{l=1}^{L}\alpha_l\operatorname{sg}(H_l),\qquad
Y_{15}=F+\big(H_L-\operatorname{sg}(H_L)\big).
$$

| 变量 | v10 | v15 |
| --- | --- | --- |
| 前向送入 Decoder 的值 | $F+H_L$ | $F$ |
| 最后一层在前向中的总系数 | $1+\alpha_L$ | $\alpha_L$ |
| 反向从 Decoder 输入直接传给 $H_L$ 的梯度系数 | 1 | 1 |

实现先计算 `last - last.detach()`，避免先加后减引入舍入误差。等价地，可以把 v10 加权分支中最后一层的系数改成 $\alpha_L-1$，同时保留外部的 $H_L$。导出的层权重仍是归一化的 $\alpha$。

反向采用直通估计（STE）。即使最后一层权重很小，主干也能直接收到 Decoder 输入处的梯度。这条梯度是人为指定的替代梯度。浅层仍通过串行 PE 主干获得梯度。分数输入和参与加权的表示副本沿用 v10 的 detach 设置，打分器参数通过 $F$ 正常更新。两种模型的前向值不同，实际损失梯度也可能不同。

## 运行

从仓库根目录执行以下预演。确认电路、资源和网格后，去掉所需命令的 `--dry-run` 即可提交。

```bash
model=lasd_graph_layer_headwise_detach_pin_v15
bash final_exam/single_circuit/train_lasd_moe_pin.sh --graph-layer-detach-v15 --dry-run
bash final_exam/single_circuit_search/train_single_pin.sh --models "$model" --dry-run
bash final_exam/multi_circuit/train_multi_pin.sh --models "$model" --dry-run
```

两套搜索默认先比较 4 个 OP 候选，再比较 6 个下游候选。下游 `op_transfer.lr` 固定为 `0.0001`，`model.dropout` 固定为 `0.1`。各自的 `configs_pin/search_spaces/` 目录有独立的 v15 文件。对照实验时应对齐 v10 和 v15 的搜索范围、数据划分和种子，仓库中的 v10 默认网格还会搜索下游学习率。

检查点的架构记录中，`residual_connection` 为 `none`，`last_pe_gradient` 为 `straight_through_identity`。已有实验续跑时仍使用原先保存的源码和计划。
