# ACCFormer 的逐层注意力融合

这六个模型只用端子拓扑、器件信息和设计参数预测电路性能。它们保留各自的 ACCFormer 嵌入和指标查询 Decoder，训练时只优化性能预测损失。训练和推理都不调用 OP 预测器，也不读取实测 OP。

| 原归一化位置用 MaskedBatchNorm | 原归一化位置用 LayerNorm | 借用的 LASD 性能分支 | 送给 Decoder 的端子表示 |
| --- | --- | --- | --- |
| `accformer_pin_v2` | `multi_accformer_pin_v2` | v10 | 最后一层表示加逐头加权和 |
| `accformer_pin_v3` | `multi_accformer_pin_v3` | v11 | 使用 Hyper-Connections，最后一层表示与加权和相加后再做 LayerNorm |
| `accformer_pin_v4` | `multi_accformer_pin_v4` | v15 | 前向只使用加权和，反向用直通估计把梯度传给最后一层 |

两组名称都可用于单电路和多电路。选择与对照模型相同的归一化方式，便于比较 LASD 带来的变化。三个版本都会先初始化原生 Encoder 和 Decoder，再创建打分器。在相同配置和相同初始随机状态下，原生参数的初值与相应的 ACCFormer 一致。

## 表示如何流动

1. 每层自注意力沿用 ACCFormer 的预归一化、拓扑掩码和该层端子对偏置。用相同的 Q、K 在 attention dropout 前计算每个头的注意力矩阵。只统计有效端子和外部端口，排除补齐位置。
2. 对同一层同一头的矩阵求 1 到 K 次幂。自环参与矩阵乘法，读取 R、T 时去掉对角线。逐层计算 R、T 的有符号差分，并拼接每张电路的 R 均值、R 和 T 的标准差及其差分。首层差分为零。
3. 每阶得到 `[B, N, 10 × L × H]` 特征。各阶独立投影后求和，送入只使用拓扑和自环掩码的图编码器，再按端子沿层维度编码。每个端子、每个头对 L 层做 softmax，得到 `[B, N, H, L]` 权重。有效位置沿 L 求和为 1，补齐位置为 0。
4. 把每层 FFN 后的 D 维输出划成 H 个连续通道组，按上述权重沿深度加权得到 `F`。v3 在自注意力和 FFN 各用一个独立的 HC 混合器，层间保留各条流，提取层表示时将流求和。
5. 以表中的方式构造 `[B, N, D]` 端子表示。原生 Decoder 让每个指标查询对有效端子做交叉注意力，输出 `[B, 指标数]`。接口附加的均值 token 不参与 LASD 或指标查询。

打分器看到的注意力统计与用于加权的层表示副本均停止梯度。Encoder 内部的逐层计算保留梯度，打分器通过权重接受性能损失的梯度。v4 的具体表达式是 `F + (last - last.detach())`。括号项前向为零，对最后一层的反向导数为单位阵。这是人为指定的梯度估计。

## 配置与检查

- `model.encoder_layers` 决定 L。所有层都参加融合。`model.cross_layers` 只为兼容公共配置保留，搜索配置中为 1，需小于 L。
- `model.dim` 必须能被 `model.heads` 整除。`model.decoder_layers` 控制指标查询 Decoder 的层数。`model.ffn_dim` 影响路由器的 Transformer FFN，ACCFormer 原生 FFN 的隐藏宽度仍等于 D。
- `lasd_moe_pin.aggregation_distance` 决定 K，固定配置默认为 2。`lasd_moe_pin.hidden_dim` 控制打分 MLP 宽度，默认 128。`lasd_moe_pin.dropout` 默认 0。只有 v3 使用 `lasd_moe_pin.hyper_connection_streams`，默认 4 条流。共享模板中的专家数量与 Top-k 设置不参与该路由。
- 两套搜索在各自的 `configs_pin/models/` 和 `configs_pin/search_spaces/` 下按模型名独立配置。默认只搜索 D 取 64、128 和 K 取 1、2、3 的 6 种组合。固定 `model.dropout=0.1`、`op_transfer.lr=0.0001`，没有 `op_grid`。
- 在 Python 中用 `pred, info = model(batch, return_scores=True)` 查看 `power_scores`、`score_features` 和 `layer_weights`。有效位由 `info['valid']` 指示。只需预测时直接调用 `model(batch)`。

以下命令在仓库根目录预览计划，移除 `--dry-run` 后才会提交。默认模型清单保持不变。

```bash
bash final_exam/single_circuit_pin/train_pin.sh --accformer-v3 --dry-run

bash final_exam/single_circuit_search/train_single_pin.sh \
    --models accformer_pin_v2 accformer_pin_v3 accformer_pin_v4 --dry-run

bash final_exam/multi_circuit/train_multi_pin.sh \
    --models multi_accformer_pin_v2 multi_accformer_pin_v3 multi_accformer_pin_v4 --dry-run
```

固定单电路训练每次可选一个预设，支持 `--accformer-v2`、`--accformer-v3`、`--accformer-v4` 和对应的 `--multi-accformer-v2`、`--multi-accformer-v3`、`--multi-accformer-v4`。如需一次训练多个版本，可在脚本的 `MODELS` 中填写完整名称。
