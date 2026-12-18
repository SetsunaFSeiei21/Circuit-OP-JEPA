# 单电路独立网格搜索

**[ACCFormer v2、v3、v4](../docs/accformer_lasd_pin.md)** 将 LASD 应用于全部 ACCFormer Encoder 层，保留指标查询 Decoder。两套归一化版本均直接预测性能，无需 OP 预训练。

**[LASD v15](../docs/lasd_v15_pin.md)** 沿用 v10 的 OP 预测器和打分器。下游 Decoder 只接收逐头加权和，反向通过直通估计把梯度传给最后一层 PE。

**[LASD v14a 与 v14b](../docs/lasd_v14_pin.md)** 在 v10 性能预测阶段加入逐头注意力总变差距离，分别比较相邻 PE 和相隔两层的 PE。OP 预测器沿用 v10。建议用至少 3 个 PE 对比。

**补齐失败搜索与 seed**：独立修复实验会补齐搜索后重新选优；赢家不变时复用正式结果，变化时重训全部正式 seed。[修复脚本与结果复用规则](../docs/campaign_repair_pin.md)。

**超时续跑**：新增专用手动续交脚本，支持原 campaign、指定数组索引、资源覆盖和重复作业检查。[使用方法与断点恢复边界](../docs/campaign_resume_pin.md)。

**LASD v_12 / v_13**：已提供各自的 `configs_pin/models/` 配置与 `configs_pin/search_spaces/` 网格。v_12 使用普通冻结 OP＋下游 v7/LayerNorm；v_13 的 OP 与下游均使用无 HC 的 LASD/LayerNorm。每个电路独立搜索并训练。

```bash
bash final_exam/single_circuit_search/train_single_pin.sh --dry-run --models \
  lasd_graph_layer_headwise_detach_pin_v_12 \
  lasd_graph_layer_headwise_detach_pin_v_13
```

也可在脚本的 `MODELS` 中选取这两个模型；去掉 `--dry-run` 后提交。新增网格沿用 v7 / v10 的搜索预算：v_12 为 1 个固定 OP 候选＋12 个下游候选，v_13 为 4 个 OP 候选＋12 个下游候选。v_13 的 `op_predictor.lasd.*` 与 `lasd_moe_pin.*` 独立搜索；两者都不支持 HC 流数搜索。[完整定义与入口](../docs/lasd_norm_variants_pin.md)

每个电路独立导入数据、划分 train/val/test、拟合归一化、搜索超参数和训练正式模型。
一次提交可选多个电路，**每个电路一个 Slurm 数组任务**；任务内部按 MODELS 顺序完成
各模型的搜索与正式 seeds。同名模型在不同电路可以得到不同的最佳配置。

默认设置与已确认的实验协议：

| 项目 | 设置 |
|---|---|
| 电路 | `two_stage_folded_opamp`、`Opamp1` |
| 模型 | `mlp_pin`、`xgboost_pin`、`gat_pin`、`deepgen_supervised_pin`、`deepgen_op_pretrained_pin`、`gtn_pin`、`zerosim_supervised_pin`、`accformer_pin`、`device_op_cascade_pin` |
| 搜索 seed | 11 |
| 正式 seeds | 17、29、43、102、2026、3407 |
| 性能选参 | 本电路各有效性能指标的验证集 R² 等权平均最高 |
| OP 选参 | 先选 OP 验证集归一化逐字段等权 MSE 最低，再锁定 OP 搜索性能模型 |
| 正式 OP 训练 | 各正式 seed 从头训练自己的 OP predictor，然后冻结；不继承搜索权重 |
| 数据 | 默认全量；80/10/10 分组划分；split_seed=17；无 OOD |
| 并发 | 默认最多两个电路任务；一个任务内部不并行训练模型或参数组合 |
| Slurm | 沿用 multi_circuit 的 8 CPU、1 GPU、80G 内存、10 天；脚本支持环境变量覆盖 |

支持范围与 `multi_circuit` 的搜索注册表一致，包括 LASD v10/v11、v_12/v_13、v14a/v14b 和 v15。
普通 `single_circuit_pin` 和 `multi_circuit` 的默认训练行为保持原样。

## 配置与启动

编辑 `train_single_pin.sh` 顶部的 CIRCUITS、MODELS、SEEDS、集群与 Conda 设置。
默认脚本会正式提交；`--dry-run` 只打印计划和提交命令，不创建结果目录或提交作业。

```bash
bash final_exam/single_circuit_search/train_single_pin.sh --dry-run
bash final_exam/single_circuit_search/train_single_pin.sh
```

每个模型共用一份配置和搜索范围；各电路独立搜索，不共用最佳参数或模型权重：

- `configs_pin/protocol_pin.json`：采样数量、划分、归一化、默认 seeds、每模型最大搜索次数。
- `configs_pin/models/<model>.json`：该模型固定设置、OP 与性能端独立训练预算。
- `configs_pin/search_spaces/<model>.json`：`grid` 与可选 `op_grid`。

启动脚本中的 seeds 会显式传给 launcher，优先于 protocol 中的 seeds。
电路名单以脚本 CIRCUITS 为准，模型 JSON 的 dataset 被提交计划中的单电路 protocol 替换。
例如 LASD v10/v11 的 `op_predictor.lasd` 与 `lasd_moe_pin` 分别控制两侧 LASD。
新增注册模型没有配置文件时，可执行：

```bash
python final_exam/single_circuit_search/launch_pin.py --init-model MODEL_NAME
```

`op_grid` 的组合数与 `grid` 的组合数相加，构成每个电路、每个模型的搜索预算。
DeepGEN 迁移 encoder，因此性能候选必须与选定 OP encoder 兼容，不兼容候选会明确记录。
性能训练 loss 仍沿用模型的原有训练目标；验证平均 R² 用于性能 checkpoint 与配置选择。
搜索阶段不评估 test；正式多 seed 完成后保存 test 预测与报告。

OP 和下游搜索均允许部分 trial 失败：仅从 `status=complete` 且验证分数为有限数值的候选中选优，
OP 取最小验证损失，下游取最大验证宏 R²。失败或分数无效的候选继续保留在状态、日志及汇总中。
只要该阶段有有效候选，就继续后续搜索或正式训练；全部候选无效时明确报错。
两个阶段的选参 JSON 中，`search_summary` 记录总候选数、成功有效候选数及排除的 trial ID。

## 结果与日志

一次提交保存到 `results_pin/single_search_<时间戳>_<唯一标识>_pin/`。

| 相对于总实验目录的路径 | 内容 |
|---|---|
| `campaign_pin.json`、`plan_pin.json` | 本次提交的电路、模型、seeds、所有搜索计划与来源摘要 |
| `source_pin/` | 提交时的只读源码快照，包含本地未提交的有效源码修改 |
| `circuits_pin/<circuit>/data_pin/` | 该电路独立的数据划分、归一化与数据缓存引用 |
| `circuits_pin/<circuit>/op_search_pin/`、`search_pin/` | 两阶段候选及验证结果 |
| `circuits_pin/<circuit>/selected_op_pin/`、`selected_pin/` | 该电路每个模型的最佳 OP 与完整配置 |
| `circuits_pin/<circuit>/training_pin/` | 正式各 seed 模型与逐样本预测 |
| `circuits_pin/<circuit>/reports_pin/summary_pin.xlsx` | 单电路汇总 |
| `reports_pin/summary_pin.xlsx` | 总汇总表，按电路保留结果，不混合电路计算 R² |

Slurm 输出在任务目录的 `hpc_logs_pin/<实验名>/`，详细训练日志在 `logs_pin/<实验名>/<电路>/`。
`submission_latest_pin.json` 的 `array_circuits` 给出数组索引对应电路；数组元素数量是电路数。
各电路任务在每个模型结束后刷新汇总，使用文件锁避免并发写冲突。部分失败会明确记录，
总表保留已完成结果与未完成状态，不将残缺实验标为完整。
均值和样本标准差按正式训练 seeds 计算；单 seed 标准差留空，未定义 R² 保持缺失。

## 恢复与存储

```bash
bash final_exam/single_circuit_search/train_single_pin.sh --campaign /absolute/path/to/campaign --dry-run
bash final_exam/single_circuit_search/train_single_pin.sh --campaign /absolute/path/to/campaign
bash final_exam/single_circuit_search/summarize_pin.sh /absolute/path/to/campaign
```

恢复使用原有源码快照、网格、采样、划分和 seeds，当前 Bash/JSON 修改不改变旧实验。
更新仓库不会替换旧 campaign 的源码快照；新的部分失败选优策略用于更新后新建的 campaign。
尚未选优的阶段可重试失败候选，已完成候选跳过；OP 或下游配置一旦锁定，续跑就复用该阶段选择，
不再重试被排除的候选或更换赢家。想重新搜索须新建 campaign。
未完成的正式 seed 仍会重试；神经网络从上一个完整 epoch 恢复，XGBoost 中断重新拟合。
某模型全部候选无效或正式训练失败时，同电路其余模型仍顺序尝试，任务最终返回失败；重提该 campaign 可补齐。
新实验默认 lean：共享压缩数据，搜索保留必要赢家权重，正式各 seed 保留最终模型，
失败或未完成阶段保留恢复点。数据压缩减少磁盘使用，不代表 JSON 解析峰值内存降低。

可选 `--mode search` 或 `--mode train` 用于分阶段运维，默认 `all` 自动搜索后正式训练。
`--smoke` 将每电路样本上限限制到 100 并使用既有短训练预算，不用于科学结果比较。
`--local --device cpu` 可运行本地小数据检查；GPU 正式训练仍通过 Slurm 分配资源。
依赖见 `final_exam/requirements_pin.txt`；总汇总另使用 multi_circuit 已依赖的 openpyxl。
