# 器件级 DC OP 对照实验

本目录独立比较原 OP 预测器与 LASD v7/v9 的 OP 变体。输入是器件身份、拓扑和设计参数，输出是每个有效器件的 OP 字段。真实 OP 仅作为监督标签；不训练下游性能预测器，不要求性能指标标签可用，也不执行超参数搜索。

## 三个模型

| `MODELS` 名称 | OP 表示与输出 |
| --- | --- |
| `op_device_baseline` | 原器件级 `SE → PE` 编码器，取最后 PE 表示，经过原共享 OP MLP |
| `op_device_lasd_v7` | PE 注意力多阶统计，图与层间上下文打分，逐节点逐头融合各 PE 表示，与最后 PE 表示相加，经过原共享 OP MLP |
| `op_device_lasd_v9` | v7 的基础上，在 OP 编码器各 PE 内加入 Hyper Connection，并在最终残差相加之后、OP MLP 之前加入 LayerNorm |

三者均从头训练。相同 seed 下先初始化共同的编码器和 OP MLP，再初始化新增分支，使共同参数的初值一致。不同架构的训练过程会消费不同数量的随机数，因此不承诺后续 dropout 掩码逐步相同。

这里的 OP 预测器始终是**器件级**，不会先展开为引脚 token；模型名称不带 `pin`。输出 MLP 在所有器件之间共享。OP 字段顺序、数值变换和训练集支持范围沿用原 OP 预训练规则。

### v7/v9 的计算与梯度边界

1. 只收集各 PE 的 Self-Attention 与 PE 输出，包括 PE1；不收集 SE 的分数。
2. 保留原注意力 mask，在 softmax 后、attention dropout 前统计。对于每个 PE、每个头分别计算 `A, A², …, Aᴷ`。矩阵乘法期间保留对角项，不重新施加原 mask，也不重新 softmax；只在统计 Receive/Transmit 时排除对角线。
3. 每阶均计算逐节点逐头的 `R、T、ΔR、ΔT`，以及图内 `mean(R)、std(R)、std(T)` 和它们的跨 PE 差分。第一 PE 的差分置零，属于边界填充。
4. 各阶使用独立输入投影，投影结果相加后进入共用的图上下文、逐节点层间上下文编码器，产生每个节点、每个头的各 PE 融合权重。
5. 分数特征在输入投影之前 `detach`；各 PE 表示只有**用于加权融合的副本**被 `detach`。顺序执行的 PE 主干不截断梯度，最后 PE 的直接残差路径保留梯度。
6. 融合结果不再经过额外 Final Graph Encoder。v9 的 LayerNorm 位于残差和之后。

注意三个解释边界：

- PE 内原顺序为 Self-Attention → 参数 Cross-Attention → FFN。PE1 的注意力尚未融合当前样本的连续设计参数；PE1 的完整输出已经融合参数。融合权重还利用其他 PE 的分数，所以同拓扑样本的 PE1 分数相同不意味着 PE1 的融合权重相同。
- 注意力路径包含原 GRAPH token，且原编码器使用局部/全局 mask。`aggregation_distance` 表示**注意力矩阵的传播阶数**，不能直接解释成物理电路图的最短路径距离。
- “逐头融合”沿用现有 LASD：将经过共享输出归一化、投影的 PE 表示分成连续的 `heads` 组通道。它不等同于取原 MHA 输出投影之前的独立 head 张量。

## 修改配置

主要修改 `final_exam/op_test/configs/default.json`，其中没有下游性能模型的结构配置。

| 位置 | 用途 | 默认值 |
| --- | --- | --- |
| `op_predictor.model.dim` | OP 编码器宽度 | 128 |
| `op_predictor.model.heads` | 注意力头数，必须整除宽度 | 8 |
| `op_predictor.model.encoder_layers` | SE 与 PE 的总层数 | 6 |
| `op_predictor.model.cross_layers` | PE 数量 | 3 |
| `op_predictor.model.ffn_dim` | 编码器 FFN 隐藏宽度 | 512 |
| `op_predictor.model.dropout` | 原 OP 编码器 dropout | 0.1 |
| `op_predictor.training.epochs` | 每个模型、每个 seed 的最大训练轮数 | 30 |
| `op_predictor.training.lr` | OP 训练学习率 | 0.0001 |
| `op_predictor.training.batch_size` | OP 训练 batch size | 32 |
| `op_predictor.training.patience` | 验证集早停耐心值；0 关闭早停 | 10 |
| `op_test.lasd.aggregation_distance` | v7/v9 最大注意力传播阶数 K | 2 |
| `op_test.lasd.hidden_dim` | LASD 分支投影宽度 | 128 |
| `op_test.lasd.dropout` | LASD 打分分支 dropout | 0.0 |
| `op_test.lasd.hyper_connection_streams` | v9 的 HC 残差流数量 | 4 |
| `op_test.save_predictions` | 是否额外保存逐观测预测 gzip 文件 | false |

SE 数量为 `encoder_layers - cross_layers`。例如总层数 8、PE 数量 5，就是 3 个 SE 和 5 个 PE；分数与融合权重的层数随 PE 数量变化。OP 输出是共享 MLP，因此性能模型的 `decoder_layers/decoder_ffn_dim` 不控制这个输出头。

样本量在 `dataset.max_samples_per_circuit` 设置：`null` 取全部；正整数表示每个电路先随机抽取该总量，再划分训练/验证/测试集。上限大于或等于该电路样本数时取全部。`sampling_seed` 控制抽样，`split_seed` 控制划分，两者都独立于模型训练 seed。默认比例为 0.8/0.1/0.1，重复设计组不会跨 split。

归一化和 OP 支持范围只用训练数据拟合。多电路默认 `normalization.weighting="equal_circuit"`，这是拟合归一化统计的权重，不表示把各电路的 R² 直接平均成 pooled R²。可以用 `normalization.op_fields` 选择 OP 字段；默认 `null` 沿用已有字段选择规则。

`--smoke` 仅缩短训练，不自动减少原始数据导入量。快速验证请同时在配置中调小 `max_samples_per_circuit`。

## 启动单电路或多电路实验

在仓库根目录运行。首先编辑对应脚本最上面的 `CIRCUITS`、`MODELS`、`SEEDS`、`CONFIG` 和集群设置。

单电路：每个电路单独提交一个作业，各作业内顺序运行所选模型与 seed。

```bash
bash final_exam/op_test/train_single.sh --dry-run
bash final_exam/op_test/train_single.sh
```

多电路：至少选择两个电路，提交一个联合训练作业。每个模型、每个 seed 都在全部所选电路上训练；不是分别训练后合并报告。

```bash
bash final_exam/op_test/train_multi.sh --dry-run
bash final_exam/op_test/train_multi.sh
```

`--dry-run` 只打印命令，不创建结果目录，不提交作业。`--local` 在当前环境/计算资源中执行；GPU 训练应在已经申请到 GPU 的计算节点内使用它。

```bash
bash final_exam/op_test/train_single.sh --local --smoke
```

环境变量优先于脚本默认值。例如 login1：

```bash
export JEPA_CONDA_HOME=/public/home/202411094934/anaconda3
export JEPA_CONDA_ENV=newbase
bash final_exam/op_test/train_multi.sh
```

login04 对应的默认 Conda 根目录为 `/share/software/anaconda3`。分区、账户、CPU、GPU、内存和时限可通过脚本中的 `SLURM_*` 变量修改。默认账户 `b_phzhwu`、分区 `ex01A800`。

每次提交保存源码快照与配置快照，作业执行快照中的代码。提交后修改工作区的脚本或配置不会改变已提交实验。

## 训练、结果与恢复

所有产物都留在本目录下：`results/` 保存实验结果，`logs/` 保存训练日志，`hpc_logs/` 保存 Slurm 日志和提交记录，`data_cache/` 保存可复用的压缩规范数据。提交命令会打印本次实际路径。

数据仅准备一份供同次实验的模型与 seed 复用。原始数据不会被修改；规范数据使用压缩缓存和同文件系统硬链接。数值表保存在 CPU，只有当前 minibatch 送到训练设备。完整规范 JSON 仍需在主机内存中解析，因此大规模联合训练仍应申请足够内存。

每个任务位于 `training/seed_<seed>/<model>/`，主要文件为：

| 文件 | 内容 |
| --- | --- |
| `checkpoint.pt` | 验证集选择的模型，支持重建与推理 |
| `report_val.json`、`report_test.json` | 每个电路和合并样本的逐 OP 字段指标 |
| `cost.json` | 参数量、训练时长、训练轮数、优化步数及选择信息 |
| `history.json` | 训练/验证损失历史 |
| `architecture.json` | 本模型实际采用的结构、分数与梯度边界 |
| `status.json` | 任务完成或失败状态 |

实验根目录的 `data/manifest.json`、`data/cohort.json` 保留实际抽样及各 split 的样本 ID；`data/preprocessing.json` 保存训练集拟合的变换与词表，`data/support.json` 保存训练期 OP 支持范围。`data_pin/data_pin.json.gz` 是本次规范数据的压缩链接。`config.json` 是生效配置，`submitted_config.json` 是提交时的原配置，`launch.json` 记录提交与源码信息。

沿用原 OP 损失：在有效监督掩码下计算归一化 OP 字段 MSE，再对有观测的字段等权平均。Checkpoint 与早停只使用验证集损失；测试集不参与模型选择。模型推理的支持掩码来自训练期记录的器件类型/物理模型支持，不读取待预测样本的 OP 标签。

失败后恢复已有实验，不必重新训练已完成的模型/seed：

```bash
python3 final_exam/op_test/launch.py \
  --resume-run /绝对路径/final_exam/op_test/results/已有实验目录
```

也可以设置脚本的 `RESUME_RUN` 再运行。恢复使用实验保存的电路、模型、seed、配置、源码和环境设置；更改结构或训练超参数应新开实验。完整 epoch 边界的恢复包含优化器、随机数和早停状态，未完成的当前 epoch 会重跑。不要同时提交两个恢复作业写同一个结果目录。

## 查看与重新统计

每个模型、每个 seed 评估完成后，训练日志会立即打印验证集和测试集的逐 OP 字段指标，包括有效器件标签数、MAE、RMSE、R²、归一化 MSE/RMSE 及覆盖情况。多电路同时打印 pooled 和各电路的表格。输出同时写入 `logs/<run>/run_*.log`、对应模型的 `seed_<seed>/<model>/attempt_*.log` 和 Slurm 标准输出；恢复时跳过的已完成任务会在本次总日志中重新打印保存的报告。

已经提交的作业仍使用旧源码快照，不会自动增加这些日志。可以用下面的命令读取已有报告，**不加载模型、不重新训练、不需要 GPU/PyTorch、不修改原结果**：

```bash
python3 -m final_exam.op_test.report_log \
  --run /绝对路径/final_exam/op_test/results/已有实验目录
```

默认显示全部已保存模型与 seed 的 test 报告；可以用 `--splits val test` 同时查看验证集，或用 `--models op_device_lasd_v7 --seeds 17` 过滤。`--run` 后可填写多个实验目录。将输出接到 `tee /自己的日志路径/op_test_reports.log` 可另存为文本。未完成评估的任务没有报告，不会凭空补结果。

每个字段按原始物理单位报告 MAE、RMSE、R²，并报告归一化误差。先为每个 seed 计算指标，再在全部已完成的指定 seed 上计算 `mean ± std`，其中 `std` 是样本标准差（`ddof=1`）。单 seed 的标准差记为 `null/NA`，不写成 0；缺失、常数目标等无法定义 R² 的情况也明确记为无值。

多电路报告有两种视图：

- **逐电路**：各电路、各 OP 字段分别计算指标及多 seed 均值/标准差。
- **Pooled**：每个 seed 先把所有电路同一个 OP 字段的有效器件观测合并，再计算 MAE、RMSE、R²，最后统计多 seed 均值/标准差。不会平均各电路 R²，也不会把不同单位的 OP 字段混成一个 R²。器件/观测更多的电路在 pooled 视图中占比更大。

结果目录下的汇总文件：

| 文件 | 内容 |
| --- | --- |
| `summary.json` | 全部统计、成本、任务状态和不完整实验提示 |
| `summary_per_circuit.csv` | 逐电路、逐字段的均值与标准差 |
| `summary_pooled.csv` | 合并电路后的逐字段均值与标准差 |
| `summary_seed_details.csv` | 各 seed 的原始指标 |
| `summary_costs.csv` | 参数量和训练成本统计 |
| `summary_tasks.csv` | 完成/未完成任务清单 |

重新统计不加载模型，也不需要 GPU：

```bash
python3 -m final_exam.op_test.summarize \
  --run /绝对路径/final_exam/op_test/results/已有实验目录
```

默认不挑最好/最差 seed。若实验尚未完成，汇总明确列出缺失任务和实际 seed 数，应在对照时检查各模型的 seed 覆盖是否一致。默认关闭逐观测预测文件以减少存储；启用 `op_test.save_predictions` 后才额外保存压缩预测记录。

## 重建已保存模型

完成的 checkpoint 自带重建所需的训练期预处理、字段支持和结构信息：

```python
from final_exam.op_test.run import load_checkpoint

model, payload = load_checkpoint(
    ".../training/seed_17/op_device_lasd_v9/checkpoint.pt", device="cuda"
)
preprocessing = payload["preprocessing"]
contract = model.architecture_contract
```

推理 batch 必须使用这份保存的预处理构造，并保留原始器件排序和拓扑 mask。`model(batch)` 返回归一化 OP 预测及其支持掩码；不得重新用待预测数据拟合归一化。需要诊断时调用 `model(batch, return_scores=True)`，可额外获得分数与融合权重；保存诊断张量前再 `detach`。基线没有 LASD 分数分支。
