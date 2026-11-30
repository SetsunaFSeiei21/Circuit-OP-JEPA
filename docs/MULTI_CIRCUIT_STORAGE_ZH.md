# 多电路实验的磁盘存储策略

新建 `multi_circuit` 实验默认使用 `lean` 模式。优化保存方式，不更改训练数据、
样本顺序、划分、归一化、随机种子、损失或验证集选参规则。正式 seed 仍从头训练。

## 设置位置

`final_exam/multi_circuit/train_multi_pin.sh` 顶部：

```bash
STORAGE_MODE="lean"
DATA_CACHE_DIR="$HERE/cache_pin/data"
```

`lean` 是默认推荐设置；`full` 保留全部 trial 的神经网络检查点和旧的数据复制方式。
XGBoost 的特征表始终属于临时文件，两种模式均在拟合结束后释放。
提交时会打印并在 `campaign_pin.json.storage` 保存策略。

```bash
bash final_exam/multi_circuit/train_multi_pin.sh --dry-run
bash final_exam/multi_circuit/train_multi_pin.sh
```

等价的 Python 入口支持 `--storage-mode lean --data-cache-dir /路径/cache_pin/data`。

## 默认保存什么

| 内容 | lean 行为 |
| --- | --- |
| 完整 canonical 数据 | 紧凑 JSON＋gzip，直接生成压缩文件；相同输入跨 campaign 共享 |
| manifest、preprocessing、cohort、pin schema | 内容相同的普通 JSON 使用硬链接共享，读取格式不变 |
| 搜索中尚未完成的任务 | 保留可恢复的阶段 best/last、优化器与随机数状态 |
| 已完成搜索 trial | 全部保留验证指标、逐样本预测、配置、历史、训练成本 |
| 搜索最终模型 | 只保留验证集当前最优 trial；并列时按原 trial ID 排序规则选择 |
| 正式多 seed 实验 | 每个完成 seed 均保留最终模型、测试逐样本预测、报告、配置、历史和成本 |
| 已完成阶段的 last | best 完整落盘后释放 last 中不再需要的优化器状态 |
| 已完成任务的阶段/shared 权重 | 最终模型及报告/预测确认存在后释放；未完成任务不处理 |
| XGBoost 展平特征表 | 每次拟合临时生成，成功或 Python 异常后关闭映射并清理 |

搜索 loser 的模型权重不能再用于事后模型探测；其验证预测和配置仍然完整保留。
如果需要每组搜索参数的模型权重，请在新建 campaign 时用 `full`。
正式模型的最终 checkpoint 包含推理所需的模型参数（含嵌入的 OP predictor），
可以通过现有加载入口回放，不依赖已释放的阶段权重。
完成任务的历史文件可能仍记录旧 stage/shared 路径；`status_pin.json.retention`
记录累计释放数量、大小及最近一次清理的文件列表。

## 共享压缩数据

新路径为 `results_pin/<campaign>/data_pin/data_pin.json.gz`。
旧的 `data_pin.json` 继续支持，现有 legacy campaign 不会被自动改写。
`device_jepa.data.load_dataset` 可读取两种格式。

缓存放在 `multi_circuit/cache_pin/data/<content-key>/`。键包括原始 SQLite、
WAL（若有）、网表、参数网表、元数据的实际内容哈希，以及电路列表、采样数量/seed、
OP state 设置和导入代码版本。学习率、下游模型结构和训练 seed 不导致重复保存数据。
不同原始输入或采样设置不会共用错误的数据。

相同缓存的构建使用文件锁，并在导入前后检查源数据是否变化；未完成文件不会作为
成功缓存使用。首次导入直接输出 gzip，不在磁盘上保留另一份巨大的明文 JSON。
压缩只影响存储，训练读取后仍得到原有 canonical 数据结构。

campaign 内的数据文件是缓存的硬链接，删除缓存目录的名字不会破坏已存在的
campaign 数据。建议缓存与 results 在同一文件系统；跨文件系统会明确提示并退化为
每 campaign 一份压缩副本。元数据共享池则在 campaign 内，整体移动结果仍可读取。
源码快照和 Git 都排除 `cache_pin`，不会把数据缓存再次复制进 `source_pin`。

硬链接的多个路径指向同一份存储。统计总空间时可一次运行：

```bash
du -sh final_exam/multi_circuit/results_pin final_exam/multi_circuit/cache_pin
```

不要分别统计多个硬链接目录后简单相加；某些图形工具显示的是各文件的逻辑大小。

## XGBoost 的临时磁盘峰值

展开特征仍使用原来的 dense float32 表，确保特征值、零填充和训练语义一致。
永久空间不再随 trial/seed 数量累积，但同一时刻的一次拟合仍需要一份 train＋val 表：

`约 4 × (N_train + N_val) × 展平后的特征维度` 字节，另加标签和 mask。

若集群提供足够的节点本地 scratch，可在提交前设置：

```bash
export JEPA_XGBOOST_TMPDIR=/实际可用的节点本地临时目录
```

该目录必须在计算节点上可用。未设置时临时目录位于当前 trial 输出目录。
分配前打印预计占用并检查文件系统剩余空间；该检查无法识别更小的用户配额。
`cost_pin.json.temporary_table_bytes` 记录这次表的大小。

正常结束或 Python 异常会清理临时表。SIGKILL、节点断电等无法执行清理逻辑，
可能遗留 `.xgboost_tables_pin_*`；暂停的进程仍可能使用这些文件，不能当作已退出。
本次修改不自动扫描并删除用户旧结果。

## 恢复与旧实验

已有 campaign 继续使用保存的 `source_pin` 快照和存储策略。只 `git pull` 不会让旧
作业自动启用新策略，也不要手动替换旧快照绕过完整性校验。
要使用 lean，请拉取后新建 campaign，`CAMPAIGN=""`。

lean campaign 按原命令恢复：

```bash
bash final_exam/multi_circuit/train_multi_pin.sh --campaign /原结果目录 --mode all
```

已完成 trial/seed 根据保留的状态、报告与预测跳过；未完成任务从可用 epoch
checkpoint 恢复。清理只作用于已经完整完成、任务锁空闲且必要产物存在的任务。
如果原结果/checkpoint 已被手工删除，代码不能恢复那些被删除的训练进度。
