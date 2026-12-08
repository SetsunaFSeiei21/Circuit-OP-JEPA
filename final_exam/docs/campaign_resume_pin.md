# 单电路搜索 / 多电路实验超时续跑

两个入口用于手动重新提交已有实验。每次获得新的 Slurm 作业号和本次申请的时限，
继续使用原 campaign，不重新创建搜索网格，也不更换源码快照。

| 实验类型 | 续跑入口 | 数组索引的含义 |
| --- | --- | --- |
| 单电路独立搜索 | `single_circuit_search/resume_single_pin.sh` | 原电路索引 |
| 多电路联合训练 | `multi_circuit/resume_multi_pin.sh` | 原模型索引 |

## 使用方式

在仓库根目录执行，将路径替换成原实验目录。单电路搜索必须传入父 campaign，
不要传 `circuits_pin/<电路>` 子目录。无需读取全量数据或在登录节点安装 PyTorch。

```bash
bash final_exam/single_circuit_search/resume_single_pin.sh \
  --campaign "$HOME/python_project/Circuit-OP-JEPA/final_exam/single_circuit_search/results_pin/single_search_实际实验名_pin" \
  --time 10-00:00:00 --mem 150G --dry-run

bash final_exam/multi_circuit/resume_multi_pin.sh \
  --campaign "$HOME/python_project/Circuit-OP-JEPA/final_exam/multi_circuit/results_pin/multi_实际实验名_pin" \
  --time 10-00:00:00 --mem 150G --dry-run
```

预览显示原实验、模式、数组映射及提交命令。确认路径、资源和索引后，去掉 `--dry-run`
执行同一条命令即可提交。脚本不会自动无限重交；再次超时后可以再次运行。

`--time` 是新作业的时限，仍受分区/账户限制。`--mem` 是主机内存，不是 GPU 显存。
两项必须显式提供，或者设置 `SLURM_TIME` / `SLURM_MEM`；示例中的 150G 应按实际需求修改。
这样旧任务即使申请过 150G，也不会在续跑时静默退回启动脚本的 80G 默认值。
可选资源参数为 `--cpus`、`--account`、`--partition`、`--max-concurrent`。
这些参数沿用现有提交入口的默认值；换集群或账户时请显式指定。

## 只续跑部分数组元素

例如原数组任务 `802881_4` 超时，`4` 是原数组索引：

```bash
bash final_exam/single_circuit_search/resume_single_pin.sh \
  --campaign /完整路径/single_search_实际实验名_pin \
  --indices 4 --time 10-00:00:00 --mem 150G
```

多个索引写作 `--indices 0 3 4`。多电路入口同样支持此参数。
索引不会重新编号，含义以原 campaign 的电路/模型顺序为准。
不指定时重新提交整个原数组，底层 worker 复用已完成的 trial 和正式 seed。

实际提交前会检查当前账号的 Slurm 队列；同一 campaign 还有运行、排队或清理中的作业时，
脚本拒绝提交并列出作业号。先等待这些作业结束，或根据任务意图处理它们后再执行。
包括依赖尚未解除的旧 summary。脚本不会自动取消现有作业。
`--dry-run` 只做离线预览，不查询调度器，也不创建作业或锁文件。

多电路续交重新建立 prepare → models → summary 依赖链。已存在有效 `ready_pin.json`
时，prepare 校验共享文件后跳过准备计算。单电路续交仍由每个电路任务依次准备、搜索、训练和汇总。
新的提交记录保存在原 `hpc_logs_pin`，旧日志和训练尝试保留。

## 恢复边界

- 已完成的 trial / 正式 seed：校验保存的结果后复用，不重新优化模型。
- 未完成的神经网络阶段：有可用 epoch 检查点时，恢复权重、优化器、随机数状态及早停状态；
  从最后完整的训练＋验证 epoch 之后继续，中断的那个 epoch 重做。
- 准备阶段：缓存数据可复用，但没有逐样本统计断点，未完成的准备计算会重做。
- XGBoost：未完成的 trial / seed 重新拟合，不支持 boosting 轮数断点恢复。
- 旧实验缺少 epoch 检查点时，按原快照的恢复能力重启对应阶段；best-only 权重不等于完整断点。
- 旧快照按最新元数据完整的 attempt 选择恢复来源；如果它在重新初始化时再次中断，且尚未保存
  checkpoint，可能无法自动追溯更早 attempt 中的检查点。保留所有尝试，不要手动删文件。

OP 或下游最优配置已经锁定时，续跑沿用该选择，不重新竞争已排除的失败候选。
未锁定的搜索阶段可以重试未完成/失败候选；正式训练继续补齐未完成的 seed。
执行模式默认沿用原提交记录，也可以明确指定 `--mode all|search|train`。
`train` 需要已经锁定配置，或原实验是 fixed-config。

旧实验仍运行其 `source_pin`。拉取新代码能获得新的提交脚本，但不会给旧实验替换训练算法、
归一化方法或恢复实现。不要修改原 `campaign_pin.json`、`plan_pin.json`、`source_pin`，
也不要为恢复而删除锁文件；进程退出后文件锁会自动释放。
