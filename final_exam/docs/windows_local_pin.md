# Windows 本地 PIN 实验

在 VS Code 里选好 Python 解释器，打开对应的 `train_local_pin.py`，修改文件顶部的变量后直接运行。也可以从仓库根目录在 PowerShell 执行下方命令。命令行参数优先。三个入口都使用当前解释器，不需要 Bash、WSL 或 Slurm。

| 任务 | Python 入口 | 训练方式 |
|---|---|---|
| 单跑 | `final_exam/single_circuit_pin/train_local_pin.py` | 单个电路，直接用指定配置训练 |
| 单电路搜索 | `final_exam/single_circuit_search/train_local_pin.py` | 每个电路独立选超参数，分别训练 |
| 多电路搜索 | `final_exam/multi_circuit/train_local_pin.py` | 至少两个电路共同选超参数，联合训练 |

## 准备环境和数据

使用 Python 3.10 或更高版本。已有训练环境可以直接用。首次安装依赖后检查 PyTorch 能否识别 GPU。

```powershell
python -m pip install -r .\final_exam\requirements_pin.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

默认从 `runs/raw/full_data` 读取原始电路。每个电路子目录需要 `sampling_history.sqlite3` 和同名的 `.sp` 网表，请保留网表引用的参数文件及电路元数据。已有本地数据可传入 `--raw-root "D:\电路数据\full_data"`，路径指向包含各电路文件夹的父目录。建议把项目放在较短的路径下，方便在资源管理器中打开深层结果文件。

## 先跑一个小实验

快速验证完整导入、训练和 Excel 导出流程。

```powershell
python .\final_exam\single_circuit_pin\train_local_pin.py --circuit 5t_ota --models mlp_pin --samples 100 --smoke
```

固定配置训练 LASD v10。用同一组样本训练多个模型时，模型名以空格分隔。

```powershell
python .\final_exam\single_circuit_pin\train_local_pin.py --circuit 5t_ota --models lasd_graph_layer_headwise_detach_pin_v10 --config .\final_exam\configs\lasd_moe_pin.json --samples 1000 --seeds 17
```

## 独立搜索与联合搜索

先加 `--dry-run` 查看电路、样本上限、OP 和下游候选数、正式训练次数。预览不读取原始数据库，也不创建实验目录。实际运行时去掉这个选项。

```powershell
python .\final_exam\single_circuit_search\train_local_pin.py --circuits 5t_ota Opamp0 --models mlp_pin accformer_pin --samples 1000 --dry-run
python .\final_exam\single_circuit_search\train_local_pin.py --circuits 5t_ota Opamp0 --models mlp_pin accformer_pin --samples 1000
python .\final_exam\multi_circuit\train_local_pin.py --circuits 5t_ota Opamp0 --models mlp_pin --samples 1000
```

两种搜索都使用各自目录中的 `configs_pin/models` 和 `configs_pin/search_spaces`。本地顺序运行，默认用搜索种子 11 选优，再用正式种子 17 训练。只想比较架构时，可跳过整个网格。

```powershell
python .\final_exam\multi_circuit\train_local_pin.py --circuits 5t_ota Opamp0 --models accformer_pin --samples 1000 --mode train --fixed-config
```

## 样本数和随机种子

| 参数 | 本地默认值 | 含义 |
|---|---|---|
| `--samples` | `1000` | 每个电路划分前的样本上限。超过可用数量时取全部，`all` 取消上限 |
| `--sampling-seed` | `17` | 决定抽取哪些样本 ID |
| `--seeds` | `17` | 正式训练种子，可指定多个，如 `--seeds 17 29 43` |
| `--search-seed` | `11` | 只用于搜索，必须与正式种子不同 |
| `--device` | `auto` | 优先用 CUDA，可指定 `cpu`、`cuda` 或 `cuda:0` |
| `--smoke` | 关闭 | 缩短训练并将每个电路上限降至 100，更小的上限仍有效 |

例如两个电路各有 6 万条记录，`--samples 1000` 会让联合训练使用共 2,000 条样本，再按配置划分训练、验证和测试集。实际各集合数量可能因设计分组而有差异。样本太少时，可能无法有效划分或计算验证 R²，请增大上限。

抽样依据电路名、样本 ID 和抽样种子，不依赖标签、模型、训练随机种子。对相同原始数据，固定抽样种子和数量即可跨入口复用相同的样本 ID。OP 和下游共用同一份划分。抽样发生在读取入选样本的器件 OP 明细之前，原始数据库保持不变。首次缓存校验仍需读取源文件计算摘要。

`--samples` 和 `--smoke` 均保留网格中的候选数量。只想快速看一个模型的结果，可以先单跑或使用 `--mode train --fixed-config`。原有集群脚本继续使用原协议中的样本设置。

## 结果与续跑

各自任务目录的 `results_pin` 保存结果，`logs_pin` 保存训练日志。单跑的报告位于实验目录的 `training_pin/summary_pin.xlsx`，两种搜索的汇总位于 `reports_pin/summary_pin.xlsx`。在 Windows 上重新导出前，请关闭 Excel 中打开的同名文件。

搜索中断时，把程序启动时显示的原实验目录传给同一入口。单电路搜索用父实验目录。下面的路径需替换为实际目录。

```powershell
python .\final_exam\single_circuit_search\train_local_pin.py --campaign ".\final_exam\single_circuit_search\results_pin\single_search_实际目录名_pin"
python .\final_exam\multi_circuit\train_local_pin.py --campaign ".\final_exam\multi_circuit\results_pin\multi_实际目录名_pin"
```

续跑沿用原实验目录、源码快照、设备、样本和计划，跳过已完成的任务。使用 `--mode search` 仅搜索，使用 `--mode train` 训练已选出的配置。续跑时不要传入 `--samples` 或 `--sampling-seed`。要改变样本集请启动新实验。
