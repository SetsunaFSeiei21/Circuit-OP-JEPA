"""多电路联合搜索、训练和评估，至少选择两个电路。在 VS Code 中直接运行，或用 --help 查看命令行选项。"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

# 修改这里的默认值即可。命令行传入的参数优先。
CIRCUITS = ['two_stage_folded_opamp', 'Opamp1']
MODELS = ['mlp_pin']
SAMPLES_PER_CIRCUIT = 1000  # 每个电路划分前的样本上限，使用 'all' 读取全部
SAMPLING_SEED = 17
SEEDS = [17]
DEVICE = 'auto'  # auto / cuda / cpu
SMOKE = False  # True 时缩短训练轮数，每个电路最多取 100 条
RAW_ROOT = ROOT / 'runs/raw/full_data'
MODE = 'all'  # all / search / train
FIXED_CONFIG = False  # 直接使用模型配置时改为 True，并设置 MODE = 'train'
SEARCH_SEED = 11


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    from final_exam.multi_circuit.launch_pin import main

    main(local_defaults=dict(
        circuits=CIRCUITS, mode=MODE, fixed_config=FIXED_CONFIG, search_seed=SEARCH_SEED,
        models=MODELS, seeds=SEEDS, device=DEVICE, raw_root=RAW_ROOT,
        samples=SAMPLES_PER_CIRCUIT, sampling_seed=SAMPLING_SEED, smoke=SMOKE,
    ))
