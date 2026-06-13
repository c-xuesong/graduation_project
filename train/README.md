# LGA Attention Meta-Training (`train/`)

本目录实现论文“上层训练”（outer-loop meta-training），并保持对现有推理脚本兼容。

## 目标

- 训练对象：`sampling / selection / mutation` 三个注意力子网络参数。
- 外层优化：OpenAI-ES 风格黑盒元优化（antithetic sampling + rank normalization + Adam）。
- 内层优化：直接调用现有 `LearnedGA` / `DiscreteLearnedGA` rollout。
- 输出：可直接传给现有 `--params-path` 的 `.pkl` checkpoint。

## 目录

- `config.py`：训练配置 dataclass。
- `checkpoint_io.py`：legacy JAX pickle 兼容补丁 + ckpt 读写 + 结构校验。
- `task_distribution.py`：交会任务分布（Table-III 基础 + 10/20 混采 + 角度扰动 + 固定验证集）。
- `rollout_adapters.py`：统一 inner rollout 接口。
- `meta_es_trainer.py`：外层 ES 主训练循环。
- `train_attention.py`：训练入口 CLI。
- `eval_checkpoint.py`：候选 ckpt 与 baseline 对比评估。

## 运行

训练（默认 discrete）：

```powershell
.\.venv\Scripts\python.exe train/train_attention.py `
  --variant discrete `
  --init-ckpt lga/algorithms/population_based/2023_04_lga_v4.pkl
```

最小冒烟训练：

```powershell
.\.venv\Scripts\python.exe train/train_attention.py `
  --variant discrete `
  --outer-iterations 3 `
  --es-population 8 `
  --inner-generations 10 `
  --tasks-per-iter 4 `
  --validation-tasks 4 `
  --validate-every 1 `
  --checkpoint-every 1 `
  --run-name smoke_discrete
```

评估 checkpoint：

```powershell
.\.venv\Scripts\python.exe train/eval_checkpoint.py `
  --variant discrete `
  --ckpt train/outputs/smoke_discrete/best_params.pkl
```

## 与现有推理对接

Discrete 推理：

```powershell
.\.venv\Scripts\python.exe calculate_lga_discrete/run_lga_sequence.py --params-path <new_ckpt.pkl>
```

Continuous 推理：

```powershell
.\.venv\Scripts\python.exe calculate_lga/run_lga_sequence.py --params-path <new_ckpt.pkl>
```

