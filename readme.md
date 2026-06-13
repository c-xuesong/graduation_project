# GEO 交会序列优化项目说明

本项目围绕 GEO 目标序列交会任务，提供以下三类能力：

- 任务评估：基于轨道动力学计算给定访问序列的总速度增量（`total_dv_mps`）与任务时间。
- 求解优化：使用连续 LGA、离散 LGA、普通 GA 三种方法搜索最优交会顺序。
- 元训练：对 LGA 的注意力网络参数进行外层 ES 元优化，得到可直接用于推理的新 checkpoint。

## 1. 项目结构与文件作用

```text
.
├─tool_cal/                        # 轨道计算与任务评估底层工具
│  ├─sequence_mission.py           # 任务级评估入口：evaluate_sequence_total_dv
│  ├─noncoplanar_transfer.py       # 非共面转移计算
│  ├─two_body_orbit.py             # 二体轨道传播
│  ├─cal_pos_real.py               # 状态传播辅助
│  ├─state_rv_2_orbit_element.py   # 状态量 -> 轨道根数
│  └─orbit_element_2_state_rv.py   # 轨道根数 -> 状态量
│
├─lga/                             # 连续表征版 Learned GA（原始实现）
│  ├─algorithms/population_based/learned_ga.py
│  │                                # 连续个体（random-key）+ 学习式采样/选择/变异强度
│  ├─algorithms/population_based/2023_04_lga_v4.pkl
│  └─algorithms/population_based/2023_04_lga_v7.pkl
│                                   # 默认预训练参数 checkpoint
│
├─lga_discrete/                    # 离散表征版 Learned GA
│  ├─algorithms/population_based/learned_ga.py
│  │                                # 直接整数排列个体 + 离散变异算子（swap/reverse/move）
│  └─...
│
├─calculate_lga/                   # 连续 LGA 求解封装（执行层）
│  ├─problem.py                    # 问题注册（paper_table3_first10/20）与适应度定义
│  ├─lga_sequence_solver.py        # 单次/多次重启求解与结果汇总
│  └─run_lga_sequence.py           # CLI 入口
│
├─calculate_lga_discrete/          # 离散 LGA 求解封装（执行层）
│  ├─problem.py
│  ├─lga_sequence_solver.py
│  └─run_lga_sequence.py
│
├─calculate_nomalGA/               # 普通 GA 基线求解（注意目录名是 nomalGA）
│  ├─problem.py                    # 问题配置 + 普通 GA 超参数配置
│  ├─normal_ga_sequence_solver.py  # 锦标赛选择 + OX 交叉 + swap 变异 + 精英保留
│  └─run_normal_ga_sequence.py     # CLI 入口
│
└─train/                           # LGA 注意力网络元训练
   ├─config.py                     # 训练配置 dataclass
   ├─task_distribution.py          # 任务分布采样（10/20 目标混采+轨道角扰动）
   ├─rollout_adapters.py           # 统一 discrete/continuous 内层 rollout
   ├─checkpoint_io.py              # ckpt 读写与 legacy JAX pickle 兼容补丁
   ├─meta_es_trainer.py            # 外层 OpenAI-ES 主循环
   ├─train_attention.py            # 训练 CLI 入口
   ├─eval_checkpoint.py            # ckpt 对比评估（candidate vs baseline）
   └─outputs/                      # 训练输出目录
```

## 2. 核心数据与问题定义

- 当前默认任务来自论文 Table-III 场景：1 个服务星 + 最多 20 个目标星。
- 三套求解器各自通过 `problem.py` 注册问题名，默认支持：
  - `paper_table3_first10`
  - `paper_table3_first20`
- 适应度统一为任务总速度增量（m/s）：`evaluate_sequence_total_dv(...).total_dv_mps`。
- `sequence_base` 默认使用 `one`（1-based 序列），输入序列通常写成 `1..N`。

## 3. 环境与依赖

项目主要依赖（按代码导入）：`numpy`、`jax`、`flax`、`optax`。

建议使用项目虚拟环境运行：

```powershell
.\.venv\Scripts\python.exe -V
```

如果你的环境不是 Windows PowerShell，可将命令中的 `.\.venv\Scripts\python.exe` 替换为对应解释器（如 `python`）。

## 4. 使用流程（推理/求解）

### 4.1 连续 LGA 求解

```powershell
.\.venv\Scripts\python.exe calculate_lga/run_lga_sequence.py --problem paper_table3_first10
```

常用参数：

- `--population-size`：种群大小，默认 `64`
- `--generations`：每次重启迭代代数，默认 `300`
- `--restarts`：重启次数，默认 `3`
- `--params-path`：LGA 参数文件（`.pkl`），默认 `lga/.../2023_04_lga_v4.pkl`
- `--output`：结果 JSON 输出路径

### 4.2 离散 LGA 求解

```powershell
.\.venv\Scripts\python.exe calculate_lga_discrete/run_lga_sequence.py --problem paper_table3_first10
```

参数意义与连续版一致，个体表示改为离散排列，变异算子为 `swap/reverse/move`。

### 4.3 普通 GA 求解（基线）

```powershell
.\.venv\Scripts\python.exe calculate_nomalGA/run_normal_ga_sequence.py --problem paper_table3_first10
```

说明：

- `run_normal_ga_sequence.py` 只负责执行流程。
- 普通 GA 超参数（种群、代数、交叉率、变异率等）在 `calculate_nomalGA/problem.py` 中集中定义。

## 5. 训练流程（LGA 注意力网络元训练）

### 5.1 训练入口

```powershell
.\.venv\Scripts\python.exe train/train_attention.py `
  --variant discrete `
  --init-ckpt lga/algorithms/population_based/2023_04_lga_v4.pkl
```

可选：`--variant continuous` 用于连续版。

### 5.2 冒烟训练示例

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

### 5.3 训练产物说明（`train/outputs/<run_name>/`）

- `config.json`：本次训练配置快照
- `metrics.jsonl`：逐 outer-iter 指标日志
- `validation_tasks_summary.json`：固定验证任务集统计
- `baseline_params.pkl`：初始基线参数
- `best_params.pkl`：验证集最优参数
- `last_params.pkl`：最后一次参数
- `summary.json`：训练结果摘要

## 6. 模型评估与对接使用

### 6.1 单独评估 checkpoint

```powershell
.\.venv\Scripts\python.exe train/eval_checkpoint.py `
  --variant discrete `
  --ckpt train/outputs/smoke_discrete/best_params.pkl
```

### 6.2 将训练结果用于求解

离散 LGA：

```powershell
.\.venv\Scripts\python.exe calculate_lga_discrete/run_lga_sequence.py `
  --params-path train/outputs/smoke_discrete/best_params.pkl
```

连续 LGA：

```powershell
.\.venv\Scripts\python.exe calculate_lga/run_lga_sequence.py `
  --params-path train/outputs/smoke_discrete/best_params.pkl
```

## 7. 规范建议（开发与复现）

- 问题定义集中在各自 `problem.py`，新增任务优先在该处注册，再通过 CLI `--problem` 调用。
- 推理脚本负责流程编排，不建议在 `run_*.py` 内硬编码任务数据。
- 训练与推理都应固定 `seed`，并保留输出 JSON/日志以便复现实验结果。
- 若替换 checkpoint，建议先用 `train/eval_checkpoint.py` 与 baseline 做一致性对比。
- `calculate_nomalGA` 目录名为历史命名，调用路径请保持原样，避免导入错误。

## 8. 快速复现顺序（建议）

1. 先跑普通 GA：确认任务评估链路正常。  
2. 再跑离散/连续 LGA：确认 checkpoint 加载和优化流程正常。  
3. 最后做元训练与评估：比较 `best_params.pkl` 相对 baseline 的提升。  
