# calculate_nomalGA

普通遗传算法（Normal GA）求解 GEO 交会序列问题实现。

## 结构说明

- `problem.py`
  - 问题定义（服务星/目标星六根数、服务星数量）
  - 评估配置（`kphase`、`t_service`、传播模式等）
  - GA 超参数定义（种群、代数、重启、交叉/变异等）
  - 适应度函数（总速度增量 `total_dv_mps`）
- `normal_ga_sequence_solver.py`
  - 普通 GA 核心：锦标赛选择 + OX 交叉 + swap 变异 + 精英保留
  - 单次重启与多重启汇总
- `run_normal_ga_sequence.py`
  - 仅执行流程（读取注册问题 -> 调用求解器 -> 打印并保存结果）

## 运行方式

```bash
python calculate_nomalGA/run_normal_ga_sequence.py --problem paper_table3_first10
python calculate_nomalGA/run_normal_ga_sequence.py --problem paper_table3_first20
```

可选输出路径：

```bash
python calculate_nomalGA/run_normal_ga_sequence.py \
  --problem paper_table3_first10 \
  --output calculate_nomalGA/outputs/best_result.json
```

## 说明

- `run_normal_ga_sequence.py` 不定义问题与 GA 超参数。
- 需要修改任务与超参数时，只改 `calculate_nomalGA/problem.py`。
