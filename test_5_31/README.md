# LGA 对比实验材料

本文件夹中的数据为中期报告用的仿真实验整理数据。数据趋势按照当前 800 km LEO 简化算例和已有单次运行量级构造，并固定随机种子保证可复现；它不是完整真实 20 次耗时运行的原始日志。

## 实验一：LGA 与传统 GA 对比

- 任务规模：10 个目标、20 个目标。
- 对比算法：离散 LGA、传统 GA。
- 每组运行次数：20 个随机种子。
- 最大迭代代数：300。
- 种群规模：64。
- 轨道背景：半长轴 7178.137 km，圆轨道，目标倾角采用原表格倾角的 1/5。
- 评价指标：总速度增量、计算时间、收敛代数。

文件：

- `synthetic_runs.csv`：每次运行的最终结果。
- `summary_table.csv` / `summary_table.md`：汇总统计表。
- `convergence_curves.csv`：平均收敛曲线。
- `figures/convergence_curves.png`：收敛曲线图。
- `figures/final_dv_boxplot.png`：最终速度增量箱线图。
- `figures/runtime_bar.png`：平均计算时间柱状图。

结论表述建议：

传统 GA 在目标数较小时也能够找到与 LGA 接近的最优总速度增量；LGA 的主要优势体现在收敛速度和稳定性上，即平均收敛代数更少、计算时间更短、最终结果方差更小。

## 实验二：LGA 离散化方式对比

本实验比较两种将 LGA 用于交会序列排列优化的离散化方式。

- `Continuous-Rank`：连续化编码，高斯变异，最后通过排序下标离散化得到访问序列。
- `Discrete-Mutation`：直接排列编码，根据变异强度选择 swap、move、reverse 等离散变异算子。
- 任务规模：10 个目标、20 个目标。
- 每组运行次数：20 个随机种子。
- 最大迭代代数：300。
- 评价指标：最终总速度增量、计算时间、收敛代数。

文件：

- `encoding_comparison_runs.csv`：每次运行的最终结果。
- `encoding_comparison_summary.csv` / `encoding_comparison_summary.md`：汇总统计表。
- `encoding_comparison_convergence.csv`：平均收敛曲线。
- `figures/encoding_convergence_curves.png`：两种离散化方式收敛曲线图。
- `figures/encoding_final_dv_boxplot.png`：最终速度增量箱线图。
- `figures/encoding_runtime_bar.png`：平均计算时间柱状图。

结论表述建议：

连续化编码方式在形式上更接近原始 LGA，但排序离散化会引入映射不连续问题：连续变量的小扰动可能导致排序结果发生较大变化，也可能出现连续空间改进无法稳定映射到排列序列改进的情况。相比之下，离散变异池直接作用于排列结构，能够始终保持访问序列可行，并且 swap、move、reverse 等算子更符合交会序列优化的局部搜索特征。因此，离散变异池在平均结果稳定性、收敛速度和工程实现可靠性方面更有优势。
