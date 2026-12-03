# 实验、图表与文件索引

本文所有统计来自已有实验；目录整理与作者修订没有重新选择参数或改动实验数值。表中路径均相对于仓库根目录。

## 实验索引

| 正文内容 | 结果文件 | 主要代码 |
|---|---|---|
| 60 段因果滤波试验：12 调参、48 测试 | `experiments/pilot/results/summary.csv`、`experiments/pilot/results/per_sequence.csv` | `src/evaluate.py`、`src/motion.py` |
| 32 段开发集：滤波核与同延迟选择 | `experiments/baselines/results/validation_summary.csv`、`validation_trials.csv` | `experiments/baselines/src/validation_sweep.py`、`filters.py` |
| 裁剪、关联、预测融合、延迟试验 | `experiments/baselines/results/association_*.csv`、`fusion_*.csv`、`lag_*.csv` | `experiments/baselines/src/associate.py`、`fuse_target.py`、`lag_sweep.py` |
| 96 段冻结基线与关节限位 | `experiments/baselines/results/final_test/` | `experiments/baselines/src/confirm.py`、`audit_final.py` |
| CGTR 开发与消融 | `experiments/refinement/results/stable_*.csv`、`refinement_*.csv` | `experiments/refinement/src/refine.py`、`sweep_stable.py` |
| 64 段最终 CGTR 测试与配对区间 | `experiments/refinement/results/final/summary.csv`、`per_sequence.csv`、`paired_intervals.csv` | `experiments/refinement/src/evaluate_final.py` |
| 五点 σ 敏感性 | `experiments/refinement/results/sensitivity_final*.csv` | `experiments/refinement/src/sensitivity_final.py` |
| 快速动作峰值、幅度、时序 | `experiments/refinement/results/fast_fidelity*.csv` | `experiments/refinement/src/fast_fidelity.py` |
| 合成人工遮挡：开发和恢复分析 | `experiments/refinement/results/stress_*.csv`、`event_*.csv`、`confirm_development.csv` | `experiments/refinement/src/stress_development.py`、`event_development.py`、`confirm_development.py` |
| 遮挡保护：额外 16 段确认 | `experiments/refinement/confirmation/event_*.csv` | `experiments/refinement/src/event_confirmation.py` |
| MPI-INF-3DHP：MPJPE / MPJVE | `experiments/refinement/results/mpi3dhp_development.csv`、`mpi3dhp_final_test.csv` | `experiments/refinement/src/evaluate_3dhp.py` |
| 骨长漂移、比例真值和先验融合 | `experiments/refinement/results/bone_*.csv` | `experiments/refinement/src/evaluate_geometry_final.py`、`bone_truth.py`、`bone_fusion.py` |
| 根积分、历史锁足与滞回开发 | `experiments/refinement/results/contact_*.csv` | `experiments/refinement/src/kinematics.py`、`contact_hysteresis.py` |
| 触地与双腿修正：额外 16 段确认 | `experiments/refinement/confirmation/contact_*.csv` | `experiments/refinement/src/contact_refine.py`、`contact_confirmation.py` |
| 120 帧行走与 Blender 骨骼验证 | `experiments/refinement/results/walking_contact.json`、`armature_validation.json` | `experiments/refinement/src/export_locomotion.py`、`export_armature.py` |
| 实时显示与流式等价性 | `experiments/refinement/results/display_latency*.json`、`streaming_equivalence.json`、`streaming_confirmation_audit.json` | `experiments/refinement/src/latency_streaming.py`、`streaming.py` |
| 最终独立数值核验 | `experiments/refinement/results/independent_audit.json` | `experiments/refinement/src/audit_results.py` |

## 最终图表

| 编号 | 图文件 / 表源码 | 内容 |
|---|---|---|
| Figure 1 | `paper/figures/overview.pdf` | (a) 发球第 11、30、49 帧与骨架；(b) 独立行走片段第 960 帧、固定根 / 接触修正骨架及同轴脚部位移曲线 |
| Figure 2 | `paper/figures/hierarchy.pdf` | 骨架层级与关节限位 |
| Figure 3 | `paper/figures/effects.pdf` | CGTR 与同延迟基线的配对差异 |
| Figure 4 | `paper/figures/support.pdf` | σ 与人工遮挡敏感性 |
| Figure 5 | `paper/figures/fast.pdf` | 网球发球 / 棒球投球角度轨迹 |
| Figure 6 | `paper/figures/metric.pdf` | 三维真值与估计的正面、侧面投影 |
| Figure 7 | `paper/figures/geometry.pdf` | 骨长真值误差与滑步对照 |
| Figure 8 | `paper/figures/walking.pdf` | Blender 行走与根轨迹 |
| Figure 9 | `paper/figures/latency.pdf` | 完整软件显示循环延迟 |
| Table 1 | `paper/legacytable.tex` | 96 段同延迟基线 |
| Table 2 | `paper/primarytable.tex` | 64 段最终方法与消融 |
| Table 3 | `paper/character.tex` | 四个测试被试的 MPJPE / MPJVE |

## 数据划分与冻结记录

- 初始试验：`data/manifest.json`。
- 32 段开发 / 96 段测试：`experiments/baselines/splits.json`、`experiments/baselines/split_provenance.json`、`experiments/baselines/locked_method.json`。
- 64 段测试：`experiments/refinement/splits.json`、`experiments/refinement/split_provenance.json`、`experiments/refinement/locked_method.json`。
- 16 段确认：`experiments/refinement/confirmation/splits.json`、`locked_method.json`。
- 三维子集：`experiments/refinement/mpi3dhp_subset.json`；TS1、TS5 开发，TS2、TS3、TS4、TS6 测试。
- 人工遮挡和峰值评测：`experiments/refinement/stress_protocol.json`、`fast_fidelity_protocol.json`。

本地缓存供数值核验使用，默认不上传 Git：`experiments/pilot/results/cache/`、`experiments/pilot/results/animations/`、`experiments/baselines/results/cache/`、`experiments/baselines/results/final_test/animations/`、`experiments/refinement/results/cache/`、`experiments/refinement/results/final/animations/`、`experiments/refinement/results/mpi3dhp/`、`experiments/refinement/confirmation/results/`。下载脚本保留在各阶段的 `src/` 中。

目录迁移后的路径与文件校验记录见 `experiments/path_migration.json`。实验配置和数值结果保持不变，路径相关的文件哈希已更新并重新核验。
