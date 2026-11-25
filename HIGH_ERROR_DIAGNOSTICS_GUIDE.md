# 三个实验的共同高误差样本诊断

把 `diagnose_high_error_samples.py` 放在项目根目录，与 `config.py`、`dataset.py`、`physics.py` 和三个实验目录保持同一项目结构。在远端项目根目录运行：

```powershell
python .\diagnose_high_error_samples.py `
  --data-root .\dataset_unfixed `
  --expected-groups 50000 `
  --device cuda `
  --top-k 50 `
  --min-models 2 `
  --plot-count 20
```

如果远端数据目录叫 `dataset`，将 `--data-root .\dataset_unfixed` 改成 `--data-root .\dataset`。脚本默认读取项目中 U1、S1、B1 的实验输出；若远端目录不同，可分别传入 `--u1-dir`、`--s1-dir`、`--b1-dir`。输出目录可用 `--output-dir` 指定。

脚本按 U1 的测试组名单读取同一批样本，并确认 S1、B1 的测试组名单一致。三个模型都会计算未去偏置误差和去光瞳均值后的形状误差；共同高误差候选按三个模型的形状 RMS 排名选择。对候选样本还会重新传播 GT 和三种模型的预测波前，比较模拟阴影图与原始输入。

输出内容：

- `all_test_metrics.csv`：全部测试组的 GT 统计量，以及三个模型的原始误差、形状误差和排名。
- `common_high_error_candidates.csv`：至少在 `--min-models` 个模型中进入各自 Top-K 的共同高误差组。
- `selected_diagnostic_samples.csv`：实际用于出图的样本；若没有共同 Top-K 样本，会标记为平均排名最差样本的补充选择。
- `forward_consistency.csv`：候选样本中，GT 和预测波前的物理前向阴影图误差。
- `plots/`：候选样本对比图，包含 GT 形状、预测形状、形状残差、原始残差和输入阴影图。
- `diagnostic_summary.json`：本次诊断参数、模型轮次和候选组名。

`all_test_metrics.csv` 中的 `u1_shape_rms_rank`、`s1_shape_rms_rank`、`b1_shape_rms_rank` 是各模型各自的误差名次；`input_ch*_mean/std/min/max` 用于快速检查高误差组的输入强度范围是否异常。

阅读结果时，先看候选图，再结合前向误差判断：

1. 若 GT 前向误差本身偏大，优先查数据生成与物理模型的一致性、刀口位置和方向元数据、阴影图数值范围及边界离散化。
2. 若 GT 前向误差小，但模型预测的前向误差和形状误差都大，优先查模型训练、泛化和波前难例分布。
3. 若预测前向误差与 GT 前向误差相近且都较小，但形状误差仍大，提示当前观测对该样本的形状约束可能不足；可增加有信息量的刀口位置或观测通道并做受控对照。单个样本不能单独证明整体反演不唯一。

U1 是无监督形状实验。其未去均值的原始误差会受到任意 piston 偏移影响，不应用它与 S1、B1 的原始误差直接排高低；共同高误差筛选已统一采用去均值后的形状 RMS。

注意：测试组名单相同只能证明组名相同，不能证明各次训练使用的 `.npy` 内容相同。若训练后重新生成过数据集，当前诊断仍可比较三个模型在当前数据上的表现，但不能据此认定它们是在训练时完全相同的数据版本上训练的。请保留每次训练对应的数据集版本或文件校验记录。
