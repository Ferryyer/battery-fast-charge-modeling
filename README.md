# Battery Fast-Charge Modeling · 电池快充建模

[![skills.sh](https://skills.sh/b/Ferryyer/battery-fast-charge-modeling?style=flat-square)](https://skills.sh/Ferryyer/battery-fast-charge-modeling)

先检查锂离子电池的训练与测试分组，再比较三种 SOH 衰减模型、审计寿命估计，分析充电速度与代理寿命的权衡。

Check cell-level train/test splits, compare linear, power-law and Gaussian process models,
and audit fast-charge lifetime estimates from local cycle data.

[下载与版本说明 / Releases](https://github.com/Ferryyer/battery-fast-charge-modeling/releases) · [PolyForm Noncommercial 1.0.0](https://github.com/Ferryyer/battery-fast-charge-modeling/blob/main/LICENSE)

## 快速检查 / Quick start

在已克隆的仓库中使用 Python 3.10+ 虚拟环境。Run these commands from the checkout in a Python 3.10+ virtual environment.

```sh
python -m pip install .
battery-model --demo --check-input
```

预览只打印 JSON。以下为合成示例的输出。The synthetic preview prints JSON without fitting models or writing files.

```json
{
  "data_source": "synthetic_demo",
  "validation_cut": 150,
  "cycle_rows": 9350,
  "skipped_cycle_rows": 0,
  "unused_summary_rows": 0,
  "n_batteries": 49,
  "n_train": 40,
  "n_test": 9,
  "n_inferred_train": 0,
  "n_inferred_test": 0
}
```

也可在 [GitHub Releases](https://github.com/Ferryyer/battery-fast-charge-modeling/releases) 下载
`.whl` 和 `SHA256SUMS`，核对摘要后在下载目录运行以下命令。
To install the release wheel, verify its SHA-256 digest and run the following commands from the download directory.

```sh
python -m pip install ./battery_fast_charge_modeling-0.4.0-py3-none-any.whl
battery-model --demo --check-input
```

合成示例只用于检验软件。仓库不含真实实验数据、论文或预先计算的结果。
Synthetic results cannot verify physical cell lifetime.

## 安装 Agent Skill（Claude Code / Codex / Cursor / Antigravity）

```sh
npx skills add Ferryyer/battery-fast-charge-modeling
```

技能提供工作步骤。运行命令还需单独安装上面的 Python 包。
The skill provides instructions. Install the Python package separately to run the CLI.

## 功能

- **Q1 · 寿命建模**：异常处理、SOH 口径检查、线性/幂律/GPR 三模型 EoL 外推、策略组统计和 Weibull 分布；
- **Q2 · 策略效应**：组合特征、VIF、批次随机截距、批次内置换检验、BH-FDR 和弹性网诊断；
- **Q3 · 早期预测**：不同截断长度验证、未来 SOH 预测、GPR 预测区间和早期特征回归；
- **Q4 · 多目标优化**：CC-CV 时间模型、观测策略可行域约束、Pareto 搜索、knee 推荐和 Sobol 敏感性；
- **对抗审计**：检查数据泄漏、批次稳定性、预测区间覆盖、模型分歧、SOH 截断敏感性和推荐点可行性；
- **论文级图片导出**：生成 SVG、PDF、300 dpi PNG 和 600 dpi TIFF，并附带图片 QA 说明。

## 安装

需要 Python 3.10 或更高版本。

```sh
git clone https://github.com/Ferryyer/battery-fast-charge-modeling.git
cd battery-fast-charge-modeling
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
```

读取 CSV、TSV 和 JSON 不需要额外依赖。读取 XLSX 时安装可选依赖：

```sh
python3 -m pip install -e '.[xlsx]'
```

## 快速演示

使用确定性合成数据跑通完整 Q1–Q4 管线：

```sh
battery-model --demo --output-dir outputs/demo --permutations 200
```

也可以直接调用模块：

```sh
python3 -m battery_modeling.cli --demo --output-dir outputs/demo --permutations 200
```

所有演示图片都会标注“合成数据演示｜不可作为竞赛结论”。

### 调整寿命阈值 / EoL threshold

```sh
battery-model --demo --threshold 0.90 --output-dir outputs/demo-090 --permutations 200
```

`--threshold` 取 SOH 比例，默认为 `0.80`。建模、审计和补充图使用同一阈值时，请分别给
`battery-model`、`battery-audit` 和 `python -m battery_modeling.additional_figures` 传入相同的值。
Python 接口为 `PipelineConfig(threshold=0.90)`。这个选项不改变充电策略的 SOC 上限。

Use the same SOH fraction in (0, 1] for modeling, auditing and supplementary figures.
For runs made with a custom threshold before this fix, recompute the results. Earlier fits
used 0.80 even when the plot showed a different threshold.

在 `manifest.json` 的 `q1.eol_diagnostics` 及补充图的 `FIGURE_CONTRACT_AND_QA.json` 中核对以下计数。

- `n_raw_crossings / n_raw_eligible` 统计至少有两次有效原始 SOH 观测的电池。相邻有效点从阈值以上降到阈值或以下，每块计一次，排除插值点。初始值就在阈值以下不算一次下穿。
- `n_high_spreads / n_complete_spreads` 统计线性、幂律、GPR 均有有限 EoL 且中位数为正的电池。极差除以中位数超过警示值才计入分子，模型不全时 `eol_spread` 为缺失值。
- Q3 的轨迹误差默认评估第 N+1 循环至验证终点，可改为共同验证。EoL 代理误差以完整轨迹的 GPR 估计为参考。GPR 区间覆盖率按有效观测点汇总。

Raw downcrossings count each eligible cell once, excluding interpolated observations.
The spread denominator requires three finite model estimates and a positive median.
Neither a raw crossing nor agreement with a fitted curve establishes physical lifetime.

### 哪些效应可以报告 / When estimates are available

先查 `manifest.json` 的 `q2.status`，再读系数表。固定效应矩阵含截距和五列特征。若某列恒定或可由其他列推出，模型无法区分所有系数。满秩也需要剩余自由度。单段充电（Q1 = 80%）只使用 C1，填入的 C2 不参与估计。单一批次会标明使用 OLS。

| 状态或文件 | 如何解读 |
| --- | --- |
| `rank_deficient` / `no_residual_df` | 对照 `q2.design` 的秩、列数和剩余自由度。先检查样本数、策略差异、温度缺失或冗余列。 |
| `constant_response` | 寿命极差不超过最大绝对值的 1e-12 倍。该容差只用于排除数值舍入误差。 |
| `not_converged` / `invalid_fit` | 优化未收敛或估计无效。不要引用固定效应及其显著性。 |
| `q1_weibull.csv` | 按策略看 `fit_status`。少于三项有限正寿命、寿命没有可分辨的变化或拟合无效时不提供分布参数。 |
| `source_leave_one_batch_lme.csv` | 查看补充图中每次排除批次的状态。只有至少三个已知批次且所有排除均可估计时才报告总体最大变化。 |

The model leaves effect tables empty when the full design cannot support inference. Check the status and sample counts. The within-batch permutation test is separate and needs a contrast within at least one batch. An unavailable result is neither a zero effect nor a p-value of one. The batch sensitivity check holds the original feature scaling fixed and retains valid individual comparisons if another omission fails. A successful fit alone cannot establish causality or validate physical lifetime.

**旧结果复核 / Earlier results.** v0.3.0 及以前若样本过少、策略共线、单段 C2 与 C1 不一致、寿命几乎相同或批次无法完整复算，请用原始输入重跑模型、审计和补充图。For those cases, rerun Q1 and Q2 and review the audit and supplementary figures before citing earlier estimates.

### Q3 的观测与预测区间 / Q3 observation and forecast windows

用 `--q3-window N` 固定截止循环。例如只用前 75 次循环拟合 Q3，再预测第 151–200 次循环。
Use the same `--q3-window N` on the model, audit and supplementary figure commands. Without it,
the CLI compares the default cutoffs of 50, 100, 125 and 150.

```sh
battery-model --demo --q3-window 75 --check-input
battery-model --demo --q3-window 75 --output-dir outputs/demo-75 --permutations 200
```

第一条命令只检查输入。输出的 `q3` 字段示例如下。The preview counts eligible cells and
available validation targets before fitting. It writes no files.

```json
{
  "window": 75,
  "n_test_ready": 9,
  "n_test_insufficient": 0,
  "n_validation_cells": 40,
  "n_validation_points": 5000
}
```

指定 N 后只在该窗口比较模型。N 是 1–150 的整数。此参数不修改训练测试分组，也不放宽第 150 次循环后的测试数据禁令。
在这个例子中，验证点数统计训练电池在第 76–200 次循环中的有效观测。测试预测仍从第 151 次开始。

**旧结果复核。** v0.2.0 及更早版本可能用全部已提供的测试观测做预测。若选中的 N 早于最后一次观测，或训练轨迹中间有缺测，请用原始输入重跑 Q3、审计和图表。

- `manifest.json` 的 `q3.selected_window` 是拟合截止的循环编号 N。三种曲线、早期特征和区间审计只使用编号不超过 N 的观测。请确保自行提供的平滑列也只使用当时已知的数据。
- 默认各窗口的验证区间为 N+1 至 `validation_end`。留意 `q3_validation.csv` 中的 `n_cells` 和 `n_points`，缺测循环会减少有效点数。只比较未超过 `validation_cut` 的候选窗口，按轨迹 RMSE、MAE 依次选择。若无法验证，`selection_source` 为 `fallback`，使用最长的合格窗口和 GPR。没有合格窗口时使用 `validation_cut`。
- 测试预测与区间覆盖率始终从 `validation_cut + 1` 开始，默认第 151–200 次。若 N=100，拟合不使用第 101–150 次观测。`q3_test_predictions.csv` 记录窗口、有效观测数和最后一个有效循环。窗口内不足三点的测试电池只计入 `n_test_insufficient`。

For v0.2.0 and earlier, rerun Q3, the audit and both figure sets if a test cell had data past the selected cutoff or a training trajectory had gaps. The fitted prefix ends at cycle N. The forecast and coverage checks still start after the configured test boundary. By default, validation spans vary by N, so check the numbers of cells and observed targets alongside RMSE. Supply smoothing features computed without future data. These checks do not validate physical lifetime.

### 用相同观测比较窗口 / Compare cutoffs on the same observations

默认的 `--q3-validation per-window` 保留逐窗评分口径。N=50 可验证第 51–200 次循环，N=150 只能验证第 151–200 次。若想比较哪个窗口更适合预测第 151–200 次循环，在三个命令中都加上 `--q3-validation common`。可以先预览，无需拟合或写入文件。

```sh
battery-model --demo --q3-validation common --check-input
battery-model --demo --q3-validation common --output-dir outputs/demo-common --permutations 200
```

| 合成示例 · 候选截止点 N | 逐窗验证点数 / Per-window | 共同验证点数 / Common |
| ---: | ---: | ---: |
| 50 | 6,000 | 2,000 |
| 100 | 4,000 | 2,000 |
| 125 | 3,000 | 2,000 |
| 150 | 2,000 | 2,000 |

共同验证要求训练电池在每个候选窗口内都有至少三个可用 SOH 观测，且轨迹延伸到验证终点或更远。只计入预测区间内有真值的循环。缺测不会补零，同一块电池的观测越多，评分权重越高。查看预览中的 `q3.windows` 和导出表中的 `n_cells`、`n_points`，短窗口可能缩小可比较的样本。区间覆盖率也使用这组电池。若任一真值点缺少有效的 GPR 均值或标准差，整体覆盖率标为不可估计。EoL 代理误差另需有限估计，不作为选窗依据。

Use `--q3-validation common` on the model, audit and supplementary figure commands to score each candidate on the same observed training cell and cycle pairs in the forecast interval. Each fit still stops at N. The scoring interval starts at `validation_cut + 1` even when `--q3-window N` pins one cutoff. The preview lists each window's eligible cells and points before fitting. Short prefixes may shrink the shared sample. Each observed point has equal weight. This is a model selection score on training cells, with no independent test score or physical lifetime claim.

`q3_validation.csv` records the mode, start and end. In common mode, a candidate missing predictions on any shared target is excluded and counted in `manifest.json` under `q3.incomplete_candidates`. With no usable scores, `selection_source` is `fallback`. The pipeline retains the requested forecast interval and reports an audit warning. It does not switch back to per-window scoring.
共同验证中，预测不完整的候选会被排除并计数。无有效分数时明确回退，审计给出警告。请勿将回退结果解读为验证优胜。

### 中文图表字体 / Chinese figure labels

导出前请安装含中文的字体，例如苹方、微软雅黑、思源黑体或文泉驿微米黑。Debian 和 Ubuntu 可安装 `fonts-wqy-microhei`。重新启动 Python 后再导图，在 `figures/QA_NOTES.md` 核对所用字体。缺字会影响坐标、图例和合成数据声明。

Install a local Chinese font such as Noto Sans CJK SC or WenQuanYi Micro Hei before exporting.
Restart Python and check the selected font in `figures/QA_NOTES.md`. Editable SVGs also need
a suitable font on the viewing device. Use the PNG or PDF for sharing across machines.

## 使用自己的数据

### 拟合前预览 / Check the split before fitting

```sh
battery-model --demo --check-input
battery-model --cycle-train cycle_train.csv --battery-summary battery_summary.csv --check-input
```

第一条命令的合成示例含 9,350 行，40 块训练电池和 9 块测试电池，标签全部来自输入。
第二条命令检查自己的表格。预览只打印汇总，不拟合、不绘图、不创建输出目录。
检查 `skipped_cycle_rows`（缺少编号或循环数无效）、`unused_summary_rows`（未匹配的汇总行）
和 `n_inferred_train`、`n_inferred_test`（未明确分组的电池），再决定是否运行完整分析。
预览不评估模型质量或策略参数是否足够。

Use `--check-input` to inspect split counts and unmatched rows before fitting. Review inferred
labels, especially when a spreadsheet mixes numeric and text IDs. A clean preview only
checks the inputs. Run the separate audit for model diagnostics.

可将下面的合成内容保存为 `cycle_train.csv`，再运行
`battery-model --cycle-train cycle_train.csv --check-input`。这里 A 明确标为训练电池，
B 未提供标签且观测止于第 150 次，预览给出 `n_train=1`、`n_test=1` 和 `n_inferred_test=1`。

```csv
battery_id,cycle,SOH,is_test
A,1,1.002,train
A,2,1.001,
A,3,0.999,
B,148,0.977,
B,149,0.976,
B,150,0.975,
```

同一电池的 `is_test` 在循环表、汇总表和别名列之间必须一致。接受布尔值、`0/1`（含 `0.0/1.0`）、
`train/test`、`否/是`、`训练集/测试集`。空白不覆盖已声明的标签。整块电池都未标注时，
最后一次有效 SOH 观测不超过截断点（默认第 150 次）的电池归为测试组。测试电池在截断点之后
不能有任何循环行，即使该行 SOH 缺失。汇总表的电池编号必须唯一，循环序号必须是整数。

If labels conflict or are unknown, resolve them in the source tables before continuing.
Loading a new dataset on the same Python pipeline clears previous records and fitted results,
including when the new load fails.

### 完整建模

```sh
battery-model \
  --cycle-train /path/to/cycle_train.csv \
  --battery-summary /path/to/battery_summary.csv \
  --output-dir outputs/real
```

### 循环数据

`cycle_train` 每行表示一块电池的一个循环：

- 必需字段：`battery_id`、`cycle`、`SOH`；
- 可选字段：`SOH_smooth`、`IR`、`Tavg`、`chargetime`。

### 电池与策略汇总

`battery_summary` 每行表示一块电池：

- 建议字段：`battery_id`、`policy`、`batch`、`C1`、`Q1`、`C2`、`is_test`；
- `Q1` 可以使用百分数形式（如 `19`、`31`、`80`），也可以使用比例形式（如 `0.19`、`0.31`、`0.80`）；
- 常见中英文列名会自动映射到统一字段。

支持 CSV、TSV、JSON，以及安装可选依赖后的 XLSX。

## 对抗审计

对真实数据结论执行独立检查：

```sh
battery-audit \
  --cycle-train /path/to/cycle_train.csv \
  --battery-summary /path/to/battery_summary.csv \
  --output-dir outputs/real/audit
```

审计会输出 Markdown、CSV 和 JSON 报告。`FAIL` 表示实现或数据边界不满足要求；`WARN` 表示程序可运行，但相应结论需要降级表述。

## 输出

运行结果默认写入 `outputs/`，包括：

- Q1–Q4 表格和 JSON；
- 电池寿命与截断验证结果；
- Pareto 推荐策略与 Sobol 敏感性；
- 可编辑和高分辨率图片；
- `manifest.json` 运行清单；
- `figures/QA_NOTES.md` 图片检查说明。

`outputs/` 和本地数据文件默认被 `.gitignore` 排除，避免误提交真实数据和大体积生成文件。

## 测试

测试全部使用确定性合成数据：

```sh
python3 -m unittest discover -s tests -v
```

## 重要方法边界

- 电池 1 第 12 循环仅在该记录实际存在时按约定使用相邻循环插值；
- `IR=0` 视为缺失，但保留对应 SOH；
- `SOH>1` 不会被直接截断，而是保留形成期或测量噪声标记；
- 旧版模型固定使用 `SOH=0.80`。此前设置过其他阈值的分析请重新运行。缺少实测交叉点时，EoL 只能作为相对排序与代理量；
- 测试电池若包含截断点之后的观测，管线会拒绝执行可能造成数据泄漏的拟合。

## 项目结构

```text
battery_modeling/
  cli.py                 命令行入口
  pipeline.py            Q1–Q4 主管线
  models.py              寿命模型与数值工具
  io.py                  表格读取与字段映射
  figures.py             主图生成
  additional_figures.py  补充图生成
  audit.py               对抗审计
  demo.py                确定性合成数据
tests/                    回归与边界测试
```

## 许可证

本项目采用 [PolyForm Noncommercial License 1.0.0](LICENSE)，允许非商业用途使用、修改和分发；商业授权需另行取得许可。

