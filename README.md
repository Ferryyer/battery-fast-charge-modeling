# Battery Fast-Charge Modeling · 电池快充建模

[![skills.sh](https://skills.sh/b/Ferryyer/battery-fast-charge-modeling?style=flat-square)](https://skills.sh/Ferryyer/battery-fast-charge-modeling)

一个可复现的 Python 建模管线，用于分析快充策略、锂离子电池寿命与多目标充电策略。项目覆盖数据校验、寿命外推、批次效应、截断验证、Pareto 搜索、敏感性分析以及结论级对抗审计。

> **English Summary**: Reproducible Python pipeline and Agent Skill for lithium-ion battery fast-charging degradation modeling—covering SOH/EoL extrapolation (linear, power-law, Gaussian Process Regression), batch/policy effect diagnostics (VIF, within-batch permutation tests, BH-FDR), early-cycle lifetime prediction, CC-CV multi-objective Pareto protocol optimization with Sobol sensitivity analysis, adversarial data-leakage auditing, and publication-grade `SVG`/`PDF`/`TIFF` figure export.

本仓库是代码公开版：不包含竞赛论文、提交文件、真实实验数据或预先计算的结果。内置确定性合成数据只用于测试和演示，不能作为实验或竞赛结论。

## 安装 Agent Skill（Claude Code / Codex / Cursor / Antigravity）

```sh
npx skills add Ferryyer/battery-fast-charge-modeling
```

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

### 中文图表字体 / Chinese figure labels

导出前请安装含中文的字体，例如苹方、微软雅黑、思源黑体或文泉驿微米黑。Debian 和 Ubuntu 可安装 `fonts-wqy-microhei`。重新启动 Python 后再导图，在 `figures/QA_NOTES.md` 核对所用字体。缺字会影响坐标、图例和合成数据声明。

Install a local Chinese font such as Noto Sans CJK SC or WenQuanYi Micro Hei before exporting.
Restart Python and check the selected font in `figures/QA_NOTES.md`. Editable SVGs also need
a suitable font on the viewing device. Use the PNG or PDF for sharing across machines.

## 使用自己的数据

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
- 若观测窗口没有真实 `SOH=0.80` 交叉点，EoL 只能作为相对排序与代理量，不能声称已验证绝对寿命；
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

