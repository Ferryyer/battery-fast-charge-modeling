---
name: battery-fast-charge-modeling
description: >-
  Model lithium-ion battery fast-charging degradation, extrapolate State of Health (SOH) End-of-Life (EoL) via linear, power-law, and GPR models, evaluate charging policy and batch effects (VIF, within-batch permutation tests, BH-FDR), validate early-cycle SOH prediction, solve CC-CV multi-objective Pareto optimal charging protocols with Sobol sensitivity, and run adversarial data-leakage audits.
  Use when the user wants to model battery cycle aging, optimize fast-charging C-rate policies, run early SOH/EoL prediction, export publication-grade SVG/PDF/TIFF battery figures, or audit battery modeling claims.
  触发词：锂离子电池快充寿命建模、SOH 衰减外推与早期预测、多目标充电策略 Pareto 寻优、Sobol 敏感性分析、建模数据泄漏对抗审计。
  Do NOT present built-in deterministic synthetic (--demo) outputs as real experimental or competition conclusions.
compatibility: Requires Python 3.10+, numpy, scipy, matplotlib (optional pandas and openpyxl for XLSX inputs)
---

# Battery Fast-Charge Modeling

Run reproducible Q1–Q4 lithium-ion fast-charging lifetime modeling, multi-objective Pareto optimization, publication figure export, and adversarial conclusion auditing with `battery_modeling`.

## Setup

Install the package in an isolated virtual environment (Python 3.10+). From a checkout
or an unpacked source distribution, use the directory containing `pyproject.toml`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
# Optional XLSX support:
python3 -m pip install -e '.[xlsx]'
```

If you installed only the skill, download the wheel and checksum file from
[GitHub Releases](https://github.com/Ferryyer/battery-fast-charge-modeling/releases),
verify the SHA-256 digest and install the local wheel in the virtual environment.
Confirm installation with `battery-model --demo --check-input`.

## Workflows

### 1. Deterministic Synthetic Smoke Run (`--demo`)

Verify the full Q1–Q4 pipeline without external datasets:

```sh
battery-model --demo --output-dir outputs/demo --permutations 200
```

All generated figures carry a synthetic-demo watermark and must never be cited as real cell evidence.

To fix the Q3 observation cutoff, preview the available data first.

```sh
battery-model --demo --q3-window 75 --check-input
```

The `q3` object counts usable prefixes and held-out validation targets. Use the same
`--q3-window N` on the model, audit and supplementary figure commands. N ranges from
1 to 150. The test forecast remains at cycles 151–200. Check `n_test_insufficient`
and `selection_source` in the model manifest before interpreting Q3. A fallback fit lacks
validation evidence. Rerun results from v0.2.0 or earlier if the selected cutoff preceded
the final test observation or a training trajectory had gaps.

To compare cutoffs on the same training cells and observed target cycles, preview
`battery-model --demo --q3-validation common --check-input`. Inspect `q3.windows`
for lost training support, then pass `--q3-validation common` to all three commands.
It scores cycles 151–200, even with a fixed N. The default `per-window` scoring
starts at N+1. Report the mode, cells, points and any incomplete candidates with the scores.

### 2. Modeling User Cycle & Policy Data

Start with a read-only split check. Review inferred train/test counts, skipped cycles and
unmatched summary rows before fitting. Resolve conflicting labels in the input tables.

```sh
battery-model --cycle-train cycle_train.csv --battery-summary battery_summary.csv --check-input
```

Provide per-cycle aging curves and per-cell charging policy metadata (`CSV`, `TSV`, `JSON`, or `XLSX`):

```sh
battery-model \
  --cycle-train /path/to/cycle_train.csv \
  --battery-summary /path/to/battery_summary.csv \
  --output-dir outputs/real
```

- **`cycle_train` required columns**: `battery_id`, `cycle`, `SOH` (optional: `SOH_smooth`, `IR`, `Tavg`, `chargetime`).
- **`battery_summary` recommended columns**: `battery_id`, `policy`, `batch`, `C1`, `Q1` (accepts either percentage `19..80` or fraction `0.19..0.80`), `C2`, `is_test`.

### 3. Adversarial Conclusion & Leakage Audit

Run an independent audit before reporting conclusions. Use the same `--threshold` SOH fraction
(default `0.80`) for modeling, auditing and supplementary figures. Check `q1.eol_diagnostics`
in `manifest.json` for raw downward crossings and three-model spread denominators.

```sh
battery-audit \
  --cycle-train /path/to/cycle_train.csv \
  --battery-summary /path/to/battery_summary.csv \
  --output-dir outputs/real/audit
```

Inspect `outputs/real/audit` (`Markdown`, `CSV`, `JSON`):
- `FAIL` blocks reporting until data leakage or boundary violations are fixed.
- `WARN` requires downgrading claim strength (e.g., proxy ranking rather than verified absolute EoL).

Check `q1_weibull.csv` for each group's `fit_status` and `manifest.json` for
`q2.status`. Withhold unsupported effects and confidence intervals. A failed
batch omission leaves the overall sensitivity unknown even if other comparisons
succeeded. Report how many omissions were usable and inspect the reasons in
the audit or supplementary figure data.

## Methodological Invariants

- **`IR=0` handling**: Treat `IR=0` as missing internal resistance while keeping valid `SOH` values.
- **`SOH>1` retention**: Keep early formation or noise points above `1.0` with explicit flags instead of silently clipping.
- **EoL evidence**: Without an observed crossing of the configured threshold, use EoL only for relative rankings. A raw crossing alone cannot verify absolute lifetime. Q3 uses a full-trajectory GPR estimate as the EoL reference.
- **Strict truncation anti-leakage**: Reject fits if `is_test` cells contain post-truncation observations.
- **Figure QA**: Check `outputs/*/figures/QA_NOTES.md` alongside exported `SVG`, `PDF`, `300 dpi PNG`, and `600 dpi TIFF` artifacts.
