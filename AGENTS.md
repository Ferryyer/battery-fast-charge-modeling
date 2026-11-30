# AGENTS.md

## Overview

`battery-fast-charge-modeling` provides a reproducible Python 3.10+ Q1–Q4 lithium-ion battery fast-charging aging pipeline (`battery-model`), an independent adversarial audit CLI (`battery-audit`), publication-grade figure exporters, and an Agent Skill (`skills/battery-fast-charge-modeling/SKILL.md`).

## Commands

- **Install editable**: `python3 -m pip install -e .` (add `'.[xlsx]'` for Excel inputs)
- **Run synthetic demo**: `battery-model --demo --output-dir outputs/demo --permutations 200`
- **Run adversarial audit**: `battery-audit --cycle-train <path> --battery-summary <path> --output-dir outputs/audit`
- **Run unit & adversarial tests**: `python3 -m unittest discover -s tests -v`
- **Validate Agent Skill**: `npx skills add . --list`

## Hard Invariants

- Never commit real experimental datasets, competition papers, or generated `outputs/` artifacts.
- Preserve anti-leakage checks on `is_test` truncation boundaries, `IR=0` missingness semantics, and `SOH>1` formation flags.
- Never report `--demo` synthetic results or uncrossed `SOH=0.80` extrapolations as verified physical cell lifetimes.
