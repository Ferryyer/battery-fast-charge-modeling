"""Deterministic synthetic data for smoke tests; never used as contest results."""

from __future__ import annotations

import numpy as np


def make_demo_data(n_full: int = 40, n_test: int = 9, seed: int = 20260904):
    rng = np.random.default_rng(seed)
    strategies = [
        ("S1", 3.6, 0.19, 3.6), ("S2", 4.2, 0.31, 3.8), ("S3", 4.8, 0.36, 4.0),
        ("S4", 5.0, 0.54, 4.2), ("S5", 5.6, 0.67, 4.5), ("S6", 4.4, 0.80, 4.4),
        ("S7", 4.0, 0.19, 5.0), ("S8", 4.8, 0.31, 5.4), ("S9", 3.6, 0.80, 3.6),
    ]
    summary, cycles = [], []
    total = n_full + n_test
    for index in range(1, total + 1):
        policy, c1, q1, c2 = strategies[(index - 1) % len(strategies)]
        is_test = index > n_full
        batch = "2017" if index % 2 else "2018"
        summary.append({"battery_id": str(index), "policy": policy, "batch": batch,
                        "c1": c1, "q1": q1 * 100, "c2": c2, "is_test": is_test})
        max_cycle = 150 if is_test else 200
        base_rate = 0.00018 + 0.000035 * (c1 - 3.6) + 0.00004 * (c2 - 3.6) + 0.00003 * q1
        activation = rng.normal(0, 0.00001)
        for cycle in range(1, max_cycle + 1):
            soh = 1.005 - (base_rate + activation) * cycle**0.92 + rng.normal(0, 0.0008)
            smooth = 1.005 - (base_rate + activation) * cycle**0.92
            cycles.append({"battery_id": str(index), "cycle": cycle, "soh": soh, "soh_smooth": smooth,
                           "ir": 0.05 + 0.00015 * cycle + rng.normal(0, 0.0005),
                           "tavg": 25 + 0.7 * c2 + rng.normal(0, 0.15),
                           "chargetime": 60 * (q1 / c1 + (0.8 - q1) / c2) + 8 + rng.normal(0, 0.08) if q1 < 0.8 else 60 * q1 / c1 + 8 + rng.normal(0, 0.08)})
    return cycles, summary

