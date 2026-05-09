"""Strategy-comparison report helpers."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd


def metrics_comparison_frame(metrics_by_case: Mapping[str, Mapping[str, float]]) -> pd.DataFrame:
    """Return one row per strategy/model case from metric dictionaries."""

    rows = []
    for case_name, metrics in metrics_by_case.items():
        row = {"case": case_name}
        row.update({key: float(value) for key, value in metrics.items()})
        rows.append(row)
    return pd.DataFrame(rows)


__all__ = ["metrics_comparison_frame"]
