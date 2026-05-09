from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_hedging_error_histogram(hedging_error: np.ndarray, output_path: Path) -> None:
    """Save a histogram of hedging errors."""

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(hedging_error, bins=40, color="#1f5aa6", alpha=0.85)
    ax.set_title("Hedging Error Distribution")
    ax.set_xlabel("Hedging error")
    ax.set_ylabel("Count")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
