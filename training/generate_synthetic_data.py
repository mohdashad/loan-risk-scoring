from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from training.train_model import FEATURE_NAMES, generate_synthetic_dataset  # reuse logic


def main():
    df = generate_synthetic_dataset()
    project_root = Path(__file__).resolve().parents[1]
    out_path = project_root / "training" / "loan_risk_features.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved synthetic dataset to {out_path}")


if __name__ == "__main__":
    main()
