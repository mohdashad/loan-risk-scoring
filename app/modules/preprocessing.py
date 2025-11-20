from typing import Dict

import pandas as pd

from app.modules.feature_engineering import build_feature_vector, MODEL_FEATURES


def preprocess_input(payload: Dict) -> pd.DataFrame:
    """Convert raw JSON payload into model-ready DataFrame (1 row)."""
    features = build_feature_vector(payload)

    # Ensure all model features exist
    ordered_values = [features.get(name, 0.0) for name in MODEL_FEATURES]

    df = pd.DataFrame([ordered_values], columns=MODEL_FEATURES)
    return df
