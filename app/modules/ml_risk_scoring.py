from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List

import joblib
import numpy as np
import shap  # type: ignore

from app.modules.preprocessing import preprocess_input
from app.modules.feature_engineering import MODEL_FEATURES


class AIRiskScorer:
    """Wrapper around the trained RandomForest model with explainability and reasons."""

    def __init__(self, model_path: str | None = None):
        if model_path is None:
            project_root = Path(__file__).resolve().parents[2]
            model_path = project_root / "app" / "model" / "model.pkl"
        self.model_path = Path(model_path)
        self._load_model()

    # -------------------------------------------------------------
    # LOAD MODEL
    # -------------------------------------------------------------
    def _load_model(self):
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {self.model_path}. Train the model first (training/train_model.py)."
            )
        bundle = joblib.load(self.model_path)
        self.model = bundle["model"]
        self.feature_names: List[str] = bundle.get("feature_names", MODEL_FEATURES)

    # -------------------------------------------------------------
    # RISK LABEL
    # -------------------------------------------------------------
    def _risk_level_from_probability(self, p: float) -> str:
        if p < 0.25:
            return "Low Risk"
        if p < 0.55:
            return "Medium Risk"
        return "High Risk"

    # -------------------------------------------------------------
    # REASONS ENGINE
    # -------------------------------------------------------------
    def _derive_reasons(self, features: Dict[str, float], prob: float) -> List[str]:
        reasons: List[str] = []

        if features.get("ltv_market", 0) > 0.8:
            reasons.append("High loan-to-value (LTV) ratio on market value.")
        if features.get("ltv_declared", 0) > 0.85:
            reasons.append("High LTV based on declared property value.")
        if features.get("emi_to_income_ratio", 0) > 0.5:
            reasons.append("EMI is high relative to monthly income.")
        elif features.get("emi_to_income_ratio", 0) < 0.2 and prob < 0.5:
            reasons.append("Comfortable EMI to income ratio.")
        if features.get("credit_score", 0) < 650:
            reasons.append("Low credit score.")
        elif features.get("credit_score", 0) > 750:
            reasons.append("Strong credit score.")
        if features.get("repayment_history_score", 0) < 0.5:
            reasons.append("Weak historical repayment behavior.")
        elif features.get("repayment_history_score", 0) > 0.8:
            reasons.append("Excellent repayment history.")
        if features.get("transaction_behavior_score", 0) < 0.4:
            reasons.append("Unstable bank transaction patterns.")
        elif features.get("transaction_behavior_score", 0) > 0.7:
            reasons.append("Stable, healthy bank transaction behavior.")
        if features.get("payment_stress_index", 0) > 7:
            reasons.append("High payment stress signals observed.")
        if features.get("credit_utilization_ratio", 0) > 0.7:
            reasons.append("High credit utilization ratio.")
        if features.get("regional_unemployment", 0) > 10:
            reasons.append("High unemployment in borrower region.")

        if not reasons:
            if prob < 0.25:
                reasons.append("All key indicators suggest low probability of default.")
            elif prob < 0.55:
                reasons.append("Mixed indicators resulting in medium risk profile.")
            else:
                reasons.append("Multiple subtle risk indicators combined into high risk score.")

        return reasons

    # -------------------------------------------------------------
    # FIXED SHAP ENGINE – FULLY SAFE FLATTENING
    # -------------------------------------------------------------
    def _compute_shap_values(self, X) -> Dict[str, float]:
        """Compute SHAP feature contributions with full flattening support."""

        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X)

        # 1️⃣ Binary/multiclass → SHAP returns list
        if isinstance(shap_values, list):
            shap_for_positive = shap_values[1][0]
        else:
            # 2️⃣ Direct array
            shap_for_positive = shap_values[0]

        # -------- FULL RECURSIVE FLATTENING FIX ----------
        def flatten(x):
            """Recursively flatten deeply nested lists/arrays."""
            if isinstance(x, (list, tuple, np.ndarray)):
                for item in x:
                    yield from flatten(item)
            else:
                yield x

        # Fully flattened list
        shap_flat_list = list(flatten(shap_for_positive))

        # Keep only required number of features
        shap_flat_list = shap_flat_list[: len(self.feature_names)]

        # Ensure all floats
        shap_float = [float(v) for v in shap_flat_list]

        contributions = dict(zip(self.feature_names, shap_float))

        # Sort by absolute SHAP weight
        top_items = sorted(
            contributions.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:10]

        return {k: float(v) for k, v in top_items}

    # -------------------------------------------------------------
    # MAIN SCORE FUNCTION
    # -------------------------------------------------------------
    def score_application(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        df = preprocess_input(payload)
        X = df[self.feature_names]

        # Probability
        proba = float(self.model.predict_proba(X)[0, 1])
        risk_level = self._risk_level_from_probability(proba)

        # Features derived
        from app.modules.feature_engineering import build_feature_vector
        feature_dict = build_feature_vector(payload)

        # Reasons
        reasons = self._derive_reasons(feature_dict, proba)

        # SHAP explanations
        shap_expl = self._compute_shap_values(X)

        return {
            "probability_of_default": round(proba, 4),
            "risk_level": risk_level,
            "reasons": reasons,
            "shap_explanations": shap_expl,
            "__features_used": feature_dict,
        }
