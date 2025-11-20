from typing import Dict, Any, List


def compute_emi(principal: float, annual_rate: float, tenure_years: int) -> float:
    """Standard EMI formula (flat-rate monthly EMI)."""
    monthly_rate = annual_rate / 12.0 / 100.0
    n = tenure_years * 12
    if n <= 0:
        return 0.0
    if monthly_rate == 0:
        return principal / n
    return principal * monthly_rate * (1 + monthly_rate) ** n / ((1 + monthly_rate) ** n - 1)


def _safe_get(d: Dict, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def compute_repayment_history_score(borrower: Dict[str, Any]) -> float:
    """0–1 score based on EMI, utilities, and rent payment behaviour."""
    loan_rep = _safe_get(borrower, "borrower_payment_behavior", "loan_repayments", default={}) or {}
    household = _safe_get(borrower, "borrower_payment_behavior", "household_expenses", default={}) or {}

    emi_on_time = loan_rep.get("emi_on_time_percentage", 0) / 100.0

    bills = _safe_get(household, "utility_bills", "bills", default=[]) or []
    if bills:
        avg_bill_otp = sum(b.get("on_time_payment_percentage", 0) for b in bills) / (100.0 * len(bills))
    else:
        avg_bill_otp = 0.0

    rent = _safe_get(household, "rent_payments", default={}) or {}
    rent_otp = rent.get("on_time_payment_percentage", 0) / 100.0

    score = 0.5 * emi_on_time + 0.3 * avg_bill_otp + 0.2 * rent_otp
    return max(0.0, min(1.0, score))


def compute_transaction_behavior_score(borrower: Dict[str, Any]) -> float:
    """0–1 score from variance, cash deposits, regular inflow."""
    bank = borrower.get("bank_transactions", {}) or {}
    variance = bank.get("transaction_variance", 0.0)
    cash_pct = bank.get("cash_deposits_percentage", 0.0)
    regular_inflow = 1.0 if bank.get("regular_inflow_pattern", False) else 0.0

    variance = max(0.0, min(1.0, variance))
    cash_pct = max(0.0, min(100.0, cash_pct))

    stability = 1.0 - variance
    cash_score = 1.0 - cash_pct / 100.0

    score = 0.4 * stability + 0.4 * cash_score + 0.2 * regular_inflow
    return max(0.0, min(1.0, score))


def build_feature_vector(data: Dict[str, Any]) -> Dict[str, float]:
    """Flatten the domain JSON into a numeric feature dict."""
    prop = data.get("property_details", {}) or {}
    loan = data.get("loan_details", {}) or {}
    ext = data.get("external_data", {}) or {}
    borrower = data.get("borrower_profile", {}) or {}

    market_value = float(prop.get("market_value", 0.0) or 0.0)
    declared_value = float(prop.get("declared_value", 0.0) or 0.0)
    loan_amount = float(loan.get("loan_amount", 0.0) or 0.0)
    interest_rate = float(loan.get("interest_rate", 0.0) or 0.0)
    tenure_years = int(loan.get("tenure_years", 0) or 0)

    annual_income = float(borrower.get("income", 0.0) or 0.0)
    monthly_income = annual_income / 12.0 if annual_income > 0 else 0.0

    ltv_market = loan_amount / market_value if market_value > 0 else 0.0
    ltv_declared = loan_amount / declared_value if declared_value > 0 else 0.0

    emi = compute_emi(loan_amount, interest_rate, tenure_years) if loan_amount > 0 and tenure_years > 0 else 0.0
    emi_to_income_ratio = emi / monthly_income if monthly_income > 0 else 0.0

    property_value_gap_ratio = (
        (declared_value - market_value) / market_value if market_value > 0 else 0.0
    )

    credit_score = float(borrower.get("credit_score", 0.0) or 0.0)
    age = float(borrower.get("age", 0.0) or 0.0)
    payment_stress_index = float(
        _safe_get(borrower, "borrower_payment_behavior", "behavioral_indicators", "payment_stress_index", default=0.0)
        or 0.0
    )
    credit_util_ratio = float(
        _safe_get(borrower, "credit_behavior", "credit_utilization_ratio", default=0.0) or 0.0
    )

    repayment_history_score = compute_repayment_history_score(borrower)
    transaction_behavior_score = compute_transaction_behavior_score(borrower)

    regional_unemployment = float(ext.get("regional_unemployment", 0.0) or 0.0)
    regional_inflation = float(ext.get("regional_inflation", 0.0) or 0.0)
    recession_indicator = 1.0 if ext.get("recession_indicator", False) else 0.0

    avg_monthly_balance = float(
        _safe_get(borrower, "bank_transactions", "average_monthly_balance", default=0.0) or 0.0
    )
    cash_deposits_pct = float(
        _safe_get(borrower, "bank_transactions", "cash_deposits_percentage", default=0.0) or 0.0
    )

    features = {
        "ltv_market": ltv_market,
        "ltv_declared": ltv_declared,
        "emi_to_income_ratio": emi_to_income_ratio,
        "property_value_gap_ratio": property_value_gap_ratio,
        "income": annual_income,
        "credit_score": credit_score,
        "age": age,
        "payment_stress_index": payment_stress_index,
        "credit_utilization_ratio": credit_util_ratio,
        "repayment_history_score": repayment_history_score,
        "transaction_behavior_score": transaction_behavior_score,
        "regional_unemployment": regional_unemployment,
        "regional_inflation": regional_inflation,
        "recession_indicator": recession_indicator,
        "average_monthly_balance": avg_monthly_balance,
        "cash_deposits_pct": cash_deposits_pct,
    }

    return features


MODEL_FEATURES: List[str] = [
    "ltv_market",
    "ltv_declared",
    "emi_to_income_ratio",
    "property_value_gap_ratio",
    "income",
    "credit_score",
    "age",
    "payment_stress_index",
    "credit_utilization_ratio",
    "repayment_history_score",
    "transaction_behavior_score",
    "regional_unemployment",
    "regional_inflation",
    "recession_indicator",
    "average_monthly_balance",
    "cash_deposits_pct",
]
