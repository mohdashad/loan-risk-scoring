from typing import List, Optional
from pydantic import BaseModel, Field, validator


class LocationRisk(BaseModel):
    unemployment_rate: float
    natural_disaster_risk: str
    crime_index: str


class PropertyDetails(BaseModel):
    price_trend: str
    market_value: float = Field(..., gt=0)
    location_risk: LocationRisk
    declared_value: float = Field(..., gt=0)


class LoanDetails(BaseModel):
    tenure_years: int = Field(..., gt=0)
    loan_amount: float = Field(..., gt=0)
    interest_rate: float = Field(..., ge=0)


class FraudRiskSignals(BaseModel):
    synthetic_identity_detected: bool
    document_consistency_check: str
    anomaly_patterns: List[str]


class ExternalData(BaseModel):
    regional_unemployment: float
    regional_inflation: float
    recession_indicator: bool
    portfolio_concentration_risk: Optional[str] = None
    industry_growth_rate: Optional[float] = None
    industry: Optional[str] = None


class IncomeSource(BaseModel):
    source: str
    monthly_average_income: float


class UtilityBill(BaseModel):
    billType: str
    average_monthly_bill: float
    on_time_payment_percentage: float
    delayed_payments_last_12_months: int


class UtilityBills(BaseModel):
    bills: List[UtilityBill]


class RentPayments(BaseModel):
    on_time_payment_percentage: float
    delayed_payments_last_12_months: int
    average_rent_amount: float


class HouseholdExpenses(BaseModel):
    utility_bills: UtilityBills
    rent_payments: RentPayments


class LoanRepayments(BaseModel):
    total_active_loans: int
    missed_emi_last_12_months: int
    emi_on_time_percentage: float


class BehaviouralIndicators(BaseModel):
    payment_stress_index: float
    priority_to_loans_over_expenses: bool
    early_warning_flags: List[str]


class BorrowerPaymentBehavior(BaseModel):
    loan_repayments: LoanRepayments
    household_expenses: HouseholdExpenses
    behavioral_indicators: BehaviouralIndicators


class CreditBehavior(BaseModel):
    emi_on_time_percentage: float
    current_loans: int
    credit_utilization_ratio: float


class DigitalPayments(BaseModel):
    monthly_volume: float
    upi_transactions_per_month: int
    business_related_percentage: float


class RiskIndicators(BaseModel):
    income_volatility_index: float
    early_warning_flags: List[str]


class BankTransactions(BaseModel):
    transaction_variance: float
    regular_inflow_pattern: bool
    cash_deposits_percentage: float
    average_monthly_balance: float


class BorrowerProfile(BaseModel):
    risk_indicators: RiskIndicators
    income_sources: List[IncomeSource]
    income: float
    employment_type: str
    digital_payments: DigitalPayments
    credit_score: float
    age: int
    credit_behavior: CreditBehavior
    borrower_payment_behavior: BorrowerPaymentBehavior
    bank_transactions: BankTransactions

    @validator("income")
    def income_positive(cls, v):
        if v <= 0:
            raise ValueError("Income must be positive")
        return v

    @validator("credit_score")
    def credit_score_range(cls, v):
        if not (300 <= v <= 900):
            raise ValueError("Credit score should be in [300, 900]")
        return v


class LoanApplicationRequest(BaseModel):
    property_details: PropertyDetails
    loan_details: LoanDetails
    fraud_risk_signals: FraudRiskSignals
    external_data: ExternalData
    borrower_profile: BorrowerProfile


# A concrete example (from your original message) to help testing / docs
ExampleRequest = {
    "property_details": {
        "price_trend": "rising",
        "market_value": 8000000,
        "location_risk": {
            "unemployment_rate": 2.0,
            "natural_disaster_risk": "Low",
            "crime_index": "Low"
        },
        "declared_value": 7600000
    },
    "loan_details": {
        "tenure_years": 10,
        "loan_amount": 1000000,
        "interest_rate": 8
    },
    "fraud_risk_signals": {
        "synthetic_identity_detected": False,
        "document_consistency_check": "passed",
        "anomaly_patterns": []
    },
    "external_data": {
        "regional_unemployment": 3.0,
        "regional_inflation": 3.2,
        "recession_indicator": False,
        "portfolio_concentration_risk": "low",
        "industry_growth_rate": 4.5,
        "industry": "IT"
    },
    "borrower_profile": {
        "risk_indicators": {
            "income_volatility_index": 0.05,
            "early_warning_flags": []
        },
        "income_sources": [
            {
                "source": "salary",
                "monthly_average_income": 300000.0
            }
        ],
        "income": 3600000,
        "employment_type": "salaried",
        "digital_payments": {
            "monthly_volume": 250000,
            "upi_transactions_per_month": 60,
            "business_related_percentage": 20
        },
        "credit_score": 810,
        "age": 35,
        "credit_behavior": {
            "emi_on_time_percentage": 100,
            "current_loans": 1,
            "credit_utilization_ratio": 0.15
        },
        "borrower_payment_behavior": {
            "loan_repayments": {
                "total_active_loans": 1,
                "missed_emi_last_12_months": 0,
                "emi_on_time_percentage": 100
            },
            "household_expenses": {
                "utility_bills": {
                    "bills": [
                        {
                            "billType": "electricity",
                            "average_monthly_bill": 3000,
                            "on_time_payment_percentage": 98,
                            "delayed_payments_last_12_months": 0
                        },
                        {
                            "billType": "water",
                            "average_monthly_bill": 500,
                            "on_time_payment_percentage": 99,
                            "delayed_payments_last_12_months": 0
                        },
                        {
                            "billType": "internet",
                            "average_monthly_bill": 800,
                            "on_time_payment_percentage": 99,
                            "delayed_payments_last_12_months": 0
                        }
                    ]
                },
                "rent_payments": {
                    "on_time_payment_percentage": 100,
                    "delayed_payments_last_12_months": 0,
                    "average_rent_amount": 25000
                }
            },
            "behavioral_indicators": {
                "payment_stress_index": 3,
                "priority_to_loans_over_expenses": True,
                "early_warning_flags": []
            }
        },
        "bank_transactions": {
            "transaction_variance": 0.05,
            "regular_inflow_pattern": True,
            "cash_deposits_percentage": 5.0,
            "average_monthly_balance": 500000
        }
    }
}
