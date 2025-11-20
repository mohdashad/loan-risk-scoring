from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.modules.data_input import LoanApplicationRequest, ExampleRequest
from app.modules.ml_risk_scoring import AIRiskScorer

app = FastAPI(
    title="Loan Risk Scoring API",
    description="API for scoring loan applications using a RandomForest model with explainability.",
    version="1.0.0",
)

# Allow CORS for demo / local testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

scorer = AIRiskScorer()


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/score")
def score_loan(request: LoanApplicationRequest):
    """Score a single loan application and return risk metrics."""
    result = scorer.score_application(request.dict())
    return result


@app.get("/example")
def example_payload():
    """Return an example payload that the API accepts (useful for testing)."""
    return ExampleRequest
