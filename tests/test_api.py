from fastapi.testclient import TestClient

from app.main import app
from app.modules.data_input import ExampleRequest

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_score_example(monkeypatch):
    """Smoke test /score endpoint using the example payload.

    Note: This assumes model.pkl is present. For pure unit test in CI,
    you can monkeypatch AIRiskScorer.score_application if needed.
    """
    from app.modules import ml_risk_scoring

    class DummyScorer:
        def score_application(self, payload):
            return {
                "probability_of_default": 0.12,
                "risk_level": "Low Risk",
                "reasons": ["Dummy scorer used in tests."],
                "shap_explanations": {"income": -0.01},
            }

    monkeypatch.setattr(ml_risk_scoring, "AIRiskScorer", lambda *a, **k: DummyScorer())

    resp = client.post("/score", json=ExampleRequest)
    assert resp.status_code == 200
    body = resp.json()
    assert "probability_of_default" in body
    assert "risk_level" in body
    assert "reasons" in body
