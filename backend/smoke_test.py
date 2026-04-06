from __future__ import annotations

try:
    from .app_factory import create_app
except ImportError:
    from app_factory import create_app


def run_smoke_tests() -> None:
    app = create_app()
    client = app.test_client()

    health = client.get("/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"

    predict = client.post("/predict", json={"text": "Armed men robbed a shop at gunpoint"})
    assert predict.status_code == 200
    predict_data = predict.get_json()
    assert "predicted_crime_type" in predict_data
    assert "confidence_percent" in predict_data
    assert "case_id" in predict_data

    ai = client.post("/ai-analysis", json={"text": "Victim found dead after knife attack in home"})
    assert ai.status_code == 200
    ai_data = ai.get_json()
    assert "crime_summary" in ai_data
    assert "suggested_police_action" in ai_data
    assert "risk_level" in ai_data

    image_missing = client.post("/image", data={})
    assert image_missing.status_code == 400

    cases = client.get("/cases")
    assert cases.status_code == 200
    cases_data = cases.get_json()
    assert "cases" in cases_data
    assert isinstance(cases_data["cases"], list)

    history = client.get("/history")
    assert history.status_code == 200
    assert "cases" in history.get_json()

    save_case = client.post(
        "/save_case",
        json={
            "text": "Theft complaint from market area",
            "crime": "Theft",
            "risk": "Medium",
            "summary": "Complainant reported wallet theft in crowded market.",
        },
    )
    assert save_case.status_code == 200
    assert save_case.get_json().get("message") == "Saved successfully"

    print("Smoke tests passed.")


if __name__ == "__main__":
    run_smoke_tests()
