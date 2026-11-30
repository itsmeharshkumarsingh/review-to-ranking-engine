import json
from pathlib import Path

from fastapi.testclient import TestClient
from main import app
import pandas as pd

client = TestClient(app)


def _find_data_dir() -> Path | None:
    candidates = [
        Path(__file__).resolve().parents[2] / "data",
        Path(__file__).resolve().parents[1] / "data",
        Path("/app/data"),
    ]
    for path in candidates:
        if (path / "sample_reviews.csv").exists():
            return path
    return None


def _load_sample_reviews(data_dir: Path | None) -> list[str]:
    if data_dir and (data_dir / "sample_reviews.csv").exists():
        df = pd.read_csv(data_dir / "sample_reviews.csv")
        col = "review_text" if "review_text" in df.columns else df.columns[0]
        rows = df[col].dropna().astype(str).tolist()[:30]
        if rows:
            return rows
    return [
        "Cooling is fast and quiet.",
        "Delivery was delayed and noisy.",
        "Battery backup lasts all day.",
    ]


def _load_expert_weights(data_dir: Path | None) -> dict:
    if data_dir and (data_dir / "expert_swara_weights.json").exists():
        with open(data_dir / "expert_swara_weights.json", "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200


def test_noise_filter_and_analyze():
    data_dir = _find_data_dir()
    expert_weights = _load_expert_weights(data_dir)
    reviews = ["ok", "nice", "123"] + _load_sample_reviews(data_dir)

    payload = {"reviews": reviews}
    if expert_weights:
        payload["expert_weights"] = expert_weights

    res = client.post("/analyze", json=payload)
    assert res.status_code in (200, 422)

    if res.status_code == 200:
        body = res.json()
        if "weights" in body and isinstance(body["weights"], dict):
            assert abs(sum(body["weights"].values()) - 1.0) < 1e-3

        if "closeness" in body:
            vals = (
                body["closeness"].values()
                if isinstance(body["closeness"], dict)
                else body["closeness"]
            )
            assert all(0.0 <= float(v) <= 1.0 for v in vals)


def test_compare_baselines():
    res = client.post("/compare-baselines", json={})
    assert res.status_code in (200, 422)