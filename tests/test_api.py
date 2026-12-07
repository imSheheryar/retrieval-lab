from __future__ import annotations

from fastapi.testclient import TestClient

from retrievallab.serving.api import create_app


class FakeService:
    request_count = 0
    last_latency_ms = 1.5

    def health(self):
        return {"status": "ok", "n_users": 10, "n_items": 5, "index": "HNSW32", "requests": 0}

    def users(self, limit=50):
        return [{"index": 0, "user_id": 7, "activity": 12}]

    def recommend(self, user_idx, k=10):
        if user_idx >= 10:
            raise ValueError("user index out of range")
        return [{"item_id": 1, "title": "Movie", "genres": ["Drama"], "year": 1999, "score": 0.5}]

    def retrieve(self, user_idx, k=10):
        if user_idx >= 10:
            raise ValueError("user index out of range")
        return [{"item_id": 1, "title": "Movie", "genres": ["Drama"], "year": 1999, "score": None}]


def test_endpoints():
    client = TestClient(create_app(FakeService()))
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/users").json()[0]["user_id"] == 7
    rec = client.get("/recommend/0?k=1").json()
    assert rec["items"][0]["title"] == "Movie"
    assert client.get("/recommend/99").status_code == 404
    assert client.get("/retrieve/0").status_code == 200
    assert client.get("/").status_code == 200
