from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health_and_ui():
    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "apiKey" in r_ui.text

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["catalog_tracks"] > 0


def test_profiles_tracks_and_baselines():
    profiles = client.get("/api/profiles?limit=3").json()["profiles"]
    assert len(profiles) == 3
    uid = profiles[0]["user_id"]

    tracks = client.get("/api/tracks?q=radiohead&limit=5").json()["tracks"]
    assert len(tracks) > 0

    for method in ["popularity", "cf_ease", "metadata_tfidf"]:
        resp = client.post("/api/recommend", json={"method": method, "user_id": uid, "top_k": 5})
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["recommendations"]) == 5
        assert data["used_fallback"] is False

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "rec_requests_total" in metrics_resp.text


def test_admin_providers_auth(monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "secret-test-pass")
    assert client.get("/api/admin/providers").status_code == 403
    assert client.get("/api/admin/providers", headers={"X-Admin-Token": "wrong"}).status_code == 403
    r_forbid = client.post(
        "/api/recommend",
        json={"method": "llm_direct", "user_id": "user_000001", "top_k": 5, "admin_provider_id": "polza_deepseek"},
    )
    assert r_forbid.status_code == 403

    r_ok = client.get("/api/admin/providers", headers={"X-Admin-Token": "secret-test-pass"})
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert "providers" in body
    for p in body["providers"]:
        assert "api_key" not in p
        assert "config" not in p
