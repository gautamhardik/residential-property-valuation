"""HTTP behaviour of the FastAPI service."""

import json

import pytest
from fastapi.testclient import TestClient

from valuation.schema import ROOT, SCHEMA
from valuation.server import create_app

GOLDEN = json.loads((ROOT / "tests/fixtures/golden.json").read_text(encoding="utf-8"))
HOME = GOLDEN["homes"][0]
JSON = {"Content-Type": "application/json"}


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(rate_limit=10_000)) as test_client:
        yield test_client


def test_predict(client):
    response = client.post("/api/predict", json=HOME["input"])
    assert response.status_code == 200
    assert response.json() == HOME["output"]
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-request-id"]


def test_validation_error_format(client):
    response = client.post("/api/predict", json={**HOME["input"], "bedrooms": 99})
    body = response.json()
    assert response.status_code == 422
    assert body["details"] == [
        {"field": "bedrooms", "message": "Bedrooms must be between 0 and 11."}
    ]
    assert body["error"] == body["details"][0]["message"]
    assert body["request_id"] == response.headers["x-request-id"]


@pytest.mark.parametrize(
    "body", ["{", "", '{"bedrooms": NaN}', "[" * 10_000, b"\xef\xbb\xbf{}", b'{"\xff": 1}']
)
def test_malformed_json(client, body):
    assert client.post("/api/predict", content=body, headers=JSON).status_code == 400


def test_unprintable_field_name(client):
    response = client.post("/api/predict", content=r'{"\ud800": 1}', headers=JSON)
    assert response.status_code == 422


def test_body_limit_and_content_type(client):
    big = "x" * (SCHEMA["max_body_bytes"] + 1)
    assert client.post("/api/predict", content=big, headers=JSON).status_code == 413
    form = {"Content-Type": "text/plain"}
    assert client.post("/api/predict", content="{}", headers=form).status_code == 415


def test_wrong_method_and_unknown_path(client):
    response = client.get("/api/predict")
    assert response.status_code == 405
    assert response.headers["allow"] == "POST"
    assert "error" in response.json()
    assert client.options("/api/predict").headers["allow"] == "POST"
    assert client.get("/api/nothing").status_code == 404


def test_health_and_metadata(client):
    for path in ("/api/health", "/health"):
        assert client.get(path).json() == {
            "status": "ok",
            "model_version": GOLDEN["model_version"],
        }
        assert client.head(path).status_code == 200
    meta = client.get("/api/metadata").json()
    assert len(meta["zip_codes"]) == 70
    assert "zip_table" not in meta


def test_page_assets_and_security_headers(client):
    scripts = ("/app.js", "/scene.js", "/vendor/three.module.min.js", "/vendor/three.core.min.js")
    for path in (
        "/",
        "/styles.css",
        "/favicon.svg",
        "/og.jpg",
        "/vendor/three.LICENSE.txt",
        *scripts,
    ):
        response = client.get(path)
        assert response.status_code == 200
        if path in scripts:  # browsers refuse module scripts with any other type
            assert response.headers["content-type"].startswith("text/javascript")
        assert "default-src 'self'" in response.headers["content-security-policy"]
        assert response.headers["x-content-type-options"] == "nosniff"
    assert client.get("/vendor/three.core.min.js").headers["content-encoding"] == "gzip"
    assert client.get("/../pyproject.toml").status_code == 404


def test_openapi_describes_the_request(client):
    operation = client.get("/openapi.json").json()["paths"]["/api/predict"]["post"]
    schema = operation["requestBody"]["content"]["application/json"]["schema"]
    assert "zipcode" in schema["required"]
    assert schema["additionalProperties"] is False


def test_rate_limit():
    with TestClient(create_app(rate_limit=2)) as limited:
        codes = [limited.post("/api/predict", json=HOME["input"]).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        blocked = limited.post("/api/predict", json=HOME["input"])
        assert 1 <= int(blocked.headers["retry-after"]) <= 61
        assert limited.get("/api/health").status_code == 200


def test_unexpected_errors_are_hidden(client, monkeypatch, caplog):
    def broken(*_):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(client.app.state.valuator, "valuate", broken)
    response = client.post("/api/predict", json=HOME["input"])
    assert response.status_code == 500
    assert "secret detail" not in response.text
    # The id given to the user finds the full error in the log.
    assert response.json()["request_id"] in caplog.text
    assert "secret detail" in caplog.text
