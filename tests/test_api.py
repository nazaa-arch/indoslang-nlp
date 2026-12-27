"""Unit tests for optional FastAPI microservice (v3.0.0)."""

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from indoslang.api import create_app  # noqa: E402


def test_fastapi_endpoints():
    client = TestClient(create_app(preset="social_media"))

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_norm = client.post("/v1/normalize", json={"text": "gw mager bgt", "trace": True})
    assert r_norm.status_code == 200
    assert r_norm.json()["text"] == "saya malas gerak banget"

    r_batch = client.post("/v1/batch", json={"texts": ["gw mager bgt", "produknya bgs"]})
    assert r_batch.status_code == 200
    assert r_batch.json()["report"]["total_docs"] == 2

    r_com = client.post(
        "/v1/live-commerce/extract",
        json={"text": "diskon 50% gratis ongkir checkout sekarang", "known_brands": ["Cap Gajah"]},
    )
    assert r_com.status_code == 200
    assert r_com.json()["has_promo"] is True

    r_tr = client.post(
        "/v1/transcript/clean",
        json={"segments": ["[00:01] host: eee halo kak"]},
    )
    assert r_tr.status_code == 200
    assert len(r_tr.json()["cleaned_segments"]) == 1
