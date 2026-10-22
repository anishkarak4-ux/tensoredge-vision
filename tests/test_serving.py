"""
Unit tests for FastAPI serving endpoints and dynamic batcher.
"""

import io
import pytest
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from tensoredge.serving.app import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_metadata_endpoint(client):
    response = client.get("/metadata")
    assert response.status_code == 200
    data = response.json()
    assert data["model_name"] == "TensorEdgeAnomalyNet"
    assert data["total_parameters"] > 0


def test_metrics_endpoint(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    text = response.text
    assert "tensoredge_requests_total" in text
    assert "tensoredge_anomalies_total" in text


def test_predict_endpoint_with_image(client):
    # Create test image
    img = Image.new("RGB", (64, 64), color=(120, 140, 160))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    files = {"file": ("test_surface.png", buf, "image/png")}
    response = client.post("/predict?return_heatmap=true", files=files)

    assert response.status_code == 200
    data = response.json()
    assert "is_anomalous" in data
    assert "anomaly_score" in data
    assert "threshold" in data
    assert "defect_bounding_boxes" in data
    assert "heatmap_base64" in data
    assert data["heatmap_base64"] is not None


def test_dashboard_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "TensorEdge-Vision" in response.text


def test_preset_sample_endpoint(client):
    for sample_type in ["wafer_nominal", "brushed_metal", "scratch_defect", "void_defect"]:
        response = client.get(f"/api/sample/{sample_type}")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert len(response.content) > 100
