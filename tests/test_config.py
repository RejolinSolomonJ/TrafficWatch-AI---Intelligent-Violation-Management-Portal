import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.config import GLOBAL_CONFIG, SYSTEM_STATE

client = TestClient(app)

def test_set_video_source():
    # Reset states before test
    GLOBAL_CONFIG["video"]["source"] = "sample.mp4"
    SYSTEM_STATE["pending_source_change"] = None
    
    # 1. Test setting to sample.mp4
    response = client.post(
        "/api/config/set_source",
        json={"source": "sample.mp4"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["video_source"] == "sample.mp4"
    assert GLOBAL_CONFIG["video"]["source"] == "sample.mp4"
    assert SYSTEM_STATE["pending_source_change"] == "sample.mp4"
    
    # 2. Test setting to a webcam index string
    response = client.post(
        "/api/config/set_source",
        json={"source": "0"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["video_source"] == "0"
    assert GLOBAL_CONFIG["video"]["source"] == "0"
    assert SYSTEM_STATE["pending_source_change"] == "0"
    
    # 3. Test setting to an empty source
    response = client.post(
        "/api/config/set_source",
        json={"source": ""}
    )
    assert response.status_code == 400
    
    # 4. Test setting to an empty spaces string (handled by custom HTTP 400 logic)
    response = client.post(
        "/api/config/set_source",
        json={"source": "   "}
    )
    assert response.status_code == 400

    # 5. Test setting with missing field (FastAPI schema validation error)
    response = client.post(
        "/api/config/set_source",
        json={}
    )
    assert response.status_code == 422
    
    # Clean up
    GLOBAL_CONFIG["video"]["source"] = "sample.mp4"
    SYSTEM_STATE["pending_source_change"] = None

def test_get_config_mode_and_toggle():
    # Preset settings
    GLOBAL_CONFIG["video"]["source"] = "sample.mp4"
    GLOBAL_CONFIG["detector"]["use_simulation"] = True
    
    response = client.get("/api/config/mode")
    assert response.status_code == 200
    data = response.json()
    assert data["use_simulation_setting"] is True
    assert data["is_sample_video"] is True
    assert data["effective_mode"] == "simulated"
    assert data["video_source"] == "sample.mp4"
    
    # Toggle mode
    response = client.post("/api/config/toggle_mode")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["use_simulation_setting"] is False
    assert data["effective_mode"] == "real_yolo"
    
    # Toggle back
    response = client.post("/api/config/toggle_mode")
    assert response.status_code == 200
    assert response.json()["use_simulation_setting"] is True

def test_websocket_endpoint():
    with client.websocket_connect("/ws") as websocket:
        websocket.close()
