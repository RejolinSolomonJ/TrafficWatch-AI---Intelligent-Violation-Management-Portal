import io
import os
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.config import SYSTEM_STATE

client = TestClient(app)

def test_upload_video():
    # Ensure pending_source_change starts as None
    SYSTEM_STATE["pending_source_change"] = None
    
    # Create a mock video file content
    file_content = b"fake video content for testing upload endpoint"
    file_name = "test_upload_video.mp4"
    
    # Send POST request with file
    response = client.post(
        "/api/upload_video",
        files={"file": (file_name, io.BytesIO(file_content), "video/mp4")}
    )
    
    # Assert HTTP 200
    assert response.status_code == 200
    
    # Assert JSON response fields
    data = response.json()
    assert data["success"] is True
    assert "uploaded and queued for processing" in data["message"]
    assert "file_path" in data
    
    # Check SYSTEM_STATE has the new path
    uploaded_path = data["file_path"]
    assert SYSTEM_STATE["pending_source_change"] == uploaded_path
    assert os.path.exists(uploaded_path)
    
    # Clean up uploaded test file
    if os.path.exists(uploaded_path):
        os.remove(uploaded_path)
    
    # Reset state
    SYSTEM_STATE["pending_source_change"] = None
