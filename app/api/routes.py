import cv2
import os
import shutil
import queue
from fastapi import APIRouter, Request, HTTPException, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from app.config import GLOBAL_CONFIG
from app.database import (
    get_violations, get_violation_by_id, lookup_vehicle, 
    get_violation_stats, get_db_connection
)
from app.notifications.service import MockNotificationService

router = APIRouter()

# Thread-safe queue for real-time violations
VIOLATION_QUEUE = queue.Queue()

class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                pass

manager = ConnectionManager()

@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            # Maintain connection and listen for client disconnects
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception:
        manager.disconnect(websocket)

# Setup Template Directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "api", "templates"))

# Shared memory state for streaming active pipeline info (imported/updated by cv pipeline)
# We store these inside routes or a shared config.
try:
    from app.config import SYSTEM_STATE
except ImportError:
    # Fallback if config doesn't have it yet
    SYSTEM_STATE = {"active_tracks": 0, "fps": 0.0, "latest_frame": None}

notification_service = MockNotificationService()

@router.get("/", response_class=HTMLResponse)
async def read_dashboard(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@router.get("/api/violations")
async def list_violations(
    limit: int = 50, 
    offset: int = 0, 
    violation_type: str = None, 
    license_plate: str = None
):
    try:
        violations = get_violations(limit=limit, offset=offset, violation_type=violation_type, license_plate=license_plate)
        # For each violation, append registry details if available
        for v in violations:
            reg = lookup_vehicle(v["license_plate"])
            if reg:
                v.update(reg)
        return violations
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/api/violations/{violation_id}")
async def read_violation(violation_id: str):
    violation = get_violation_by_id(violation_id)
    if not violation:
        raise HTTPException(status_code=404, detail="Violation not found")
        
    reg = lookup_vehicle(violation["license_plate"])
    if reg:
        violation.update(reg)
    return violation

@router.post("/api/violations/{violation_id}/notify")
async def dispatch_notification(violation_id: str):
    violation = get_violation_by_id(violation_id)
    if not violation:
        raise HTTPException(status_code=404, detail="Violation not found")
        
    success = notification_service.send_owner_alert(
        violation_id=violation["id"],
        license_plate=violation["license_plate"],
        violation_type=violation["violation_type"],
        timestamp=violation["timestamp"],
        frame_path=violation["frame_path"]
    )
    
    if success:
        return {"success": True, "message": "Notification dispatched."}
    else:
        return {"success": False, "error": "Notification dispatch failed."}

@router.get("/api/stats")
async def get_stats():
    try:
        stats = get_violation_stats()
        stats["active_tracks"] = SYSTEM_STATE.get("active_tracks", 0)
        stats["fps"] = SYSTEM_STATE.get("fps", 0.0)
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# MJPEG Stream generator
def gen_frames():
    while True:
        frame = SYSTEM_STATE.get("latest_frame")
        if frame is not None:
            # Encode frame to JPEG
            ret, buffer = cv2.imencode('.jpg', frame)
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        # Release cpu slice
        import time
        time.sleep(0.033) # Match ~30 fps refresh rate

@router.get("/video_feed")
async def video_feed():
    return StreamingResponse(
        gen_frames(), 
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@router.post("/api/upload_video")
async def upload_video(file: UploadFile = File(...)):
    try:
        # Create uploads folder under static files directory so we can reference it if needed
        uploads_dir = os.path.join(BASE_DIR, "api", "static", "uploads")
        os.makedirs(uploads_dir, exist_ok=True)
        
        # Save file to uploads directory
        file_path = os.path.join(uploads_dir, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Update global config source path
        GLOBAL_CONFIG["video"]["source"] = file_path
        
        # Queue source change in pipeline
        SYSTEM_STATE["pending_source_change"] = file_path
        
        return {
            "success": True, 
            "message": f"Video '{file.filename}' uploaded and queued for processing.",
            "file_path": file_path
        }
    except Exception as e:
        return {"success": False, "error": str(e)}

from pydantic import BaseModel

class SourceSchema(BaseModel):
    source: str

@router.get("/api/config/mode")
async def get_config_mode():
    current_source = GLOBAL_CONFIG["video"]["source"]
    is_sample = "sample.mp4" in os.path.basename(str(current_source)).lower()
    return {
        "use_simulation_setting": GLOBAL_CONFIG["detector"]["use_simulation"],
        "is_sample_video": is_sample,
        "effective_mode": "simulated" if (GLOBAL_CONFIG["detector"]["use_simulation"] and is_sample) else "real_yolo",
        "video_source": str(current_source)
    }

@router.post("/api/config/toggle_mode")
async def toggle_config_mode():
    current = GLOBAL_CONFIG["detector"]["use_simulation"]
    GLOBAL_CONFIG["detector"]["use_simulation"] = not current
    
    current_source = GLOBAL_CONFIG["video"]["source"]
    is_sample = "sample.mp4" in os.path.basename(str(current_source)).lower()
    
    return {
        "success": True,
        "use_simulation_setting": GLOBAL_CONFIG["detector"]["use_simulation"],
        "is_sample_video": is_sample,
        "effective_mode": "simulated" if (GLOBAL_CONFIG["detector"]["use_simulation"] and is_sample) else "real_yolo",
        "video_source": str(current_source)
    }

@router.post("/api/config/set_source")
async def set_video_source(payload: SourceSchema):
    source_val = payload.source.strip()
    if not source_val:
        raise HTTPException(status_code=400, detail="Source cannot be empty")
    
    # Update configurations
    GLOBAL_CONFIG["video"]["source"] = source_val
    SYSTEM_STATE["pending_source_change"] = source_val
    
    is_sample = "sample.mp4" in os.path.basename(source_val).lower()
    
    return {
        "success": True,
        "message": f"Video source updated to '{source_val}'",
        "video_source": source_val,
        "use_simulation_setting": GLOBAL_CONFIG["detector"]["use_simulation"],
        "is_sample_video": is_sample,
        "effective_mode": "simulated" if (GLOBAL_CONFIG["detector"]["use_simulation"] and is_sample) else "real_yolo"
    }


