import os
import cv2
import time
import uuid
import threading
import logging
import numpy as np
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from app.config import GLOBAL_CONFIG, SYSTEM_STATE
import asyncio
from app.api.routes import router, VIOLATION_QUEUE, manager
from app.database import init_db, add_violation, lookup_vehicle, get_violation_stats
from app.detection.detector import TrafficDetector
from app.tracking.tracker import TrafficTracker
from app.violations.classifier import ViolationClassifier
from app.anpr.ocr import LicensePlateOCR
from app.notifications.service import MockNotificationService

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("MainPipeline")

app = FastAPI(
    title="Intelligent Traffic Monitoring System",
    description="FastAPI Backend & CV Pipeline for Multi-Violation Traffic Detection",
    version="1.0.0"
)

# Ensure snapshot directory exists
SNAPSHOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "api", "static", "snapshots")
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# Mount Static Files
app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(os.path.abspath(__file__)), "api", "static")), name="static")

# Include Router
app.include_router(router)

# CV Pipeline State
pipeline_running = False
pipeline_thread = None

def run_cv_pipeline():
    global pipeline_running
    logger.info("Starting Computer-Vision pipeline...")
    
    # 1. Initialize DB
    init_db()
    
    # 2. Initialize Components
    detector = TrafficDetector()
    tracker = TrafficTracker()
    classifier = ViolationClassifier()
    anpr = LicensePlateOCR()
    notifier = MockNotificationService()
    
    # 3. Open Video Source
    video_source = GLOBAL_CONFIG["video"]["source"]
    target_fps = GLOBAL_CONFIG["video"]["fps"]
    frame_delay = 1.0 / target_fps
    
    # Check if the video source is a local file, RTSP or integer index
    if isinstance(video_source, str) and video_source.isdigit():
        video_source = int(video_source)
        
    is_file = isinstance(video_source, str) and os.path.exists(video_source)
    if not is_file and not isinstance(video_source, int) and not (isinstance(video_source, str) and (video_source.startswith("rtsp://") or video_source.startswith("http://") or video_source.startswith("https://"))):
        # Fallback to webcam if configured source is missing/invalid
        logger.warning(f"Video source '{video_source}' not found or invalid. Defaulting to system camera (0).")
        video_source = 0
        is_file = False
        
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        logger.error(f"Failed to open video source: {video_source}")
        pipeline_running = False
        return
        
    frame_idx = 0
    logger.info(f"Video stream connected successfully. Source: {video_source}")
    
    while pipeline_running:
        # Check for dynamic video source changes
        pending_source = SYSTEM_STATE.get("pending_source_change")
        if pending_source is not None:
            logger.info(f"Switching video source to: {pending_source}")
            cap.release()
            
            # Reset states
            GLOBAL_CONFIG["video"]["source"] = pending_source
            video_source = pending_source
            
            if isinstance(video_source, str) and video_source.isdigit():
                video_source = int(video_source)
                
            is_file = isinstance(video_source, str) and os.path.exists(video_source)
            cap = cv2.VideoCapture(video_source)
            frame_idx = 0
            classifier.logged_violations.clear()
            classifier.track_history.clear()
            classifier.parking_start_times.clear()
            
            # Reset the trigger
            SYSTEM_STATE["pending_source_change"] = None
            if not cap.isOpened():
                logger.error(f"Failed to open new video source: {video_source}")
                # fallback to sample.mp4
                video_source = "sample.mp4"
                GLOBAL_CONFIG["video"]["source"] = video_source
                is_file = True
                cap = cv2.VideoCapture(video_source)
            continue

        start_time = time.time()
        
        ret, frame = cap.read()
        if not ret:
            if is_file:
                # Loop back to the start of the video for continuous dashboard streaming
                logger.info("Video ended. Restarting video feed for demonstration.")
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                frame_idx = 0
                classifier.logged_violations.clear() # Reset logging set for demo loop
                continue
            else:
                logger.warning("Empty frame received. Retrying...")
                time.sleep(0.1)
                continue
                
        frame_idx += 1
        
        # Resize frame to standard size for processing and display consistency
        process_w = GLOBAL_CONFIG["video"]["width"]
        process_h = GLOBAL_CONFIG["video"]["height"]
        frame = cv2.resize(frame, (process_w, process_h))
        
        # 4. Inference & Tracking
        detections = detector.detect(frame, frame_idx)
        active_tracks = tracker.update(detections, frame)
        
        # 5. Process Violations
        current_epoch = time.time()
        detected_violations = classifier.process_tracks(active_tracks, frame_idx, current_time=current_epoch)
        
        # Update metrics state
        SYSTEM_STATE["active_tracks"] = len([t for t in active_tracks if t["class_name"] in ["car", "motorcycle", "bus", "truck"]])
        
        # 6. Act on Violations
        for violation in detected_violations:
            violation_id = str(uuid.uuid4())
            track_id = violation["track_id"]
            v_type = violation["violation_type"]
            v_bbox = violation["bbox"]
            v_class = violation["vehicle_type"]
            v_conf = violation["confidence"]
            
            # Save Evidence Snapshot (Crop with border or overlay highlighted frame)
            # Create a labeled evidence photo
            evidence_frame = frame.copy()
            
            # Draw red violation bounding box
            cv2.rectangle(evidence_frame, (v_bbox[0], v_bbox[1]), (v_bbox[2], v_bbox[3]), (0, 0, 255), 3)
            # Draw violation title banner
            cv2.rectangle(evidence_frame, (v_bbox[0], v_bbox[1] - 30), (v_bbox[0] + 250, v_bbox[1]), (0, 0, 255), -1)
            cv2.putText(evidence_frame, f"{v_type.replace('_', ' ').title()} - ID {track_id}", 
                        (v_bbox[0] + 5, v_bbox[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            
            # Extract plate number via ANPR
            plate = anpr.extract_plate(frame, v_bbox, track_id)
            
            # Draw plate details on evidence frame
            cv2.rectangle(evidence_frame, (v_bbox[0], v_bbox[3]), (v_bbox[0] + 160, v_bbox[3] + 25), (0, 0, 0), -1)
            cv2.putText(evidence_frame, f"PLATE: {plate}", (v_bbox[0] + 5, v_bbox[3] + 18), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
            
            # Save image
            snapshot_filename = f"{violation_id}.jpg"
            snapshot_path = os.path.join(SNAPSHOT_DIR, snapshot_filename)
            cv2.imwrite(snapshot_path, evidence_frame)
            
            # Log to DB
            logger.info(f"Logging violation: {v_type} for track ID {track_id}, Plate: {plate}")
            add_violation(
                violation_id=violation_id,
                violation_type=v_type,
                vehicle_type=v_class,
                track_id=track_id,
                license_plate=plate,
                confidence=v_conf,
                frame_path=snapshot_path
            )
            
            # Queue violation data for real-time WebSocket broadcast
            violation_payload = {
                "id": violation_id,
                "timestamp": datetime_str(current_epoch),
                "violation_type": v_type,
                "vehicle_type": v_class,
                "track_id": int(track_id),
                "license_plate": plate,
                "confidence": float(v_conf),
                "frame_path": snapshot_path,
                "is_notified": 0,
                "status": "Logged"
            }
            reg_info = lookup_vehicle(plate)
            if reg_info:
                violation_payload.update(reg_info)
            VIOLATION_QUEUE.put(violation_payload)
            
            # Send Notification asynchronously so the frame processing loop is never blocked
            threading.Thread(
                target=notifier.send_owner_alert,
                args=(violation_id, plate, v_type, datetime_str(current_epoch), snapshot_path),
                daemon=True
            ).start()
            
            threading.Thread(
                target=notifier.send_control_room_alert,
                args=(violation_id, v_type, plate, v_conf),
                daemon=True
            ).start()

        # 7. Render Stream Visualizations
        # No Parking Zone (Red Poly)
        cv2.polylines(frame, [classifier.no_parking_polygon], True, (0, 0, 255), 2)
        cv2.putText(frame, "NO PARKING ZONE", (classifier.no_parking_polygon[0][0], classifier.no_parking_polygon[0][1] - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        
        # Lane restricted boundary (Green Poly)
        cv2.polylines(frame, [classifier.lane_polygon], True, (0, 255, 0), 2)
        cv2.putText(frame, "RESTRICTED LANE", (classifier.lane_polygon[0][0], classifier.lane_polygon[0][1] - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

        # Draw active trackers
        for track in active_tracks:
            bbox = track["bbox"]
            tid = track["track_id"]
            cls = track["class_name"]
            
            # Color code based on class
            if cls == "car":
                color = (255, 200, 0) # Cyan-blueish
            elif cls == "motorcycle":
                color = (0, 200, 255) # Yellow-gold
            elif cls == "person":
                color = (255, 100, 255) # Pink
            else:
                color = (200, 200, 200) # Gray
                
            # Draw tracking bounding boxes
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            cv2.putText(frame, f"{cls} #{tid}", (bbox[0], bbox[1] - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        # Compute process time and latency
        elapsed = time.time() - start_time
        fps = 1.0 / max(elapsed, 0.001)
        SYSTEM_STATE["fps"] = fps
        
        # Burn latency overlay
        cv2.putText(frame, f"FPS: {fps:.1f} | Frame Latency: {elapsed*1000:.1f}ms", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if elapsed < 0.2 else (0, 165, 255), 2, cv2.LINE_AA)

        # Update latest frame buffer for MJPEG Streaming Response
        SYSTEM_STATE["latest_frame"] = frame
        
        # Pacing: delay frame loading if processing is too fast for standard video rate
        sleep_dur = frame_delay - elapsed
        if sleep_dur > 0:
            time.sleep(sleep_dur)
            
    cap.release()
    logger.info("CV pipeline stopped, device released.")

def datetime_str(epoch):
    return time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(epoch))

async def broadcast_violations_and_stats():
    logger.info("Starting WebSocket broadcaster task...")
    last_system_update = 0
    while True:
        try:
            # 1. Process all queued violations
            while not VIOLATION_QUEUE.empty():
                violation_data = VIOLATION_QUEUE.get_nowait()
                # Fetch updated database statistics
                stats = get_violation_stats()
                stats["active_tracks"] = SYSTEM_STATE.get("active_tracks", 0)
                stats["fps"] = SYSTEM_STATE.get("fps", 0.0)
                
                await manager.broadcast({
                    "type": "new_violation",
                    "data": violation_data,
                    "stats": stats
                })
                VIOLATION_QUEUE.task_done()

            # 2. Periodically broadcast system status (every 1.0 seconds)
            now = time.time()
            if now - last_system_update >= 1.0:
                stats = get_violation_stats()
                stats["active_tracks"] = SYSTEM_STATE.get("active_tracks", 0)
                stats["fps"] = SYSTEM_STATE.get("fps", 0.0)
                
                await manager.broadcast({
                    "type": "system_status",
                    "fps": stats["fps"],
                    "active_tracks": stats["active_tracks"],
                    "stats": stats
                })
                last_system_update = now

        except Exception as e:
            logger.error(f"Error in WebSocket broadcaster task: {e}")
            
        await asyncio.sleep(0.1)

@app.on_event("startup")
def startup_event():
    global pipeline_running, pipeline_thread
    pipeline_running = True
    pipeline_thread = threading.Thread(target=run_cv_pipeline, daemon=True)
    pipeline_thread.start()
    logger.info("Application starting up, CV background thread spawned.")
    
    # Start WebSocket broadcaster task
    asyncio.create_task(broadcast_violations_and_stats())

@app.on_event("shutdown")
def shutdown_event():
    global pipeline_running
    pipeline_running = False
    if pipeline_thread:
        pipeline_thread.join(timeout=3)
    logger.info("Application shutting down.")

if __name__ == "__main__":
    import uvicorn
    # Pre-seed/init DB
    init_db()
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
