import os
import cv2
import time
import argparse
import uuid
import numpy as np
from datetime import datetime
from app.config import GLOBAL_CONFIG
from app.database import init_db, add_violation, get_violations
from app.detection.detector import TrafficDetector
from app.tracking.tracker import TrafficTracker
from app.violations.classifier import ViolationClassifier
from app.anpr.ocr import LicensePlateOCR
from app.notifications.service import MockNotificationService

def parse_args():
    parser = argparse.ArgumentParser(description="Intelligent Multi-Violation Traffic System Demo")
    parser.add_argument("--video", type=str, default="sample.mp4", help="Path to input video file")
    parser.add_argument("--output", type=str, default="output_processed.mp4", help="Path to save output video")
    parser.add_argument("--mode", type=str, choices=["real", "simulated"], default="simulated",
                        help="CV execution mode (real YOLOv8 or simulated tracks)")
    parser.add_argument("--no-output-write", action="store_true", help="Disable writing output video file")
    return parser.parse_args()

def main():
    args = parse_args()
    
    print("\n" + "="*60)
    print("      INTELLIGENT MULTI-VIOLATION TRAFFIC SYSTEM DEMO      ")
    print("="*60)
    
    # Override configuration mode if argument is specified
    if args.mode == "simulated":
        GLOBAL_CONFIG["detector"]["use_simulation"] = True
        print("[Mode] RUNNING IN SIMULATED MODE (Deterministic Tracks)")
    else:
        GLOBAL_CONFIG["detector"]["use_simulation"] = False
        print("[Mode] RUNNING IN REAL MODE (YOLOv8 Inference)")

    # 1. Initialize Database
    print("\n[Step 1] Initializing SQLite database...")
    init_db()
    
    # 2. Check if Video Source exists; if not, generate it
    if args.video == "sample.mp4" and not os.path.exists("sample.mp4"):
        print("[Step 2] 'sample.mp4' not found. Generating synthetic video...")
        from generate_sample import create_sample_video
        create_sample_video()
    else:
        print(f"[Step 2] Using video file: {args.video}")

    # 3. Setup CV Components
    print("\n[Step 3] Initializing pipeline components...")
    detector = TrafficDetector()
    tracker = TrafficTracker()
    classifier = ViolationClassifier()
    anpr = LicensePlateOCR()
    notifier = MockNotificationService()

    # 4. Open Video capture and setup video writer
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Error: Could not open video file {args.video}")
        return
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Fallbacks for empty properties
    if width == 0 or height == 0:
        width, height = 1280, 720
    if fps == 0:
        fps = 30
        
    print(f"Video Properties: {width}x{height} @ {fps} FPS | Total Frames: {total_frames}")

    # Snapshot output directory
    snapshot_dir = os.path.join("app", "api", "static", "snapshots")
    os.makedirs(snapshot_dir, exist_ok=True)

    out = None
    if not args.no_output_write:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
        print(f"Saving processed video with overlays to: {args.output}")

    print("\n[Step 4] Starting frame processing loop...")
    frame_idx = 0
    start_time = time.time()
    
    violations_detected_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_idx += 1
        
        # Keep processing size uniform
        frame = cv2.resize(frame, (width, height))
        
        # Inference & Tracking
        detections = detector.detect(frame, frame_idx)
        active_tracks = tracker.update(detections, frame)
        
        # Check Violations (use video timeline instead of wall-clock execution speed)
        current_epoch = start_time + (frame_idx / fps)
        detected_violations = classifier.process_tracks(active_tracks, frame_idx, current_time=current_epoch)
        
        # Act on Violations
        for violation in detected_violations:
            violations_detected_count += 1
            violation_id = str(uuid.uuid4())
            track_id = violation["track_id"]
            v_type = violation["violation_type"]
            v_bbox = violation["bbox"]
            v_class = violation["vehicle_type"]
            v_conf = violation["confidence"]
            
            # Save Evidence Snapshot
            evidence_frame = frame.copy()
            cv2.rectangle(evidence_frame, (v_bbox[0], v_bbox[1]), (v_bbox[2], v_bbox[3]), (0, 0, 255), 3)
            cv2.rectangle(evidence_frame, (v_bbox[0], v_bbox[1] - 30), (v_bbox[0] + 250, v_bbox[1]), (0, 0, 255), -1)
            cv2.putText(evidence_frame, f"{v_type.replace('_', ' ').upper()} - ID {track_id}", 
                        (v_bbox[0] + 5, v_bbox[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            
            # ANPR
            plate = anpr.extract_plate(frame, v_bbox, track_id)
            cv2.rectangle(evidence_frame, (v_bbox[0], v_bbox[3]), (v_bbox[0] + 160, v_bbox[3] + 25), (0, 0, 0), -1)
            cv2.putText(evidence_frame, f"PLATE: {plate}", (v_bbox[0] + 5, v_bbox[3] + 18), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
            
            snapshot_path = os.path.join(snapshot_dir, f"{violation_id}.jpg")
            cv2.imwrite(snapshot_path, evidence_frame)
            
            # Add to Database
            add_violation(
                violation_id=violation_id,
                violation_type=v_type,
                vehicle_type=v_class,
                track_id=track_id,
                license_plate=plate,
                confidence=v_conf,
                frame_path=snapshot_path
            )
            
            print(f"[ALERT] Frame {frame_idx}: Detected \033[91m{v_type.upper()}\033[0m on {v_class} (Track {track_id}) -> Plate: {plate}")
            
            # Dispatch mock alerts
            time_str = datetime.fromtimestamp(current_epoch).strftime('%Y-%m-%d %H:%M:%S')
            notifier.send_owner_alert(violation_id, plate, v_type, time_str, snapshot_path)
            notifier.send_control_room_alert(violation_id, v_type, plate, v_conf)

        # Drawing Overlays on Output Video
        # No Parking Zone (Red Poly)
        cv2.polylines(frame, [classifier.no_parking_polygon], True, (0, 0, 255), 2)
        
        # Lane boundary (Green Poly)
        cv2.polylines(frame, [classifier.lane_polygon], True, (0, 255, 0), 2)

        # Draw active tracks
        for track in active_tracks:
            bbox = track["bbox"]
            tid = track["track_id"]
            cls = track["class_name"]
            
            if cls in ["car", "motorcycle", "bus", "truck"]:
                color = (0, 255, 255) # Cyan/Yellow
                cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
                cv2.putText(frame, f"{cls} #{tid}", (bbox[0], bbox[1] - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        
        # Overlay current frames stats
        cv2.putText(frame, f"Frame: {frame_idx}/{total_frames}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        
        if out:
            out.write(frame)
            
        if frame_idx % 30 == 0:
            print(f"Processed {frame_idx}/{total_frames} frames...")
            
    cap.release()
    if out:
        out.release()
        
    duration = time.time() - start_time
    avg_fps = frame_idx / max(duration, 0.001)
    
    print("\n" + "="*60)
    print("                     PROCESSING SUMMARY                    ")
    print("="*60)
    print(f"Total Frames Processed: {frame_idx}")
    print(f"Time Taken: {duration:.2f} seconds")
    print(f"Average Processing Speed: {avg_fps:.2f} FPS")
    print(f"Total Violations Logged: {violations_detected_count}")
    
    # Query database to show records
    db_violations = get_violations(limit=10)
    print(f"\nLast 10 Violations in SQLite Database:")
    print("-" * 80)
    print(f"{'Time':<20} | {'Type':<18} | {'Plate':<12} | {'Status':<10}")
    print("-" * 80)
    for v in db_violations:
        t_parsed = datetime.fromisoformat(v["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
        print(f"{t_parsed:<20} | {v['violation_type']:<18} | {v['license_plate']:<12} | {v['status']:<10}")
    print("-" * 80)

if __name__ == "__main__":
    main()
