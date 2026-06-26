import cv2
import numpy as np
import time
from app.config import GLOBAL_CONFIG

class ViolationClassifier:
    def __init__(self):
        config = GLOBAL_CONFIG["violations"]
        self.lane_polygon = np.array(config["lane_polygon"], np.int32)
        self.no_parking_polygon = np.array(config["no_parking_polygon"], np.int32)
        self.no_parking_dwell_time = config["no_parking_dwell_time"]
        self.allowed_direction = config["allowed_direction"]
        self.min_displacement = config["direction_min_displacement"]
        self.triple_riding_limit = config["triple_riding_limit"]
        self.helmet_overlap_threshold = config["helmet_overlap_threshold"]

        # Track history: track_id -> list of centroids (x, y)
        self.track_history = {}
        # Parking state: track_id -> timestamp when first entered no-parking zone and became stationary
        self.parking_start_times = {}
        # Keep track of logged violations to avoid duplication (track_id, violation_type)
        self.logged_violations = set()

    def process_tracks(self, tracks, frame_idx, current_time=None):
        """
        Analyzes active tracks to detect violations.
        Args:
            tracks: list of dict: [{"track_id": int, "bbox": [x1, y1, x2, y2], "class_name": str, "confidence": float}]
            frame_idx: int, current frame number
            current_time: float, current timestamp (defaults to time.time())
        Returns:
            list of dict: [{"violation_type": str, "track_id": int, "vehicle_type": str, "confidence": float, "bbox": [x1, y1, x2, y2]}]
        """
        if current_time is None:
            current_time = time.time()

        violations = []
        
        # 1. Update Centroid History for Vehicles and Persons
        vehicles = []
        motorcycles = []
        persons = []
        helmets = []

        for track in tracks:
            cls = track["class_name"]
            bbox = track["bbox"]
            tid = track["track_id"]
            cx = (bbox[0] + bbox[2]) // 2
            cy = (bbox[1] + bbox[3]) // 2

            if tid not in self.track_history:
                self.track_history[tid] = []
            self.track_history[tid].append((cx, cy))
            
            # Keep history buffer size reasonable
            if len(self.track_history[tid]) > 100:
                self.track_history[tid].pop(0)

            if cls in ["car", "bus", "truck", "motorcycle"]:
                vehicles.append(track)
                if cls == "motorcycle":
                    motorcycles.append(track)
            elif cls == "person":
                persons.append(track)
            elif cls == "helmet":
                helmets.append(track)

        # 2. Check Wrong-Route and Lane Violation for all vehicles
        for veh in vehicles:
            tid = veh["track_id"]
            bbox = veh["bbox"]
            cx = (bbox[0] + bbox[2]) // 2
            cy = (bbox[1] + bbox[3]) // 2

            # -- LANE VIOLATION --
            # Bounding box centroid crosses the lane boundary polygon
            is_lane_violation = cv2.pointPolygonTest(self.lane_polygon, (float(cx), float(cy)), False) >= 0
            if is_lane_violation:
                violation_key = (tid, "lane_violation")
                if violation_key not in self.logged_violations:
                    self.logged_violations.add(violation_key)
                    violations.append({
                        "violation_type": "lane_violation",
                        "track_id": tid,
                        "vehicle_type": veh["class_name"],
                        "confidence": veh["confidence"],
                        "bbox": bbox
                    })

            # -- WRONG ROUTE --
            # Compare current centroid with centroid from 15 frames ago
            history = self.track_history[tid]
            if len(history) >= 15:
                start_cx, start_cy = history[-15]
                dx = cx - start_cx
                dy = cy - start_cy

                is_wrong = False
                if self.allowed_direction == "down" and dy < -self.min_displacement:
                    is_wrong = True
                elif self.allowed_direction == "up" and dy > self.min_displacement:
                    is_wrong = True
                elif self.allowed_direction == "right" and dx < -self.min_displacement:
                    is_wrong = True
                elif self.allowed_direction == "left" and dx > self.min_displacement:
                    is_wrong = True

                if is_wrong:
                    violation_key = (tid, "wrong_route")
                    if violation_key not in self.logged_violations:
                        self.logged_violations.add(violation_key)
                        violations.append({
                            "violation_type": "wrong_route",
                            "track_id": tid,
                            "vehicle_type": veh["class_name"],
                            "confidence": veh["confidence"],
                            "bbox": bbox
                        })

            # -- ILLEGAL PARKING --
            # Check if vehicle is in the no-parking polygon
            in_no_parking = cv2.pointPolygonTest(self.no_parking_polygon, (float(cx), float(cy)), False) >= 0
            if in_no_parking:
                # Check if stationary (average movement over last 15 frames is small)
                is_stationary = True
                if len(history) >= 15:
                    recent = history[-15:]
                    xs = [pt[0] for pt in recent]
                    ys = [pt[1] for pt in recent]
                    std_x = np.std(xs)
                    std_y = np.std(ys)
                    # Low standard deviation of positions implies stationary
                    if std_x >= 4.0 or std_y >= 4.0:
                        is_stationary = False

                if is_stationary:
                    if tid not in self.parking_start_times:
                        self.parking_start_times[tid] = current_time
                    else:
                        parked_duration = current_time - self.parking_start_times[tid]
                        if parked_duration >= self.no_parking_dwell_time:
                            violation_key = (tid, "illegal_parking")
                            if violation_key not in self.logged_violations:
                                self.logged_violations.add(violation_key)
                                violations.append({
                                    "violation_type": "illegal_parking",
                                    "track_id": tid,
                                    "vehicle_type": veh["class_name"],
                                    "confidence": veh["confidence"],
                                    "bbox": bbox
                                })
                else:
                    # Moved - reset entry timer
                    self.parking_start_times.pop(tid, None)
            else:
                # Left zone - reset entry timer
                self.parking_start_times.pop(tid, None)

        # 3. Check Triple Riding for Motorcycles
        for mc in motorcycles:
            tid = mc["track_id"]
            bbox = mc["bbox"]
            
            # Count overlapping persons
            overlapping_persons = []
            for p in persons:
                p_bbox = p["bbox"]
                p_cx = (p_bbox[0] + p_bbox[2]) // 2
                p_cy = (p_bbox[1] + p_bbox[3]) // 2
                
                # Check if person's centroid is inside or near the motorcycle's bounding box
                # Expand motorcycle bbox slightly for safety
                mc_x1 = bbox[0] - 15
                mc_y1 = bbox[1] - 15
                mc_x2 = bbox[2] + 15
                mc_y2 = bbox[3] + 15
                
                if mc_x1 <= p_cx <= mc_x2 and mc_y1 <= p_cy <= mc_y2:
                    overlapping_persons.append(p)

            if len(overlapping_persons) >= self.triple_riding_limit:
                violation_key = (tid, "triple_riding")
                if violation_key not in self.logged_violations:
                    self.logged_violations.add(violation_key)
                    violations.append({
                        "violation_type": "triple_riding",
                        "track_id": tid,
                        "vehicle_type": "motorcycle",
                        "confidence": mc["confidence"],
                        "bbox": bbox
                    })

        # 4. Check Helmetless Riding for Riders on Motorcycles
        # Find which persons are on motorcycles
        for mc in motorcycles:
            tid = mc["track_id"]
            mc_bbox = mc["bbox"]
            
            # Find riders
            riders_on_mc = []
            for p in persons:
                p_bbox = p["bbox"]
                p_cx = (p_bbox[0] + p_bbox[2]) // 2
                p_cy = (p_bbox[1] + p_bbox[3]) // 2
                
                # If person overlaps with motorcycle
                if mc_bbox[0] - 10 <= p_cx <= mc_bbox[2] + 10 and mc_bbox[1] - 10 <= p_cy <= mc_bbox[3] + 10:
                    riders_on_mc.append(p)
            
            # For each rider, check if they have a helmet on their head
            for rider in riders_on_mc:
                r_bbox = rider["bbox"]
                r_w = r_bbox[2] - r_bbox[0]
                r_h = r_bbox[3] - r_bbox[1]
                
                # Head region is the top 30% of the rider's bbox
                head_y1 = r_bbox[1]
                head_y2 = r_bbox[1] + int(r_h * 0.35)
                head_x1 = r_bbox[0]
                head_x2 = r_bbox[2]
                
                has_helmet = False
                for h in helmets:
                    h_bbox = h["bbox"]
                    # Calculate intersection between helmet bbox and head region
                    ix1 = max(head_x1, h_bbox[0])
                    iy1 = max(head_y1, h_bbox[1])
                    ix2 = min(head_x2, h_bbox[2])
                    iy2 = min(head_y2, h_bbox[3])
                    
                    if ix2 > ix1 and iy2 > iy1:
                        # Overlap area
                        inter_area = (ix2 - ix1) * (iy2 - iy1)
                        h_area = (h_bbox[2] - h_bbox[0]) * (h_bbox[3] - h_bbox[1])
                        # Overlap ratio relative to helmet size
                        overlap_ratio = inter_area / float(h_area)
                        if overlap_ratio >= self.helmet_overlap_threshold:
                            has_helmet = True
                            break
                
                if not has_helmet:
                    violation_key = (tid, "helmetless_riding")
                    if violation_key not in self.logged_violations:
                        self.logged_violations.add(violation_key)
                        violations.append({
                            "violation_type": "helmetless_riding",
                            "track_id": tid,
                            "vehicle_type": "motorcycle",
                            "confidence": mc["confidence"],
                            "bbox": mc_bbox # Associate violation with motorcycle bbox
                        })

        # Remove histories of deleted track IDs to prevent memory leaks
        current_track_ids = {t["track_id"] for t in tracks}
        for tid in list(self.track_history.keys()):
            if tid not in current_track_ids:
                # Keep history for some frames in case tracking drops briefly, otherwise pop
                if len(self.track_history[tid]) > 0:
                    self.track_history.pop(tid, None)
                    self.parking_start_times.pop(tid, None)

        return violations
