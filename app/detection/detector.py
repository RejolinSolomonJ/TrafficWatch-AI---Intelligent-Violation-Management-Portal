import os
import cv2
import numpy as np
from app.config import GLOBAL_CONFIG

class TrafficDetector:
    def __init__(self):
        self.conf_threshold = GLOBAL_CONFIG["detector"]["confidence_threshold"]
        self.device = GLOBAL_CONFIG["detector"]["device"]
        self.model = None
        print("TrafficDetector initialized. Mode will be determined dynamically per frame.")

    def detect(self, frame, frame_idx):
        """
        Run detection on a frame.
        Returns:
            list of dict: [{"bbox": [x1, y1, x2, y2], "confidence": float, "class_name": str}]
        """
        current_source = GLOBAL_CONFIG["video"]["source"]
        is_sample = "sample.mp4" in os.path.basename(current_source).lower()
        use_sim = GLOBAL_CONFIG["detector"]["use_simulation"] and is_sample

        if use_sim:
            return self._get_simulated_detections(frame_idx)
        else:
            if self.model is None:
                try:
                    from ultralytics import YOLO
                    model_path = GLOBAL_CONFIG["detector"]["model_path"]
                    print(f"Loading YOLOv8 model from {model_path} on {self.device}...")
                    self.model = YOLO(model_path)
                    print("YOLOv8 model loaded successfully.")
                except Exception as e:
                    print(f"Failed to load YOLOv8 model: {e}. Falling back to simulated coordinates.")
                    return self._get_simulated_detections(frame_idx)
            return self._get_real_detections(frame)

    def _get_real_detections(self, frame):
        detections = []
        results = self.model(frame, device=self.device, verbose=False)
        
        # COCO class mapping
        coco_classes = {
            0: "person",
            1: "bicycle",
            2: "car",
            3: "motorcycle",
            5: "bus",
            7: "truck"
        }
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                
                if conf >= self.conf_threshold and cls_id in coco_classes:
                    class_name = coco_classes[cls_id]
                    xyxy = box.xyxy[0].tolist()
                    detections.append({
                        "bbox": [int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])],
                        "confidence": conf,
                        "class_name": class_name
                    })
        return detections

    def _get_simulated_detections(self, frame_idx):
        """
        Generates simulated detections matching the trajectories in generate_sample.py
        """
        detections = []
        fps = GLOBAL_CONFIG["video"]["fps"]
        height = GLOBAL_CONFIG["video"]["height"]
        
        # Track 1: Car 1 (Normal flow, moves down)
        y1 = 50 + frame_idx * 6
        if y1 < height + 80:
            x1 = 550
            detections.append({
                "bbox": [x1 - 25, y1 - 40, x1 + 25, y1 + 40],
                "confidence": 0.95,
                "class_name": "car"
            })

        # Track 2: Car 2 (Wrong Route - moves UP)
        y2 = 650 - frame_idx * 6
        if y2 > -80:
            x2 = 600
            detections.append({
                "bbox": [x2 - 25, y2 - 40, x2 + 25, y2 + 40],
                "confidence": 0.94,
                "class_name": "car"
            })

        # Track 3: Car 3 (Illegal Parking - enters No Parking zone, parks, leaves)
        x3 = 150
        if frame_idx < 45:
            y3 = 50 + frame_idx * 5
        elif frame_idx < 220:
            y3 = 275
        else:
            y3 = 275 + (frame_idx - 220) * 5
        if y3 < height + 80:
            detections.append({
                "bbox": [x3 - 25, y3 - 40, x3 + 25, y3 + 40],
                "confidence": 0.93,
                "class_name": "car"
            })

        # Track 4: Car 4 (Lane Violation - moves diagonally down, crossing the lane boundary)
        y4 = int(100 + frame_idx * 5.5)
        if y4 < height + 80:
            x4 = int(450 + frame_idx * 3.5)
            detections.append({
                "bbox": [x4 - 25, y4 - 40, x4 + 25, y4 + 40],
                "confidence": 0.92,
                "class_name": "car"
            })

        # Track 5: Motorcycle 1 (Triple Riding)
        y5 = 50 + frame_idx * 5
        if y5 < height + 50:
            x5 = 720
            # Motorcycle
            detections.append({
                "bbox": [x5 - 10, y5 - 25, x5 + 10, y5 + 25],
                "confidence": 0.89,
                "class_name": "motorcycle"
            })
            # 3 riders (persons) overlapping the bike
            detections.append({
                "bbox": [x5 - 8, y5 - 13, x5 + 8, y5 - 3],
                "confidence": 0.85,
                "class_name": "person"
            })
            detections.append({
                "bbox": [x5 - 8, y5 - 5, x5 + 8, y5 + 5],
                "confidence": 0.83,
                "class_name": "person"
            })
            detections.append({
                "bbox": [x5 - 8, y5 + 3, x5 + 8, y5 + 13],
                "confidence": 0.81,
                "class_name": "person"
            })
            # To avoid helmetless violation, we simulate helmets for them
            detections.append({
                "bbox": [x5 - 5, y5 - 17, x5 + 5, y5 - 10],
                "confidence": 0.88,
                "class_name": "helmet"
            })
            detections.append({
                "bbox": [x5 - 5, y5 - 9, x5 + 5, y5 - 2],
                "confidence": 0.87,
                "class_name": "helmet"
            })
            detections.append({
                "bbox": [x5 - 5, y5 - 1, x5 + 5, y5 + 6],
                "confidence": 0.86,
                "class_name": "helmet"
            })

        # Track 6: Motorcycle 2 (Helmetless Riding)
        y6 = int(120 + frame_idx * 5.2)
        if y6 < height + 50:
            x6 = 820
            # Motorcycle
            detections.append({
                "bbox": [x6 - 10, y6 - 25, x6 + 10, y6 + 25],
                "confidence": 0.88,
                "class_name": "motorcycle"
            })
            # 1 rider (person)
            detections.append({
                "bbox": [x6 - 8, y6 - 10, x6 + 8, y6],
                "confidence": 0.84,
                "class_name": "person"
            })
            # No helmet bbox returned! This simulates helmetless riding.

        return detections
