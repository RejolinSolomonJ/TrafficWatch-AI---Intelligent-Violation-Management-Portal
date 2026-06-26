from deep_sort_realtime.deepsort_tracker import DeepSort
from app.config import GLOBAL_CONFIG

class TrafficTracker:
    def __init__(self):
        self.tracker = None
        print("TrafficTracker initialized. Mode will be determined dynamically per frame.")

    def update(self, detections, frame):
        """
        Updates the tracker with current frame detections.
        Returns:
            list of dict: [{"track_id": int, "bbox": [x1, y1, x2, y2], "class_name": str, "confidence": float}]
        """
        import os
        current_source = GLOBAL_CONFIG["video"]["source"]
        is_sample = "sample.mp4" in os.path.basename(current_source).lower()
        use_sim = GLOBAL_CONFIG["detector"]["use_simulation"] and is_sample

        if use_sim:
            return self._get_simulated_tracks(detections)
        else:
            if self.tracker is None:
                from deep_sort_realtime.deepsort_tracker import DeepSort
                self.tracker = DeepSort(
                    max_age=GLOBAL_CONFIG["tracker"]["max_age"],
                    n_init=GLOBAL_CONFIG["tracker"]["n_init"],
                    max_cosine_distance=GLOBAL_CONFIG["tracker"]["max_cosine_distance"],
                    nn_budget=GLOBAL_CONFIG["tracker"]["nn_budget"],
                    embedder="mobilenet"
                )
                print("DeepSORT Tracker initialized dynamically with embedder='mobilenet'.")
            return self._get_real_tracks(detections, frame)

    def _get_real_tracks(self, detections, frame):
        # Format detections for DeepSORT: [ [left, top, w, h], confidence, class_name ]
        formatted_detections = []
        for det in detections:
            bbox = det["bbox"]
            left = bbox[0]
            top = bbox[1]
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            formatted_detections.append(([left, top, width, height], det["confidence"], det["class_name"]))
            
        tracks = self.tracker.update_tracks(formatted_detections, frame=frame)
        
        active_tracks = []
        for track in tracks:
            if not track.is_confirmed() or track.time_since_update > 1:
                continue
                
            # Get track details
            track_id = int(track.track_id)
            ltrb = track.to_ltrb() # Left, Top, Right, Bottom
            bbox = [int(ltrb[0]), int(ltrb[1]), int(ltrb[2]), int(ltrb[3])]
            class_name = track.det_class
            confidence = track.det_conf if track.det_conf is not None else 1.0
            
            active_tracks.append({
                "track_id": track_id,
                "bbox": bbox,
                "class_name": class_name,
                "confidence": confidence
            })
            
        return active_tracks

    def _get_simulated_tracks(self, detections):
        """
        In simulated mode, we assign predictable, persistent track IDs based on positions and classes.
        """
        active_tracks = []
        for idx, det in enumerate(detections):
            bbox = det["bbox"]
            class_name = det["class_name"]
            
            # Use bbox center x to determine track ID mapping
            cx = (bbox[0] + bbox[2]) // 2
            
            track_id = -1
            if class_name == "car":
                if abs(cx - 550) < 50:
                    track_id = 1
                elif abs(cx - 600) < 50:
                    track_id = 2
                elif abs(cx - 150) < 50:
                    track_id = 3
                elif abs(cx - 450) < 400: # Lane crosser moves dynamically
                    track_id = 4
            elif class_name == "motorcycle":
                if abs(cx - 720) < 20:
                    track_id = 5
                elif abs(cx - 820) < 20:
                    track_id = 6
            elif class_name == "person":
                if abs(cx - 720) < 20: # Person on Motorcycle 1
                    # Assign sub-IDs for the three riders based on y level relative order
                    y_mid = (bbox[1] + bbox[3]) // 2
                    # Dynamic mapping based on coordinate details
                    track_id = 50 + (1 if y_mid < bbox[1] + 15 else (2 if y_mid < bbox[1] + 30 else 3))
                elif abs(cx - 820) < 20: # Person on Motorcycle 2
                    track_id = 61
            elif class_name == "helmet":
                # Helmets on Motorcycle 1
                track_id = 50 + idx # Simple offset
                
            if track_id == -1:
                track_id = 100 + idx
                
            active_tracks.append({
                "track_id": track_id,
                "bbox": bbox,
                "class_name": class_name,
                "confidence": det["confidence"]
            })
        return active_tracks
