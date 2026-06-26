import os
import yaml
from pathlib import Path

# Base Directory of the application
BASE_DIR = Path(__file__).resolve().parent.parent

def load_config():
    config_paths = [
        BASE_DIR / "config.yaml",
        Path("config.yaml"),
        Path("../config.yaml")
    ]
    
    config_data = {}
    for path in config_paths:
        if path.exists():
            try:
                with open(path, "r") as f:
                    config_data = yaml.safe_load(f)
                break
            except Exception as e:
                print(f"Error loading config from {path}: {e}")
                
    # Define defaults if config files are missing or incomplete
    config = {
        "video": {
            "source": config_data.get("video", {}).get("source", "sample.mp4"),
            "width": config_data.get("video", {}).get("width", 1280),
            "height": config_data.get("video", {}).get("height", 720),
            "fps": config_data.get("video", {}).get("fps", 30)
        },
        "detector": {
            "model_path": config_data.get("detector", {}).get("model_path", "yolov8n.pt"),
            "confidence_threshold": config_data.get("detector", {}).get("confidence_threshold", 0.35),
            "device": config_data.get("detector", {}).get("device", "cpu"),
            "use_simulation": config_data.get("detector", {}).get("use_simulation", True)
        },
        "tracker": {
            "max_age": config_data.get("tracker", {}).get("max_age", 30),
            "n_init": config_data.get("tracker", {}).get("n_init", 3),
            "max_cosine_distance": config_data.get("tracker", {}).get("max_cosine_distance", 0.2),
            "nn_budget": config_data.get("tracker", {}).get("nn_budget", 100)
        },
        "anpr": {
            "tesseract_path": config_data.get("anpr", {}).get("tesseract_path", "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"),
            "confidence_threshold": config_data.get("anpr", {}).get("confidence_threshold", 0.40),
            "plate_regex": config_data.get("anpr", {}).get("plate_regex", "^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$")
        },
        "violations": {
            "lane_polygon": config_data.get("violations", {}).get("lane_polygon", [[400, 450], [880, 450], [900, 480], [380, 480]]),
            "no_parking_polygon": config_data.get("violations", {}).get("no_parking_polygon", [[50, 200], [350, 200], [300, 400], [20, 400]]),
            "no_parking_dwell_time": config_data.get("violations", {}).get("no_parking_dwell_time", 5.0),
            "allowed_direction": config_data.get("violations", {}).get("allowed_direction", "down"),
            "direction_min_displacement": config_data.get("violations", {}).get("direction_min_displacement", 30.0),
            "triple_riding_limit": config_data.get("violations", {}).get("triple_riding_limit", 3),
            "helmet_overlap_threshold": config_data.get("violations", {}).get("helmet_overlap_threshold", 0.1)
        },
        "database": {
            "db_path": config_data.get("database", {}).get("db_path", "traffic_violations.db")
        },
        "notifications": {
            "sms_enabled": config_data.get("notifications", {}).get("sms_enabled", True),
            "whatsapp_enabled": config_data.get("notifications", {}).get("whatsapp_enabled", True),
            "log_fallback": config_data.get("notifications", {}).get("log_fallback", True)
        }
    }
    return config

GLOBAL_CONFIG = load_config()

SYSTEM_STATE = {
    "active_tracks": 0,
    "fps": 0.0,
    "latest_frame": None,
    "pending_source_change": None
}
