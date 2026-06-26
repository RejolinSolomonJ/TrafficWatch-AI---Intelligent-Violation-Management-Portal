import pytest
import time
from app.violations.classifier import ViolationClassifier

@pytest.fixture
def classifier():
    # Return classifier with standard config defaults
    return ViolationClassifier()

def test_lane_violation(classifier):
    # The default lane polygon is [[400, 450], [880, 450], [900, 480], [380, 480]]
    # Centroid (600, 460) is INSIDE the lane polygon
    tracks = [
        {"track_id": 1, "bbox": [580, 440, 620, 480], "class_name": "car", "confidence": 0.9}
    ]
    violations = classifier.process_tracks(tracks, frame_idx=1)
    
    assert len(violations) == 1
    assert violations[0]["violation_type"] == "lane_violation"
    assert violations[0]["track_id"] == 1

def test_wrong_route(classifier):
    # Allowed direction is 'down' (increasing Y).
    # We simulate a vehicle moving UP (decreasing Y, from 400 to 200) over 15 frames.
    track_id = 2
    violations = []
    
    for f in range(15):
        y = 400 - f * 15  # Decreasing Y, which is wrong direction
        tracks = [
            {"track_id": track_id, "bbox": [500, y - 20, 540, y + 20], "class_name": "car", "confidence": 0.95}
        ]
        # Frame index increments
        violations = classifier.process_tracks(tracks, frame_idx=f + 1)
        
    # The 15th frame should trigger the wrong route violation
    assert len(violations) == 1
    assert violations[0]["violation_type"] == "wrong_route"
    assert violations[0]["track_id"] == track_id

def test_illegal_parking(classifier):
    # The no parking polygon is [[50, 200], [350, 200], [300, 400], [20, 400]]
    # Position: (150, 300) is inside the polygon.
    # Dwell time default is 5 seconds.
    track_id = 3
    
    # 1. First frame - enters zone
    t0 = time.time()
    tracks = [
        {"track_id": track_id, "bbox": [130, 280, 170, 320], "class_name": "car", "confidence": 0.9}
    ]
    violations = classifier.process_tracks(tracks, frame_idx=1, current_time=t0)
    assert len(violations) == 0
    
    # 2. Simulate frames over the next 3 seconds (under threshold of 5s)
    # Vehicle stays stationary, time moves forward by 0.2s per frame
    for f in range(2, 10):
        violations = classifier.process_tracks(tracks, frame_idx=f, current_time=t0 + f * 0.2)
    assert len(violations) == 0
    
    # 3. Simulate frames up to 7 seconds (above threshold of 5s)
    # Accumulate violations since they trigger only once
    all_violations = []
    for f in range(10, 25):
        v = classifier.process_tracks(tracks, frame_idx=f, current_time=t0 + f * 0.3)
        all_violations.extend(v)
        
    assert len(all_violations) == 1
    assert all_violations[0]["violation_type"] == "illegal_parking"
    assert all_violations[0]["track_id"] == track_id

def test_triple_riding(classifier):
    # Motorcycle (track 5) overlapping with 3 persons
    # Motorcycle bbox: [700, 100, 740, 150]
    tracks = [
        {"track_id": 5, "bbox": [700, 100, 740, 150], "class_name": "motorcycle", "confidence": 0.9},
        {"track_id": 51, "bbox": [710, 105, 725, 120], "class_name": "person", "confidence": 0.8},
        {"track_id": 52, "bbox": [710, 115, 725, 130], "class_name": "person", "confidence": 0.8},
        {"track_id": 53, "bbox": [710, 125, 725, 140], "class_name": "person", "confidence": 0.8}
    ]
    violations = classifier.process_tracks(tracks, frame_idx=1)
    
    triple_riding_violations = [v for v in violations if v["violation_type"] == "triple_riding"]
    assert len(triple_riding_violations) == 1
    assert triple_riding_violations[0]["track_id"] == 5

def test_helmetless_riding(classifier):
    # Motorcycle with 1 rider (person) and NO helmet
    tracks = [
        {"track_id": 6, "bbox": [800, 100, 840, 150], "class_name": "motorcycle", "confidence": 0.9},
        {"track_id": 61, "bbox": [810, 105, 830, 125], "class_name": "person", "confidence": 0.8}
    ]
    violations = classifier.process_tracks(tracks, frame_idx=1)
    
    assert len(violations) == 1
    assert violations[0]["violation_type"] == "helmetless_riding"
    assert violations[0]["track_id"] == 6

def test_rider_with_helmet(classifier):
    # Motorcycle with 1 rider (person) AND helmet overlapping head region
    # Person height is 20 (y from 105 to 125). Head region is top 35% (y from 105 to 112).
    # Helmet bbox overlaps top head region
    tracks = [
        {"track_id": 6, "bbox": [800, 100, 840, 150], "class_name": "motorcycle", "confidence": 0.9},
        {"track_id": 61, "bbox": [810, 105, 830, 125], "class_name": "person", "confidence": 0.8},
        {"track_id": 62, "bbox": [812, 103, 828, 112], "class_name": "helmet", "confidence": 0.8}
    ]
    violations = classifier.process_tracks(tracks, frame_idx=1)
    
    # Helmet is detected, so helmetless riding should NOT trigger
    helmetless_violations = [v for v in violations if v["violation_type"] == "helmetless_riding"]
    assert len(helmetless_violations) == 0
