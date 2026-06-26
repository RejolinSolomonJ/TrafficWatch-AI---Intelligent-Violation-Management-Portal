import pytest
import numpy as np
from app.anpr.ocr import LicensePlateOCR

@pytest.fixture
def ocr():
    return LicensePlateOCR()

def test_clean_text(ocr):
    # Test that symbols, whitespace, and lowercase characters are cleaned
    assert ocr._clean_text(" mh-12 de  1432 ") == "MH12DE1432"
    assert ocr._clean_text("\nDL 3C AY 9999\r") == "DL3CAY9999"
    assert ocr._clean_text("KA.51#MB_4567") == "KA51MB4567"
    assert ocr._clean_text(None) == ""

def test_validate_plate(ocr):
    # Test valid layouts matching the regex ^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$
    assert ocr._validate_plate("MH12DE1432") is True
    assert ocr._validate_plate("DL3CAY9999") is True
    assert ocr._validate_plate("KA51MB4567") is True
    assert ocr._validate_plate("HR26C8888") is True  # Single alphabet mid-block (common in some series)
    
    # Test invalid layouts
    assert ocr._validate_plate("ABC1234") is False
    assert ocr._validate_plate("MH123DE1432") is False # Extra number
    assert ocr._validate_plate("MH12DE143") is False   # Missing number
    assert ocr._validate_plate("") is False

def test_extract_plate_simulation_fallback(ocr):
    # Under simulation mode or if Tesseract is missing, extract_plate should return the correct mock plates
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dummy_bbox = [100, 100, 200, 200]
    
    assert ocr.extract_plate(dummy_frame, dummy_bbox, track_id=1) == "MH12DE1432"
    assert ocr.extract_plate(dummy_frame, dummy_bbox, track_id=2) == "DL3CAY9999"
    assert ocr.extract_plate(dummy_frame, dummy_bbox, track_id=3) == "KA51MB4567"
    assert ocr.extract_plate(dummy_frame, dummy_bbox, track_id=99) == "MH12XX9999"  # Default generic fallback
