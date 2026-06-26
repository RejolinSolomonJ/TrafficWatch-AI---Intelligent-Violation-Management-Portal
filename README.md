# Intelligent Multi-Violation Traffic Monitoring and Notification System

A Python-based Computer Vision pipeline that analyzes CCTV feeds or video uploads to identify traffic violations, localize and read license plates (ANPR), and dispatch automated owner notifications.

---

## 1. System Architecture

The application is structured into modular, independently importable packages:

```mermaid
graph TD
    A[Video / Camera Feed] --> B[Module 1: Detection & Tracking]
    B -->|YOLOv8 & DeepSORT| C[Module 2: Violation Classifier]
    C -->|Helmetless / Triple Ride / Wrong Route / Lane Cross / Illegal Park| D[Module 3: ANPR OCR]
    D -->|Tesseract / Clean / Regex| E[Module 4: Notification & DB Logs]
    E -->|SQLite / Mock Alerts| F[FastAPI Web Server]
    F -->|MJPEG Live Stream| G[Web Dashboard]
```

- **Module 1 — Detection & Tracking (`app/detection/` & `app/tracking/`)**: Runs YOLOv8 inference to detect vehicles (cars, buses, trucks, motorcycles), persons, helmets, and license plates. Feeds bounding boxes to DeepSORT to persist unique IDs across frames.
- **Module 2 — Violation Detection (`app/violations/`)**: A rule-based engine mapping coordinates to check for:
  - *Helmetless Riding*: Person riding a motorcycle without a helmet.
  - *Triple Riding*: 3+ person tracks associated with one two-wheeler.
  - *Wrong-Route Driving*: Displacement vector going opposite to the allowed flow.
  - *Lane Violation*: Centroid crossing a configured boundary polygon.
  - *Illegal Parking*: Vehicle staying stationary in a no-parking polygon exceeding a dwell-time threshold.
- **Module 3 — ANPR (`app/anpr/`)**: Localizes license plate crops, applies OpenCV preprocessing (grayscale, noise reduction, thresholding), runs Tesseract OCR, and validates/cleans text using Regex.
- **Module 4 — Backend, Dashboard & Notifications (`app/api/` & `app/notifications/`)**:
  - Persists violations and pre-seeded vehicle owners inside a SQLite database.
  - Streams the video feed via MJPEG and displays live statistics/charts on a premium dark-themed HTML/JS web dashboard.
  - Dispatches mock owner alerts (SMS/WhatsApp) and authority control room notifications via concurrent threads.

---

## 2. Requirements & Setup

### Prerequisites
- **Python 3.10+**
- **Tesseract OCR Engine** (Optional, but required for real ANPR OCR)
  - *Windows*: Download installer from UB Mannheim. Set path in `config.yaml` (`anpr.tesseract_path`).
  - *Linux/Docker*: Installed automatically in the Docker container.

### Local Installation
1. **Clone or navigate** to the workspace folder:
   ```bash
   cd "c:\Users\Rejolin Solomon J\Downloads\Traffic detection"
   ```
2. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   ```
3. **Activate the virtual environment**:
   - *Windows (PowerShell)*: `.venv\Scripts\Activate.ps1`
   - *Linux/macOS*: `source .venv/bin/activate`
4. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 3. How to Run the Application

The pipeline includes a **Simulated Mode** (enabled by default in `config.yaml` as `detector.use_simulation: true`) that generates deterministic traffic coordinates matching our programmatically generated `sample.mp4` video. This allows you to test the complete, end-to-end system without requiring GPU acceleration or weight file downloads.

### Step 1: Generate the Sample Video
Generate a synthetic traffic video showing vehicles, bikes, and pedestrians executing normal and violation maneuvers:
```bash
python generate_sample.py
```
This writes `sample.mp4` in the project root.

### Step 2: Run the Offline Pipeline Demo
Run the pipeline in Simulated mode or Real mode to process the video, write snapshots, log items to SQLite, and output a summary:
- **Simulated Mode** (runs on any CPU instantly):
  ```bash
  python demo.py --mode simulated
  ```
- **Real Mode** (downloads YOLO weights and runs inference):
  ```bash
  python demo.py --mode real
  ```

### Step 3: Run the FastAPI Web Dashboard
Start the local server to launch the live streaming operator console:
```bash
python -m app.main
```
Open your browser and navigate to: **`http://localhost:8000`**

On the dashboard, you will find:
- A live video feed streaming coordinates and overlays.
- Real-time animated counters for total violations, active tracks, and FPS.
- Scrollable sidebars with recent alerts that open evidence cards when clicked.
- Chart.js dashboards highlighting violation breakdowns.
- Log search table to filter historical data by plate number or violation type.

---

## 4. Running Tests
Run the automated unit tests to verify the violation rules and ANPR text cleaning logic:
```bash
pytest tests/
```

---

## 5. Docker Containerization
Deploy the application inside Docker containers (API + Dashboard + database) using Docker Compose. The environment installs Tesseract OCR natively inside the container.

1. **Build and start the container**:
   ```bash
   docker-compose up --build
   ```
2. **Access the dashboard**: `http://localhost:8000`
3. **Persisted files**: The database `traffic_violations.db`, log alerts `notification_alerts.log`, and evidence pictures `app/api/static/snapshots/` are mounted dynamically and will persist in your local root folder.

---

## 6. Testing Against Public Datasets
To test the pipeline on real-world traffic patterns, download these datasets:
- [Road Vehicle Images Dataset (Kaggle)](https://www.kaggle.com/datasets/ashfakyeafi/road-vehicle-images-dataset) - Useful for verifying static vehicle/plate OCR extraction.
- [Traffic-Net Dataset (Kaggle)](https://www.kaggle.com/datasets/umairshahpirzada/traffic-net) - Contains various road conditions (accidents, congestion, normal) to test classifier thresholds.

Update `config.yaml` to point `video.source` to your downloaded media path:
```yaml
video:
  source: "path/to/downloaded/video.mp4"
detector:
  use_simulation: false
```
