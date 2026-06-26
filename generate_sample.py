import cv2
import numpy as np

def create_sample_video(filename="sample.mp4", width=1280, height=720, fps=30, duration_sec=10):
    total_frames = fps * duration_sec
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))

    # Define zones for drawing
    # Lane violation zone: Green dashed boundary
    lane_poly = np.array([[400, 450], [880, 450], [900, 480], [380, 480]], np.int32)
    # No parking zone: Red shaded boundary
    no_parking_poly = np.array([[50, 200], [350, 200], [300, 400], [20, 400]], np.int32)

    for frame_idx in range(total_frames):
        # 1. Draw Background (Road & Sidewalks)
        # Sidewalks: Dark green / dark gray
        frame = np.ones((height, width, 3), dtype=np.uint8) * 40 # Dark base
        # Road: Dark grey asphalt
        cv2.rectangle(frame, (400, 0), (900, height), (70, 70, 70), -1)
        # Sidewalk borders
        cv2.line(frame, (400, 0), (400, height), (150, 150, 150), 3)
        cv2.line(frame, (900, 0), (900, height), (150, 150, 150), 3)
        # Lane divider (dashed yellow)
        for y in range(0, height, 40):
            if (y // 40) % 2 == 0:
                cv2.line(frame, (650, y), (650, y + 20), (0, 200, 220), 2)

        # 2. Draw Zones with Alpha Blending
        overlay = frame.copy()
        # No Parking Zone (Red Overlay)
        cv2.fillPoly(overlay, [no_parking_poly], (50, 50, 200))
        cv2.polylines(overlay, [no_parking_poly], True, (0, 0, 255), 2)
        # Lane boundary (Yellow Overlay)
        cv2.fillPoly(overlay, [lane_poly], (50, 200, 50))
        cv2.polylines(overlay, [lane_poly], True, (0, 255, 0), 2)
        # Apply alpha blending
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

        # Draw labels for the zones
        cv2.putText(frame, "NO PARKING ZONE (5s limit)", (30, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, "RESTRICTED LANE BOUNDARY", (380, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

        # 3. Draw Vehicles & Violations based on frame index
        # Track 1: Car 1 (Normal flow, moves down, license plate: MH12DE1432)
        # Speed: 5 pixels/frame. Starts at y=50, reaches 50 + 300*5 = 1550 (leaves early)
        y1 = 50 + frame_idx * 6
        if y1 < height + 80:
            x1 = 550
            # Draw car body (blue)
            cv2.rectangle(frame, (x1 - 25, y1 - 40), (x1 + 25, y1 + 40), (220, 100, 50), -1)
            # Windshields
            cv2.rectangle(frame, (x1 - 20, y1 + 15), (x1 + 20, y1 + 25), (255, 255, 255), -1)
            cv2.rectangle(frame, (x1 - 20, y1 - 25), (x1 + 20, y1 - 15), (100, 100, 100), -1)
            # License Plate
            cv2.rectangle(frame, (x1 - 18, y1 + 32), (x1 + 18, y1 + 38), (255, 255, 255), -1)
            cv2.putText(frame, "MH12DE1432", (x1 - 15, y1 + 37), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 0, 0), 1, cv2.LINE_AA)

        # Track 2: Car 2 (Wrong Route - moves UP, license plate: DL3CAY9999)
        # Starts at y = 650, moves up at 6 pixels/frame
        y2 = 650 - frame_idx * 6
        if y2 > -80:
            x2 = 600  # Stays in left side but moves UP! (Wrong Route)
            # Draw car body (red)
            cv2.rectangle(frame, (x2 - 25, y2 - 40), (x2 + 25, y2 + 40), (50, 50, 220), -1)
            # Windshields
            cv2.rectangle(frame, (x2 - 20, y2 - 25), (x2 + 20, y2 - 15), (255, 255, 255), -1)
            cv2.rectangle(frame, (x2 - 20, y2 + 15), (x2 + 20, y2 + 25), (100, 100, 100), -1)
            # License Plate
            cv2.rectangle(frame, (x2 - 18, y2 - 38), (x2 + 18, y2 - 32), (255, 255, 255), -1)
            cv2.putText(frame, "DL3CAY9999", (x2 - 15, y2 - 33), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 0, 0), 1, cv2.LINE_AA)

        # Track 3: Car 3 (Illegal Parking - enters No Parking zone, parks, and leaves)
        # Frame 0 to 45: Moves from (150, 50) to (150, 280)
        # Frame 45 to 220: Stationary at (150, 280) (approx 5.8 seconds, triggers dwell time limit of 5s)
        # Frame 220 to 300: Moves from (150, 280) to (150, 680)
        x3 = 150
        if frame_idx < 45:
            y3 = 50 + frame_idx * 5
        elif frame_idx < 220:
            y3 = 275
        else:
            y3 = 275 + (frame_idx - 220) * 5
        if y3 < height + 80:
            # Draw car body (grey)
            cv2.rectangle(frame, (x3 - 25, y3 - 40), (x3 + 25, y3 + 40), (120, 120, 120), -1)
            cv2.rectangle(frame, (x3 - 20, y3 + 15), (x3 + 20, y3 + 25), (255, 255, 255), -1)
            # License Plate
            cv2.rectangle(frame, (x3 - 18, y3 + 32), (x3 + 18, y3 + 38), (255, 255, 255), -1)
            cv2.putText(frame, "KA51MB4567", (x3 - 15, y3 + 37), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 0, 0), 1, cv2.LINE_AA)
            if 45 <= frame_idx < 220:
                # Flash warning text on vehicle
                elapsed_parked = (frame_idx - 45) / fps
                if elapsed_parked > 5.0:
                    cv2.putText(frame, f"PARKED {elapsed_parked:.1f}s (VIOLATION)", (x3 - 60, y3 - 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
                else:
                    cv2.putText(frame, f"Parked {elapsed_parked:.1f}s", (x3 - 40, y3 - 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)

        # Track 4: Car 4 (Lane Violation - moves diagonally down, crossing the lane boundary)
        # Starts at (450, 100), moves to (800, 680)
        # At frame 150 (approx midway), y is around 390. Let's make it cross the lane poly at y=450-480.
        y4 = int(100 + frame_idx * 5.5)
        if y4 < height + 80:
            x4 = int(450 + frame_idx * 3.5)
            # Draw car body (yellow/gold)
            cv2.rectangle(frame, (x4 - 25, y4 - 40), (x4 + 25, y4 + 40), (50, 180, 200), -1)
            # License Plate
            cv2.rectangle(frame, (x4 - 18, y4 + 32), (x4 + 18, y4 + 38), (255, 255, 255), -1)
            cv2.putText(frame, "HR26CL8888", (x4 - 15, y4 + 37), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 0, 0), 1, cv2.LINE_AA)

        # Track 5: Motorcycle 1 (Triple Riding - 3 riders, license plate: UP16TR7777)
        # Starts at y = 50, moves down at 5 pixels/frame
        y5 = 50 + frame_idx * 5
        if y5 < height + 50:
            x5 = 720
            # Draw Motorcycle body (green line/rectangle)
            cv2.rectangle(frame, (x5 - 10, y5 - 25), (x5 + 10, y5 + 25), (50, 200, 50), -1)
            # Wheels
            cv2.circle(frame, (x5, y5 - 20), 6, (0, 0, 0), -1)
            cv2.circle(frame, (x5, y5 + 20), 6, (0, 0, 0), -1)
            # License Plate
            cv2.rectangle(frame, (x5 - 8, y5 + 20), (x5 + 8, y5 + 25), (255, 255, 255), -1)
            cv2.putText(frame, "UP16TR7777", (x5 - 8, y5 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.18, (0, 0, 0), 1, cv2.LINE_AA)
            
            # Draw 3 riders (overlapping small circles)
            cv2.circle(frame, (x5, y5 - 8), 5, (255, 220, 200), -1) # Rider 1
            cv2.circle(frame, (x5, y5), 5, (255, 220, 200), -1)    # Passenger 1
            cv2.circle(frame, (x5, y5 + 8), 5, (255, 220, 200), -1) # Passenger 2

        # Track 6: Motorcycle 2 (Helmetless Riding - 1 rider, no helmet, license plate: GJ01HE1212)
        # Starts at y = 120, moves down at 5.2 pixels/frame
        y6 = int(120 + frame_idx * 5.2)
        if y6 < height + 50:
            x6 = 820
            # Draw Motorcycle body (purple)
            cv2.rectangle(frame, (x6 - 10, y6 - 25), (x6 + 10, y6 + 25), (180, 50, 180), -1)
            cv2.circle(frame, (x6, y6 - 20), 6, (0, 0, 0), -1)
            cv2.circle(frame, (x6, y6 + 20), 6, (0, 0, 0), -1)
            # License Plate
            cv2.rectangle(frame, (x6 - 8, y6 + 20), (x6 + 8, y6 + 25), (255, 255, 255), -1)
            cv2.putText(frame, "GJ01HE1212", (x6 - 8, y6 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.18, (0, 0, 0), 1, cv2.LINE_AA)
            # Draw 1 rider (naked head, skin color, no helmet)
            cv2.circle(frame, (x6, y6 - 5), 6, (180, 200, 255), -1) # Hair/head (blueish/skin)
            cv2.circle(frame, (x6, y6 - 5), 4, (0, 75, 150), -1)    # Hair (dark brown)

        # Draw frame number
        cv2.putText(frame, f"Frame: {frame_idx}/{total_frames} (30 FPS)", (width - 250, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        
        out.write(frame)

    out.release()
    print(f"Successfully generated synthetic video: {filename}")

if __name__ == "__main__":
    create_sample_video()
