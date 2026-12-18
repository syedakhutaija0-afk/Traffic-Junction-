"""
simulation.py

Purpose: Simulate the traffic junction environment. Reads the video, processes each frame,
runs the optimization pipeline, and visually displays the output including advanced AI telemetry.
"""
import cv2
import numpy as np
from src.vehicle_detection import load_model, detect_vehicles
from src.lane_counter import get_vehicles_per_lane
from src.traffic_load_calculator import calculate_lane_loads, reset_ema
from src.signal_optimizer import optimize_signals
from src.emergency_vehicle_detection import detect_emergency_vehicles, log_emergency_event
from src.accident_detection import detect_accidents
from src.wrong_lane_detection import WrongLaneDetector
from src.pollution_estimator import estimate_pollution, log_pollution_data
from src.fog_detection import detect_fog, log_fog_event
from src.traffic_history_logger import log_traffic_data
from src.pedestrian_detection import PedestrianTracker, log_pedestrian_event
import time

def run_simulation(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video '{video_path}'")
        return

    print("Loading YOLO model...")
    model = load_model()

    # Reset EMA smoothing state for a clean start on each new video
    reset_ema()
    
    # Initialize trackers
    wrong_lane_detector = WrongLaneDetector()
    print("Simulation starting. Press 'q' to stop.")
    
    last_log_time = time.time()
    last_history_log_time = time.time()
    pedestrian_tracker = PedestrianTracker()
    em_deploy_timer = 0.0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Video stream ended.")
            break
            
        height, width, _ = frame.shape
        lane_width = width // 4
        current_time = time.time()
        
        # 1. Unified Detection (Single model.track call for tracking stability)
        # 0:person, 2:car, 3:motorcycle, 5:bus, 7:truck
        results = model.track(frame, persist=True, classes=[0, 2, 3, 5, 7], conf=0.25, verbose=False)
        
        # 2. Extract Detections for Vehicles and Emergency logic
        detections = detect_vehicles(frame, model, results=results)
        
        # 3. Advanced AI Triggers
        em_detected, em_lanes, em_types = detect_emergency_vehicles(frame, detections, width)
        
        if em_detected and (current_time - em_deploy_timer > 5.0):
            log_emergency_event(len(em_types))
            em_deploy_timer = current_time
            
        acc_detected, acc_locations = detect_accidents(detections)
        wl_detected, wl_track_ids = wrong_lane_detector.detect(detections, width)
        
        # 3. Assign vehicles to lanes
        lanes_vehicles = get_vehicles_per_lane(detections, width)
        
        # 4. Compute structural traffic loads
        lane_loads = calculate_lane_loads(lanes_vehicles)
        
        # 5. Pollution Estimation
        pollution_load, pollution_status, pollution_color = estimate_pollution(detections)
        
        # Fog Detection
        fog_detected, vis_score = detect_fog(frame)
        
        # Log data every 3 seconds
        if current_time - last_log_time >= 3.0:
            log_pollution_data(len(detections), pollution_status)
            log_fog_event(vis_score, fog_detected)
            last_log_time = current_time
            
        # Traffic History Comprehensive Logging every 5 seconds
        if current_time - last_history_log_time >= 5.0:
            total_load = sum(lane_loads.values())
            
            log_traffic_data(lane_loads, total_load)
            last_history_log_time = current_time
            
        # 6. Optimize signals (hoisted to evaluate state)
        signal_times = optimize_signals(lane_loads, pollution_level=pollution_status, fog_detected=fog_detected, em_lanes=em_lanes)
        
        signal_state = "RED"
        if any(time > 0.0 for time in signal_times.values()):
            signal_state = "GREEN"
            
        # 7. Dynamic Pedestrian Monitoring (Road Polygon)
        # Define a polygon for the lower half of the frame where vehicles move
        road_polygon = np.array([[0, height//2], [width, height//2], [width, height], [0, height]], np.int32)
        
        pedestrian_risk_alert, p_count, pedestrian_on_road = pedestrian_tracker.detect(frame, model, road_polygon, signal_state, results=results)
        
        # Log asynchronously only when active flags trip
        if pedestrian_risk_alert or pedestrian_on_road:
            log_pedestrian_event(p_count, pedestrian_risk_alert)
        
        # -------------- VISUALIZATION -------------- 
        
        # Draw lane dividers
        for i in range(1, 4):
            x_line = i * lane_width
            cv2.line(frame, (x_line, 0), (x_line, height), (255, 255, 255), 2)
            
        # Draw vehicle bounding boxes
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            class_name = det["class_name"]
            track_id = det.get("track_id", "?")
            trajectory = det.get("trajectory", [])
            
            # Smooth trailing line path for visualization
            if len(trajectory) > 1:
                pts = np.array(trajectory, np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], isClosed=False, color=(255, 255, 0), thickness=2)
            
            # Highlight special cases & Append Identity tracking!
            if class_name == "AMBULANCE":
                color = (255, 0, 0) # Blue (BGR)
                thickness = 3
                label_text = f"AMBULANCE ID:{track_id}"
            elif class_name == "FIRE_TRUCK":
                color = (0, 0, 255) # Red (BGR)
                thickness = 3
                label_text = f"FIRE TRUCK ID:{track_id}"
            else:
                color = (0, 255, 0) # Green 
                thickness = 2
                label_text = f"{class_name.capitalize()} ID:{track_id} {det['conf']:.2f}"
                
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(frame, label_text, (x1, max(y1 - 5, 0)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness=1 if thickness==2 else 2)

            # Draw explicit isolated visualizer on wrong path
            if track_id in wl_track_ids:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.circle(frame, (cx, cy), 25, (255, 0, 255), 3) # Magenta
                cv2.putText(frame, "WRONG WAY", (cx - 40, cy - 35), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

        # Draw Accident Indicators
        for (cx, cy) in acc_locations:
            cv2.circle(frame, (cx, cy), 35, (0, 165, 255), 3) # Orange
            cv2.putText(frame, "CRASH", (cx - 30, cy - 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            
        # UI Overlay - Top Dashboard (taller bar so 3 rows fit cleanly)
        cv2.rectangle(frame, (0, 0), (width, 95), (0, 0, 0), -1)
        
        for lane_id in range(1, 5):
            x_pos = (lane_id - 1) * lane_width + 8
            load = lane_loads.get(lane_id, 0.0)
            green_time = signal_times.get(lane_id, 0.0)

            # Raw vehicle count for this lane (instant, non-smoothed)
            raw_count = len(lanes_vehicles.get(lane_id, []))

            # Row 1: Lane label + load value
            load_display = round(load, 1)
            cv2.putText(frame, f"L{lane_id} Load:{load_display}",
                        (x_pos, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)

            # Row 2: Vehicles count + mini bar
            bar_len = min(raw_count, 10)
            bar_str = chr(0x25A0) * bar_len + chr(0x25A1) * (10 - bar_len)  # filled/empty squares
            cv2.putText(frame, f"Veh:{raw_count}",
                        (x_pos, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 0), 2)

            # Row 3: Signal time or PRIORITY override
            if em_detected and lane_id in em_lanes:
                cv2.putText(frame, "!! PRIORITY !!", (x_pos, 78),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 50, 255), 2)
            else:
                cv2.putText(frame, f"Green:{green_time}s", (x_pos, 78),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        # Print Trigger alerts below the dashboard
        y_alert = 120
        
        cv2.putText(frame, f"Estimated Pollution Level: {pollution_status}", (20, y_alert), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, pollution_color, 2)
        y_alert += 35
        
        if fog_detected:
            cv2.putText(frame, "WARNING: LOW VISIBILITY - FOG MODE ACTIVE", (20, y_alert), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            y_alert += 35
            
        if pedestrian_risk_alert:
            cv2.putText(frame, "WARNING: PEDESTRIAN CROSSING DURING GREEN SIGNAL", (20, y_alert), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            y_alert += 35
            
        # Priority explicit labels and colors
        if em_detected:
            cv2.putText(frame, "EMERGENCY VEHICLE DETECTED - PRIORITY SIGNAL ACTIVATED", (20, y_alert), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            y_alert += 35
            
        if acc_detected:
            cv2.putText(frame, "WARNING: Possible Accident Detected", (20, y_alert), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            y_alert += 35
        if wl_detected:
            cv2.putText(frame, "WARNING: Wrong Lane Vehicle Detected", (20, y_alert), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

        # Render display
        cv2.imshow("Smart Adaptive Junction Optimization", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Simulation terminated by user.")
            break
            
    cap.release()
    cv2.destroyAllWindows()
