"""
emergency_vehicle_detection.py

Module to detect emergency vehicles and assign priority signal handling.
Uses secondary OpenCV color heuristics to fix YOLO misclassifications.
"""
import cv2
import numpy as np
import os
import time
import pandas as pd

def detect_emergency_vehicles(frame, detections, frame_width):
    """
    Detects emergency vehicles (ambulance, fire truck).
    Uses OpenCV to analyze cropped regions of cars/trucks/buses for specific color patterns.
    Updates detection classes in-place.
    Returns:
    - emergency_detected (bool)
    - emergency_lanes (list of int)
    - emergency_types (list of string)
    """
    emergency_detected = False
    emergency_lanes = []
    emergency_types = set()
    
    lane_width = frame_width // 4
    h_frame, w_frame = frame.shape[:2]
    frame_area = h_frame * w_frame
    
    for det in detections:
        class_name = det["class_name"].lower()
        x1, y1, x2, y2 = det["bbox"]
        
        # --- Path 1: YOLO directly classified as emergency vehicle (custom/fine-tuned model) ---
        if class_name in ["ambulance", "fire_truck"]:
            # Normalise to uppercase sentinel used by the rest of the pipeline
            det["class_name"] = class_name.upper().replace(" ", "_")
        else:
            # --- Path 2: Color heuristics on generic car/bus/truck detections ---
            check_ambulance = class_name in ["car", "bus", "truck"]
            check_firetruck = class_name in ["car", "truck"]
            
            if check_ambulance or check_firetruck:
                cx1, cy1 = max(0, x1), max(0, y1)
                cx2, cy2 = min(w_frame, x2), min(h_frame, y2)
                
                box_area = (cx2 - cx1) * (cy2 - cy1)
                
                if cx2 > cx1 and cy2 > cy1:
                    roi = frame[cy1:cy2, cx1:cx2]
                    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                    
                    # White color range
                    lower_white = np.array([0, 0, 150])
                    upper_white = np.array([180, 50, 255])
                    
                    # Red color range (two parts due to hue wrap-around)
                    lower_red1 = np.array([0, 100, 100])
                    upper_red1 = np.array([10, 255, 255])
                    lower_red2 = np.array([160, 100, 100])
                    upper_red2 = np.array([180, 255, 255])
                    
                    white_mask = cv2.inRange(hsv, lower_white, upper_white)
                    red_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
                    red_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
                    red_mask = cv2.bitwise_or(red_mask1, red_mask2)
                    
                    total_pixels = roi.shape[0] * roi.shape[1]
                    if total_pixels > 0:
                        white_ratio = cv2.countNonZero(white_mask) / total_pixels
                        red_ratio = cv2.countNonZero(red_mask) / total_pixels
                        
                        # 1. Identify Ambulance: white body with distinct red patches
                        #    Lowered red_ratio to 0.02 to catch ambulances with thin strips/logos.
                        if check_ambulance and white_ratio > 0.35 and red_ratio > 0.02:
                            det["class_name"] = "AMBULANCE"
                            
                        # 2. Identify Fire Truck: predominantly red
                        #    Requirement adjusted to 0.30 to catch trucks in complex lighting.
                        elif check_firetruck and red_ratio > 0.30 and box_area > (frame_area * 0.002):
                            det["class_name"] = "FIRE_TRUCK"
        
        # Update flags if emergency vehicle confirmed (either path)
        updated_class = det["class_name"]
        if updated_class in ["AMBULANCE", "FIRE_TRUCK"]:
            emergency_detected = True
            emergency_types.add(updated_class)
            
            center_x = (x1 + x2) // 2
            lane_num = min(max((center_x // lane_width) + 1, 1), 4)
            if lane_num not in emergency_lanes:
                emergency_lanes.append(lane_num)
                
    return emergency_detected, emergency_lanes, list(emergency_types)

def log_emergency_event(event_count, filepath="data/emergency_events.csv"):
    """
    Logs generic priority override events to history backend natively.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    file_exists = os.path.isfile(filepath)
    
    new_row = pd.DataFrame([{
        "timestamp": timestamp,
        "emergency_count": event_count
    }])
    
    new_row.to_csv(filepath, mode='a', header=not file_exists, index=False)
