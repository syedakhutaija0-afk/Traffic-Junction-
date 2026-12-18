"""
pollution_estimator.py

Purpose: Estimate traffic pollution based on detected vehicle types and log history.
"""
import os
import time
import pandas as pd

EMISSION_FACTORS = {
    "motorcycle": 1,
    "car": 2,
    "auto": 2,
    "bus": 5,
    "truck": 6
}

def estimate_pollution(detections):
    """
    Calculate pollution load based on vehicle detections and emission factors.
    Returns:
        pollution_load (int)
        status (str): "LOW", "MODERATE", "HIGH"
        color (tuple): BGR color (Green, Yellow, Red)
    """
    pollution_load = 0
    for det in detections:
        class_name = det.get("class_name", "").lower()
        if class_name in EMISSION_FACTORS:
            pollution_load += EMISSION_FACTORS[class_name]
            
    if pollution_load < 20:
        return pollution_load, "LOW", (0, 255, 0) # Green
    elif pollution_load <= 50:
        return pollution_load, "MODERATE", (0, 255, 255) # Yellow
    else:
        return pollution_load, "HIGH", (0, 0, 255) # Red

def log_pollution_data(vehicle_count, pollution_level, filepath="data/pollution_history.csv"):
    """
    Logs pollution metrics to a CSV file.
    Creates the directory and file with headers if it does not exist.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    file_exists = os.path.isfile(filepath)
    
    new_row = pd.DataFrame([{
        "timestamp": timestamp,
        "vehicle_count": vehicle_count,
        "pollution_level": pollution_level
    }])
    
    new_row.to_csv(filepath, mode='a', header=not file_exists, index=False)
