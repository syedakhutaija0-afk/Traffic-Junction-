"""
fog_detection.py

Purpose: Detect fog and low visibility conditions by analyzing image contrast and edge strength. 
"""
import cv2
import numpy as np
import os
import time
import pandas as pd

def detect_fog(frame, threshold=2000):
    """
    Analyzes a video frame for fog / low visibility.
    Returns:
        fog_detected (bool)
        visibility_score (float)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Calculate image variance (contrast)
    contrast_value = np.var(gray)
    
    # Calculate edge sharpness using Laplacian
    edge_strength = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    visibility_score = contrast_value + edge_strength
    
    fog_detected = bool(visibility_score < threshold)
    
    return fog_detected, float(visibility_score)

def log_fog_event(visibility_score, fog_detected, filepath="data/fog_events.csv"):
    """
    Logs fog events to a CSV file.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    file_exists = os.path.isfile(filepath)
    
    new_row = pd.DataFrame([{
        "timestamp": timestamp,
        "visibility_score": round(visibility_score, 2),
        "fog_detected": fog_detected
    }])
    
    new_row.to_csv(filepath, mode='a', header=not file_exists, index=False)
