"""
traffic_history_logger.py

Purpose: Systematically record traffic load arrays natively to data/traffic_load_history.csv.
"""
import os
import time
import pandas as pd

def log_traffic_data(lane_loads, total_load, filepath="data/traffic_load_history.csv"):
    """
    Logs comprehensive traffic metrics to a CSV file.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    file_exists = os.path.isfile(filepath)
    
    # Ensure correct headers and ordering matches requirement specifications
    new_row = pd.DataFrame([{
        "timestamp": timestamp,
        "l1_load": lane_loads.get(1, 0),
        "l2_load": lane_loads.get(2, 0),
        "l3_load": lane_loads.get(3, 0),
        "l4_load": lane_loads.get(4, 0),
        "total_load": total_load
    }])
    
    new_row.to_csv(filepath, mode='a', header=not file_exists, index=False)
