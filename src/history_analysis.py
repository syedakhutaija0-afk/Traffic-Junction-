"""
history_analysis.py

Purpose: Provides unified ingestion and statistical logic parsing out asynchronous module logs securely.
"""
import os
import pandas as pd

def read_traffic_data():
    try:
        return pd.read_csv("data/traffic_load_history.csv")
    except Exception:
        return pd.DataFrame()

def read_pollution_data():
    try:
        return pd.read_csv("data/pollution_history.csv")
    except Exception:
        return pd.DataFrame()

def read_pedestrian_data():
    try:
        return pd.read_csv("data/pedestrian_events.csv")
    except Exception:
        return pd.DataFrame()
        
def read_fog_data():
    try:
        return pd.read_csv("data/fog_events.csv")
    except Exception:
        return pd.DataFrame()
        
def read_emergency_data():
    try:
        return pd.read_csv("data/emergency_events.csv")
    except Exception:
        return pd.DataFrame()

def get_summary_metrics():
    """
    Parses current distributed datasets out and synthesizes global peak analytics.
    """
    metrics = {
        "peak_traffic_load": 0,
        "average_pollution_level": "UNKNOWN",
        "emergency_events_count": 0
    }
    
    # Peak traffic
    df_traffic = read_traffic_data()
    if not df_traffic.empty and 'total_load' in df_traffic.columns:
        metrics["peak_traffic_load"] = int(df_traffic['total_load'].max())
        
    # Emergency count
    df_emerg = read_emergency_data()
    if not df_emerg.empty:
        metrics["emergency_events_count"] = len(df_emerg)
        
    # Avg pollution string
    df_poll = read_pollution_data()
    if not df_poll.empty and 'pollution_level' in df_poll.columns:
        counts = df_poll['pollution_level'].value_counts()
        if not counts.empty:
            metrics["average_pollution_level"] = str(counts.idxmax())
            
    return metrics
