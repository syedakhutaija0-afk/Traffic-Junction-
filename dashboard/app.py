"""
app.py

Purpose: Streamlit dashboard to monitor the AI junction optimization system natively using distributed logs.
"""
import streamlit as st
import pandas as pd
import sys
import os
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.history_analysis import (get_summary_metrics, read_traffic_data, 
                                  read_pollution_data, read_pedestrian_data)

def main():
    st.set_page_config(page_title="AI Junction Analytics", layout="wide")
    st.title("🚦 Eco-Friendly AI Junction Analytics Dashboard")
    st.write("Live Distributed Metrics from Computer Vision Tracking Modules.")
    
    # 1. Top Level Metrics
    metrics = get_summary_metrics()
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Peak Traffic Load", f"{metrics['peak_traffic_load']} Units")
    col2.metric("Average Pollution Level", metrics['average_pollution_level'])
    col3.metric("Total Emergency Events", metrics['emergency_events_count'])
    
    st.markdown("---")
    
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.subheader("Traffic Load Trend")
        df_traffic = read_traffic_data()
        if not df_traffic.empty:
            st.line_chart(df_traffic.set_index('timestamp')['total_load'])
        else:
            st.info("Gathering traffic load data...")
            
    with col_chart2:
        st.subheader("Pollution Tracking Trend")
        df_poll = read_pollution_data()
        if not df_poll.empty:
            # Map string to int for graphing
            level_map = {"LOW": 1, "MODERATE": 2, "HIGH": 3}
            df_poll['pollution_score'] = df_poll['pollution_level'].map(level_map).fillna(1)
            st.line_chart(df_poll.set_index('timestamp')['pollution_score'])
            st.caption("1 = LOW, 2 = MODERATE, 3 = HIGH")
        else:
            st.info("Gathering pollution data...")
            
    st.markdown("---")
    st.subheader("🚶 Pedestrian Risk Alert Timeline")
    df_ped = read_pedestrian_data()
    if not df_ped.empty:
        # Plotting the alert boolean mapped to binary integer natively
        df_ped['Alert Level'] = df_ped['alert_triggered'].apply(lambda x: 1 if x else 0)
        st.scatter_chart(df_ped.set_index('timestamp')['Alert Level'])
        st.caption("1 represents an active Risk Override Triggered.")
    else:
        st.info("Gathering pedestrian tracking data...")
        
    time.sleep(5)
    st.rerun()

if __name__ == "__main__":
    main()
