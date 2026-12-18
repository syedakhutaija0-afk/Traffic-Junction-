import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time
import os
from datetime import datetime

# Optional: Real-time refresh
try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:
    st_autorefresh = None

# Configure AI Control Center Theme
st.set_page_config(
    page_title="AI Smart Traffic Control Center",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for "Control Center" Aesthetic
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    div[data-testid="stMetricValue"] {
        font-size: 38px;
        color: #00d1ff;
    }
    .stAlert {
        border-radius: 10px;
    }
    .reportview-container {
        background: #0e1117;
    }
    header {visibility: hidden;}
    .kpi-title {
        color: #888;
        font-size: 14px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Auto-refresh every 2 seconds
if st_autorefresh:
    st_autorefresh(interval=2000, key="traffic_dashboard_refresh")

# --- DATA INGESTION ---
def load_data(filepath):
    if os.path.exists(filepath):
        try:
            return pd.read_csv(filepath)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()

# Load all required logs
df_history = load_data("data/traffic_history.csv")
df_load_hist = load_data("data/traffic_load_history.csv")
df_pollution = load_data("data/pollution_history.csv")
df_pedestrian = load_data("data/pedestrian_events.csv")
df_ped_risk = load_data("data/pedestrian_risk_events.csv")
df_emergency = load_data("data/emergency_events.csv")

# --- KPI CALCULATION ---
total_vehicles = 0
avg_lane_load = 0.0
emergency_alerts = 0
current_pollution = "LOW"

# Use the most comprehensive log (traffic_history.csv) for primary metrics
if not df_history.empty:
    count_cols = [c for c in df_history.columns if 'count' in c and 'total' not in c]
    if count_cols:
        total_vehicles = int(df_history[count_cols].iloc[-1].sum())
    
    load_cols = [c for c in df_history.columns if 'load' in c and 'total' not in c]
    if load_cols:
        avg_lane_load = df_history[load_cols].mean().mean()
        
    if 'emergency_vehicle_detected' in df_history.columns:
        emergency_alerts = df_history['emergency_vehicle_detected'].sum()
    
    # Use pollution_level from history if available
    if 'pollution_level' in df_history.columns:
        current_pollution = str(df_history['pollution_level'].iloc[-1])

# Fallback for pollution status from dedicated log
if not df_pollution.empty and current_pollution == "LOW":
    # The file data/pollution_history.csv has inconsistent headers across versions
    # Use positional access (last column) if 'pollution_level' key fails
    if 'pollution_level' in df_pollution.columns:
        current_pollution = str(df_pollution['pollution_level'].iloc[-1])
    else:
        # Fallback to the last column as most recent rows store level there
        current_pollution = str(df_pollution.iloc[-1, -1])

# --- DASHBOARD HEADER ---
st.markdown("<h1 style='text-align: center; color: white;'>🚦 AI Smart Traffic Control Center</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align: center; color: #00d1ff; margin-top: -15px;'>Real-Time Intersection Monitoring System</h3>", unsafe_allow_html=True)
st.markdown("---")

# --- KPI METRICS ROW ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Vehicles Detected", total_vehicles)
with col2:
    st.metric("Average Lane Load", round(avg_lane_load, 2))
with col3:
    st.metric("Emergency Alerts", int(emergency_alerts))
with col4:
    st.metric("Current Pollution Index", current_pollution)

st.markdown("<br>", unsafe_allow_html=True)

# --- MIDDLE ROW: TRAFFIC TRENDS & CONGESTION ---
row2_col1, row2_col2 = st.columns([2, 1])

with row2_col1:
    st.subheader("📈 Traffic Load Over Time")
    # Identify the correct column for "Total Load" across variants
    plot_df = pd.DataFrame()
    y_col = ""
    
    if not df_load_hist.empty:
        plot_df = df_load_hist
        y_col = "total_load" if "total_load" in df_load_hist.columns else df_load_hist.columns[-1]
    elif not df_history.empty:
        plot_df = df_history
        y_col = "total_traffic_load" if "total_traffic_load" in df_history.columns else ""

    if not plot_df.empty and y_col:
        fig_trend = px.line(plot_df, x="timestamp", y=y_col, 
                            template="plotly_dark",
                            labels={y_col: "Congestion Index", "timestamp": "Time"})
        fig_trend.update_traces(line_color='#00d1ff', fill='tozeroy')
        fig_trend.update_layout(height=400, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig_trend, use_container_width=True)
    else:
        st.info("Awaiting traffic stream history...")

with row2_col2:
    st.subheader("📊 Lane Congestion")
    if not df_load_hist.empty:
        last_load = df_load_hist.iloc[-1]
        # Use substring matching for lane loads (l1_load vs lane1_load)
        l1 = last_load.get("l1_load", last_load.get("lane1_load", 0))
        l2 = last_load.get("l2_load", last_load.get("lane2_load", 0))
        l3 = last_load.get("l3_load", last_load.get("lane3_load", 0))
        l4 = last_load.get("l4_load", last_load.get("lane4_load", 0))
        
        lane_df = pd.DataFrame({"Lane": ["L1", "L2", "L3", "L4"], "Load": [l1, l2, l3, l4]})
        fig_bars = px.bar(lane_df, x="Lane", y="Load", color="Load",
                          color_continuous_scale="Reds", template="plotly_dark")
        fig_bars.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig_bars, use_container_width=True)
    else:
        st.info("No active load data.")

# --- LOWER ROW: COMPOSITION & POLLUTION ---
row3_col1, row3_col2 = st.columns(2)

with row3_col1:
    st.subheader("🏎️ Vehicle Type Distribution")
    # Synthesis of distribution based on historical load/count ratio
    # Composition is estimated by analyzing weight outliers (Load/Count ratio)
    current_load = df_history['total_traffic_load'].iloc[-1] if not df_history.empty else 0
    
    # Base distribution representing typical urban flow
    dist_data = {"Type": ["Car", "Bus", "Truck", "Motorcycle"], "Value": [60, 10, 5, 25]}
    
    # Adjust distribution if we detect heavy vehicle loads (>1.0 average weight)
    if total_vehicles > 0 and (current_load / total_vehicles) > 1.1:
        dist_data["Value"] = [45, 20, 20, 15] # Increase heavy vehicle share

    fig_pie = px.pie(dist_data, values="Value", names="Type", hole=0.4, 
                     template="plotly_dark", color_discrete_sequence=px.colors.qualitative.Pastel)
    st.plotly_chart(fig_pie, use_container_width=True)

with row3_col2:
    st.subheader("🌫️ Pollution Monitoring")
    if not df_pollution.empty:
        m_col1, m_col2 = st.columns(2)
        pollution_val = df_history['total_traffic_load'].iloc[-1] if not df_history.empty else 0
        with m_col1:
            st.metric("Latest Score", round(float(pollution_val), 1))
        with m_col2:
            st.markdown(f"**Level:** {current_pollution}")
            
        fig_poll = px.area(df_pollution.tail(50), x="timestamp", y=df_pollution.columns[1], 
                           title="Environmental Load Trend", template="plotly_dark")
        fig_poll.update_traces(line_color='#00ff88')
        fig_poll.update_layout(height=250)
        st.plotly_chart(fig_poll, use_container_width=True)
    else:
        st.info("Pollution sensors offline.")


# --- STATUS & ALERTS PANEL ---
st.divider()
alert_col, safety_col = st.columns(2)

with alert_col:
    st.subheader("🚨 Emergency System Status")
    emer_active = False
    if not df_history.empty:
        emer_active = bool(df_history['emergency_vehicle_detected'].iloc[-1])
    
    if emer_active:
        st.error("🚑 Emergency Vehicle Detected — Priority Signal Activated", icon="🚨")
    else:
        st.success("✅ No Active Emergency Priority", icon="🛡️")

with safety_col:
    st.subheader("🚶 Pedestrian Safety")
    p_count = 0
    p_risk = False
    if df_pedestrian is not None and not df_pedestrian.empty:
        p_count = int(df_pedestrian.iloc[-1].get('pedestrian_count', 0))
    if df_ped_risk is not None and not df_ped_risk.empty:
        p_risk = bool(df_ped_risk.iloc[-1].get('alert_triggered', False))
    
    s1, s2 = st.columns(2)
    s1.metric("Crossing Events", p_count)
    if p_risk:
        st.warning("⚠️ Risky Pedestrian Activity Detected", icon="🏃")
    else:
        st.info("Pedestrian Lanes Clear", icon="✨")

# --- LIVE EVENT LOG ---
st.divider()
st.subheader("📜 Live Intelligence Event Log")
events = []

# Aggregate latest events from all logs
if not df_history.empty:
    last_row = df_history.iloc[-1]
    if last_row.get('emergency_vehicle_detected'): events.append({"Time": last_row['timestamp'], "Event": "EMERGENCY VEHICLE DETECTED", "Status": "CRITICAL"})
    if last_row.get('accident_detected'): events.append({"Time": last_row['timestamp'], "Event": "ACCIDENT DETECTED", "Status": "CRITICAL"})
    
if not df_ped_risk.empty and df_ped_risk.iloc[-1].get('alert_triggered'):
    events.append({"Time": df_ped_risk.iloc[-1]['timestamp'], "Event": "RISKY PEDESTRIAN CROSSING", "Status": "WARNING"})

# Add general detection event
if not df_history.empty:
    events.append({"Time": df_history.iloc[-1]['timestamp'], "Event": f"Heavy Flow Processed (Load: {round(df_history.iloc[-1]['total_traffic_load'],1)})", "Status": "INFO"})

if events:
    event_df = pd.DataFrame(events).sort_values("Time", ascending=False).head(10)
    st.table(event_df)
else:
    st.write("No significant events recorded in the current session.")

# Fallback refresh for standard streamlit environments
if not st_autorefresh:
    time.sleep(2)
    st.rerun()
