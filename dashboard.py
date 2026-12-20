import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:
    st_autorefresh = None


st.set_page_config(
    page_title="AI Smart Traffic Control Center",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .stApp { background: radial-gradient(circle at 12% 0%, #21105a 0, #100825 42%, #080716 100%); }
        .block-container { max-width: 1680px; padding-top: 1.4rem; }
        div[data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(48, 29, 112, .92), rgba(24, 21, 65, .92));
            border: 1px solid rgba(115, 91, 255, .35);
            padding: 14px 16px;
            border-radius: 12px;
        }
        div[data-testid="stMetricValue"] { font-size: 30px; color: #69eaff; }
        div[data-testid="stImage"] img { border: 1px solid rgba(91, 229, 255, .35); border-radius: 12px; }
        header { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

if st_autorefresh:
    st_autorefresh(interval=1000, key="traffic_dashboard_refresh")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TELEMETRY_FILE = DATA_DIR / "live_telemetry.json"
LIVE_FRAME_FILE = DATA_DIR / "live_annotated.jpg"


def load_data(filepath):
    try:
        return pd.read_csv(filepath)
    except (FileNotFoundError, pd.errors.EmptyDataError, OSError, ValueError):
        return pd.DataFrame()


def load_json_safely(filepath):
    try:
        with filepath.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        return payload if isinstance(payload, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def is_live(payload):
    if not payload.get("connected") or not payload.get("timestamp"):
        return False, None
    try:
        heartbeat = datetime.fromisoformat(str(payload["timestamp"]).replace("Z", "+00:00"))
        if heartbeat.tzinfo is None:
            heartbeat = heartbeat.astimezone()
        age_seconds = (datetime.now(heartbeat.tzinfo) - heartbeat).total_seconds()
        return 0 <= age_seconds <= 8.0, age_seconds
    except (TypeError, ValueError):
        return False, None


def lane_value(values, lane, default=0):
    return values.get(str(lane), values.get(lane, default))


df_load_hist = load_data(DATA_DIR / "traffic_load_history.csv")
df_pollution = load_data(DATA_DIR / "pollution_history.csv")
df_pedestrian = load_data(DATA_DIR / "pedestrian_events.csv")
df_ped_risk = load_data(DATA_DIR / "pedestrian_risk_events.csv")
df_emergency = load_data(DATA_DIR / "emergency_events.csv")
df_fog = load_data(DATA_DIR / "fog_events.csv")
live = load_json_safely(TELEMETRY_FILE)
live_connected, telemetry_age = is_live(live)

lane_counts = live.get("lane_counts", {}) if isinstance(live.get("lane_counts"), dict) else {}
lane_loads = live.get("lane_loads", {}) if isinstance(live.get("lane_loads"), dict) else {}
signal_times = live.get("signal_times", {}) if isinstance(live.get("signal_times"), dict) else {}
vehicle_distribution = live.get("vehicle_distribution", {}) if isinstance(live.get("vehicle_distribution"), dict) else {}

st.markdown(
    "<h1 style='text-align:center;color:#72f4ff;letter-spacing:.02em'>🚦 Traffic Flow Management System</h1>",
    unsafe_allow_html=True,
)
if live_connected:
    st.success(f"🟢 LIVE — synchronized with OpenCV simulation · telemetry age {telemetry_age:.1f}s")
else:
    reason = live.get("reason", "Waiting for fresh simulation telemetry")
    st.warning(f"🔴 DISCONNECTED — {reason}")
st.markdown(
    "<p style='text-align:center;color:#b9b4d7;margin-top:-8px'>MixedFlow.ai · Live AI intersection analytics</p>",
    unsafe_allow_html=True,
)
st.divider()

# Live KPIs intentionally do not fall back to old CSV rows: stale history must
# never be presented as the current state of the intersection.
metric_cols = st.columns(5)
metric_cols[0].metric("Live Vehicles", int(live.get("total_vehicles", 0)) if live_connected else "—")
metric_cols[1].metric("AI Inference FPS", live.get("processing_fps", "—") if live_connected else "—")
resolution = (
    f"{live.get('frame_width', '—')} × {live.get('frame_height', '—')}"
    if live_connected
    else "—"
)
metric_cols[2].metric("Resolution", resolution)
metric_cols[3].metric("Pollution", str(live.get("pollution_level", "—")) if live_connected else "—")
metric_cols[4].metric("Stream", "LIVE" if live_connected else "OFFLINE")

st.divider()
video_col, monitor_col = st.columns([1.7, 1])
with video_col:
    st.subheader("📹 Live Annotated Traffic Feed")
    live_video_url = live.get("live_video_url") if live_connected else None
    if live_video_url:
        components.iframe(str(live_video_url), height=380, scrolling=False)
    elif live_connected and LIVE_FRAME_FILE.exists():
        try:
            st.image(LIVE_FRAME_FILE.read_bytes(), width="stretch")
        except OSError:
            st.info("Waiting for the next annotated frame…")
    elif live_connected:
        st.info("Simulation connected — waiting for its first annotated preview frame…")
    else:
        st.info("The annotated video preview appears here when the simulation is running.")

with monitor_col:
    st.subheader("📡 Junction Monitor")
    if live_connected:
        st.caption(f"Source: {Path(str(live.get('video_path', 'video stream'))).name}")
        detection_age = live.get("detection_age_seconds")
        if detection_age is not None:
            st.caption(f"Latest AI analysis: {float(detection_age):.1f}s ago")
        st.metric(
            "Average Lane Load",
            round(sum(float(value) for value in lane_loads.values()) / 4, 2),
        )
        st.metric("Pollution Load", live.get("pollution_load", "—"))
        st.metric("Pedestrians", int(live.get("pedestrian_count", 0)))
    else:
        st.caption("No active video source")
        st.metric("Average Lane Load", "—")
        st.metric("Pollution Load", "—")
        st.metric("Pedestrians", "—")

st.divider()

st.subheader("🚘 Live Lane Counts and Traffic Loads")
lane_cols = st.columns(4)
for lane in range(1, 5):
    with lane_cols[lane - 1]:
        count = int(lane_value(lane_counts, lane)) if live_connected else "—"
        load = float(lane_value(lane_loads, lane)) if live_connected else "—"
        st.metric(f"Lane {lane} Vehicles", count)
        st.metric(f"Lane {lane} Load", round(load, 2) if isinstance(load, float) else load)

status_cols = st.columns(5)
status_checks = [
    ("🚑 Emergency", "emergency_detected", "Emergency vehicle detected", "No emergency vehicle"),
    ("💥 Accident", "accident_detected", "Accident detected", "No accident detected"),
    ("↔️ Wrong lane", "wrong_lane_detected", "Wrong-lane vehicle", "No wrong-lane vehicle"),
    ("🚶 Pedestrian risk", "pedestrian_risk", "Pedestrian risk alert", "No active risk alert"),
    ("🌫️ Fog", "fog_detected", "Low visibility / fog", "Visibility normal"),
]
for col, (title, key, active_text, clear_text) in zip(status_cols, status_checks):
    with col:
        st.markdown(f"**{title}**")
        if not live_connected:
            st.info("No live data")
        elif bool(live.get(key, False)):
            st.error(active_text)
        else:
            st.success(clear_text)

pedestrian_cols = st.columns(2)
pedestrian_cols[0].metric(
    "Pedestrians Detected", int(live.get("pedestrian_count", 0)) if live_connected else "—"
)
pedestrian_cols[1].metric(
    "Pedestrian On Road",
    ("Yes" if live.get("pedestrian_on_road") else "No") if live_connected else "—",
)

st.subheader("🚦 Optimized Green Signal Timings")
if live_connected and signal_times:
    signal_df = pd.DataFrame(
        [{"Lane": f"L{lane}", "Green seconds": float(lane_value(signal_times, lane))} for lane in range(1, 5)]
    )
    st.bar_chart(signal_df.set_index("Lane"), height=220)
else:
    st.info("Signal timing data will appear when the simulation is connected.")

st.divider()
left_chart, right_chart = st.columns([2, 1])
with left_chart:
    st.subheader("📈 Historical Traffic Load")
    if not df_load_hist.empty and "timestamp" in df_load_hist.columns:
        load_column = "total_load" if "total_load" in df_load_hist.columns else None
        if load_column:
            fig_load = px.line(
                df_load_hist,
                x="timestamp",
                y=load_column,
                template="plotly_dark",
                labels={load_column: "Traffic Load", "timestamp": "Time"},
            )
            fig_load.update_traces(line_color="#00d1ff", fill="tozeroy")
            fig_load.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_load, width="stretch")
        else:
            st.info("Traffic history is present but has no total_load column.")
    else:
        st.info("No traffic history recorded yet.")

with right_chart:
    st.subheader("📊 Current Lane Congestion")
    if live_connected:
        lane_df = pd.DataFrame(
            {
                "Lane": [f"L{lane}" for lane in range(1, 5)],
                "Load": [float(lane_value(lane_loads, lane)) for lane in range(1, 5)],
                "Vehicles": [int(lane_value(lane_counts, lane)) for lane in range(1, 5)],
            }
        )
        fig_lanes = px.bar(
            lane_df,
            x="Lane",
            y="Load",
            color="Load",
            text="Vehicles",
            color_continuous_scale="Reds",
            template="plotly_dark",
        )
        fig_lanes.update_traces(texttemplate="%{text} vehicles", textposition="outside")
        fig_lanes.update_layout(height=360, showlegend=False)
        st.plotly_chart(fig_lanes, width="stretch")
    else:
        st.info("Lane congestion is unavailable while disconnected.")

st.divider()
distribution_col, pollution_col = st.columns(2)
with distribution_col:
    st.subheader("🏎️ Live Vehicle-Type Distribution")
    if live_connected and vehicle_distribution:
        distribution_df = pd.DataFrame(
            [{"Type": name.replace("_", " ").title(), "Detections": int(count)}
             for name, count in vehicle_distribution.items()]
        )
        fig_types = px.pie(
            distribution_df,
            values="Detections",
            names="Type",
            hole=0.4,
            template="plotly_dark",
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        st.plotly_chart(fig_types, width="stretch")
    elif live_connected:
        st.info("No vehicles detected in the latest processed frame.")
    else:
        st.info("Vehicle distribution requires live detections; no historical estimate is substituted.")

with pollution_col:
    st.subheader("🌫️ Pollution History")
    if not df_pollution.empty and "timestamp" in df_pollution.columns:
        pollution_column = next(
            (column for column in ("pollution_load", "lane_load", "vehicle_count")
             if column in df_pollution.columns),
            None,
        )
        if pollution_column:
            fig_pollution = px.area(
                df_pollution.tail(100),
                x="timestamp",
                y=pollution_column,
                template="plotly_dark",
                labels={pollution_column: "Recorded value", "timestamp": "Time"},
            )
            fig_pollution.update_traces(line_color="#00ff88")
            fig_pollution.update_layout(height=300)
            st.plotly_chart(fig_pollution, width="stretch")
        else:
            st.info("Pollution history has no recognized numeric value column.")
    else:
        st.info("No pollution history recorded yet.")

st.divider()
st.subheader("📜 Recent Intelligence Events")
events = []
if live_connected:
    now_text = str(live.get("timestamp", ""))
    live_events = [
        ("emergency_detected", "EMERGENCY VEHICLE DETECTED", "CRITICAL"),
        ("accident_detected", "POSSIBLE ACCIDENT DETECTED", "CRITICAL"),
        ("wrong_lane_detected", "WRONG-LANE VEHICLE DETECTED", "WARNING"),
        ("pedestrian_risk", "PEDESTRIAN SAFETY RISK", "WARNING"),
        ("fog_detected", "LOW VISIBILITY / FOG", "WARNING"),
    ]
    for key, event_name, level in live_events:
        if live.get(key):
            events.append({"Time": now_text, "Event": event_name, "Status": level})

for frame, column, event_name, status in (
    (df_emergency, "emergency_count", "EMERGENCY VEHICLE EVENT", "CRITICAL"),
    (df_ped_risk, "alert_triggered", "PEDESTRIAN RISK EVENT", "WARNING"),
    (df_pedestrian, "alert_triggered", "PEDESTRIAN EVENT", "INFO"),
    (df_fog, "fog_detected", "FOG EVENT", "WARNING"),
):
    if not frame.empty and "timestamp" in frame.columns and column in frame.columns:
        row = frame.iloc[-1]
        if str(row[column]).strip().lower() not in ("false", "0", "", "nan"):
            events.append({"Time": row["timestamp"], "Event": event_name, "Status": status})

if events:
    st.dataframe(
        pd.DataFrame(events).sort_values("Time", ascending=False).head(10),
        hide_index=True,
        width="stretch",
    )
else:
    st.info("No active or recent intelligence events.")

if not st_autorefresh:
    time.sleep(1)
    st.rerun()