"""
simulation.py

Purpose: Simulate the traffic junction environment. Reads the video, processes each frame,
runs the optimization pipeline, and visually displays the output including advanced AI telemetry.
"""
import cv2
import numpy as np
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import torch
from src.vehicle_detection import load_model, detect_vehicles, get_vehicle_class_ids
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
from src.live_video_server import LiveVideoServer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TELEMETRY_DIR = os.path.join(BASE_DIR, "data")
TELEMETRY_PATH = os.path.join(TELEMETRY_DIR, "live_telemetry.json")
TELEMETRY_INTERVAL_SECONDS = 0.25
LIVE_FRAME_PATH = os.path.join(TELEMETRY_DIR, "live_annotated.jpg")
LIVE_FRAME_INTERVAL_SECONDS = 0.5
LIVE_STREAM_INTERVAL_SECONDS = 1 / 15


def atomic_replace_with_retry(temp_path, destination_path):
    """Retry brief Windows sharing locks while the dashboard reads a file."""
    for attempt in range(20):
        try:
            os.replace(temp_path, destination_path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.01)


def write_telemetry(payload):
    """Atomically publish live values so Streamlit never reads partial JSON."""
    os.makedirs(TELEMETRY_DIR, exist_ok=True)
    # A process-specific temporary filename avoids collisions if two sessions
    # are accidentally started at once. os.replace is atomic on the same volume.
    temp_path = f"{TELEMETRY_PATH}.{os.getpid()}.tmp"
    try:
        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, allow_nan=False)
            file.flush()
        atomic_replace_with_retry(temp_path, TELEMETRY_PATH)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def write_annotated_snapshot(frame):
    """Publish a low-rate JPEG of the already annotated frame for the dashboard."""
    encoded_ok, encoded = cv2.imencode(
        ".jpg",
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 78],
    )
    if not encoded_ok:
        return

    temp_path = f"{LIVE_FRAME_PATH}.{os.getpid()}.tmp"
    try:
        with open(temp_path, "wb") as image_file:
            image_file.write(encoded.tobytes())
        atomic_replace_with_retry(temp_path, LIVE_FRAME_PATH)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def publish_live_mjpeg_frame(frame, video_server):
    """Encode a small annotated preview frame and publish it to the MJPEG feed."""
    encoded_ok, encoded = cv2.imencode(
        ".jpg",
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 65],
    )
    if encoded_ok:
        video_server.frames.publish(encoded.tobytes())


def _track_frame(model, frame, vehicle_class_ids):
    """Downscale oversized sources, then run the sole YOLO detector asynchronously."""
    source_height, source_width = frame.shape[:2]
    scale = min(1.0, 1280 / max(source_width, source_height))
    if scale < 1.0:
        inference_frame = cv2.resize(
            frame,
            (round(source_width * scale), round(source_height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        inference_frame = frame

    results = model.predict(
        inference_frame,
        classes=sorted(set([0] + vehicle_class_ids)),
        conf=0.08,
        imgsz=640,
        verbose=False,
    )
    scale_x = source_width / inference_frame.shape[1]
    scale_y = source_height / inference_frame.shape[0]
    return results, inference_frame, scale_x, scale_y


def assign_track_ids(detections, tracks, next_track_id, max_distance=150):
    """Assign stable IDs to every YOLO box without dropping low-score boxes.

    Ultralytics tracking filters detections through its association threshold;
    that was discarding most low-confidence, distant vehicles in the overhead
    night footage. This lightweight class-aware IoU/centroid matcher preserves
    all boxes returned by the one YOLO pass while keeping IDs between frames.
    """
    candidates = []
    for detection_index, detection in enumerate(detections):
        x1, y1, x2, y2 = detection["bbox"]
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        for track_id, track in tracks.items():
            if track["class_name"] != detection["class_name"]:
                continue
            old_x1, old_y1, old_x2, old_y2 = track["bbox"]
            old_center = track["center"]
            distance = float(np.hypot(center[0] - old_center[0], center[1] - old_center[1]))
            intersection_width = max(0, min(x2, old_x2) - max(x1, old_x1))
            intersection_height = max(0, min(y2, old_y2) - max(y1, old_y1))
            intersection = intersection_width * intersection_height
            area = max(0, x2 - x1) * max(0, y2 - y1)
            old_area = max(0, old_x2 - old_x1) * max(0, old_y2 - old_y1)
            union = area + old_area - intersection
            iou = intersection / union if union else 0.0
            if iou >= 0.05 or distance <= max_distance:
                # Prefer overlap and then the nearest center.
                candidates.append((iou, -distance, detection_index, track_id))

    matched_detections = set()
    matched_tracks = set()
    assignments = {}
    for _iou, _negative_distance, detection_index, track_id in sorted(candidates, reverse=True):
        if detection_index in matched_detections or track_id in matched_tracks:
            continue
        matched_detections.add(detection_index)
        matched_tracks.add(track_id)
        assignments[detection_index] = track_id

    updated_tracks = {}
    for detection_index, detection in enumerate(detections):
        if detection_index in assignments:
            track_id = assignments[detection_index]
            trajectory = tracks[track_id]["trajectory"]
        else:
            track_id = next_track_id
            next_track_id += 1
            trajectory = []

        x1, y1, x2, y2 = detection["bbox"]
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        trajectory = (trajectory + [center])[-30:]
        detection["track_id"] = track_id
        detection["trajectory"] = trajectory
        updated_tracks[track_id] = {
            "class_name": detection["class_name"],
            "bbox": detection["bbox"],
            "center": center,
            "trajectory": trajectory,
            "missed": 0,
        }

    # Keep temporarily occluded tracks available for re-association.
    for track_id, track in tracks.items():
        if track_id not in matched_tracks and track_id not in updated_tracks:
            track["missed"] = track.get("missed", 0) + 1
            if track["missed"] <= 5:
                updated_tracks[track_id] = track

    return updated_tracks, next_track_id


def publish_disconnected(reason="Simulation stopped"):
    try:
        write_telemetry({"connected": False, "timestamp": datetime.now(timezone.utc).isoformat(), "reason": reason})
    except Exception:
        pass


def run_simulation(video_path):
    # Reserve CPU capacity for video decoding, drawing, and the dashboard.
    if not torch.cuda.is_available():
        torch.set_num_threads(2)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    cv2.setNumThreads(1)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        publish_disconnected(f"Could not open video: {video_path}")
        print(f"Error: Could not open video '{video_path}'")
        return

    print("Loading YOLO model...")
    try:
        model = load_model()
    except Exception as exc:
        cap.release()
        publish_disconnected(f"Could not load YOLO model: {exc}")
        print(f"Error loading YOLO model: {exc}")
        return

    # Reset EMA smoothing state for a clean start on each new video
    reset_ema()
    
    # Initialize trackers
    wrong_lane_detector = WrongLaneDetector()
    print("Simulation starting. Press 'q' to stop.")
    
    last_log_time = time.time()
    last_history_log_time = time.time()
    pedestrian_tracker = PedestrianTracker()
    em_deploy_timer = 0.0
    last_telemetry_time = 0.0
    last_snapshot_time = 0.0
    last_stream_frame_time = 0.0
    vehicle_class_ids = get_vehicle_class_ids(model)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not video_fps or not np.isfinite(video_fps) or video_fps < 1:
        video_fps = 24.0
    frame_interval = 1.0 / video_fps
    inference_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yolo-inference")
    output_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="telemetry-output")
    inference_future = None
    telemetry_future = None
    snapshot_future = None
    stream_frame_future = None
    video_server = None
    try:
        video_server = LiveVideoServer()
        video_server.start()
        print(f"Live dashboard video stream available at {video_server.url}")
    except OSError as exc:
        print(f"Live dashboard video stream unavailable: {exc}")
    last_inference_completed = None
    last_detection_wall_time = None
    inference_fps = 0.0

    # Cached detections are redrawn between inference results while the source
    # video continues at its own frame rate. Stateful analytics run only once
    # per completed YOLO result (not once per displayed video frame).
    detections = []
    track_histories = {}
    next_track_id = 1
    lanes_vehicles = {lane: [] for lane in range(1, 5)}
    lane_loads = {lane: 0.0 for lane in range(1, 5)}
    signal_times = {lane: 0.0 for lane in range(1, 5)}
    em_detected, em_lanes, em_types = False, [], []
    acc_detected, acc_locations = False, []
    wl_detected, wl_track_ids = False, []
    pedestrian_risk_alert, p_count, pedestrian_on_road = False, 0, False
    pollution_load, pollution_status, pollution_color = 0, "LOW", (0, 255, 0)
    fog_detected, vis_score = False, 0.0
    detection_scale_x, detection_scale_y = 1.0, 1.0
    detection_timestamp = datetime.now(timezone.utc).isoformat()
    
    write_telemetry({
        "connected": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "video_path": video_path,
        "live_video_url": video_server.url if video_server else None,
        "reason": "Starting"
    })
    
    while True:
        frame_started = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            print("Video reached the end; looping from the beginning.")
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
            if not ret:
                print("Unable to restart the video; stopping simulation.")
                break

            # Start each replay with fresh per-video tracking/smoothing state.
            reset_ema()
            wrong_lane_detector = WrongLaneDetector()
            pedestrian_tracker = PedestrianTracker()
            track_histories.clear()
            next_track_id = 1
            detections = []
            lanes_vehicles = {lane: [] for lane in range(1, 5)}
            lane_loads = {lane: 0.0 for lane in range(1, 5)}
            signal_times = {lane: 0.0 for lane in range(1, 5)}
            em_detected, em_lanes, em_types = False, [], []
            acc_detected, acc_locations = False, []
            wl_detected, wl_track_ids = False, []
            pedestrian_risk_alert, p_count, pedestrian_on_road = False, 0, False
            pollution_load, pollution_status, pollution_color = 0, "LOW", (0, 255, 0)
            fog_detected, vis_score = False, 0.0

        source_frame_height, source_frame_width = frame.shape[:2]
        display_scale = min(1.0, 1280 / max(source_frame_width, source_frame_height))
        if display_scale < 1.0:
            frame = cv2.resize(
                frame,
                (round(source_frame_width * display_scale), round(source_frame_height * display_scale)),
                interpolation=cv2.INTER_AREA,
            )
            
        height, width, _ = frame.shape
        lane_width = width // 4
        current_time = time.time()
        # Submit the newest frame only when the previous YOLO call has finished.
        # There is at most one inference in flight and no growing frame backlog.
        if inference_future is None:
            inference_future = inference_pool.submit(_track_frame, model, frame.copy(), vehicle_class_ids)

        if inference_future.done():
            try:
                results, analyzed_frame, detection_scale_x, detection_scale_y = inference_future.result()
                analyzed_height, analyzed_width = analyzed_frame.shape[:2]
                inference_future = None
                completed_at = time.perf_counter()
                if last_inference_completed is not None:
                    inference_fps = round(1.0 / max(completed_at - last_inference_completed, 1e-6), 2)
                last_inference_completed = completed_at
                last_detection_wall_time = current_time
                detection_timestamp = datetime.now(timezone.utc).isoformat()

                # The same single YOLO result drives vehicle and person logic.
                detections = detect_vehicles(analyzed_frame, model, results=results)
                track_histories, next_track_id = assign_track_ids(
                    detections,
                    track_histories,
                    next_track_id,
                )
                em_detected, em_lanes, em_types = detect_emergency_vehicles(
                    analyzed_frame,
                    detections,
                    analyzed_width,
                )
                if em_detected and (current_time - em_deploy_timer > 5.0):
                    log_emergency_event(len(em_types))
                    em_deploy_timer = current_time

                acc_detected, acc_locations = detect_accidents(detections)
                wl_detected, wl_track_ids = wrong_lane_detector.detect(detections, analyzed_width)
                lanes_vehicles = get_vehicles_per_lane(detections, analyzed_width)
                lane_loads = calculate_lane_loads(lanes_vehicles)
                pollution_load, pollution_status, pollution_color = estimate_pollution(detections)
                fog_detected, vis_score = detect_fog(analyzed_frame)

                if current_time - last_log_time >= 3.0:
                    log_pollution_data(len(detections), pollution_status)
                    log_fog_event(vis_score, fog_detected)
                    last_log_time = current_time

                if current_time - last_history_log_time >= 5.0:
                    log_traffic_data(lane_loads, sum(lane_loads.values()))
                    last_history_log_time = current_time

                signal_times = optimize_signals(
                    lane_loads,
                    pollution_level=pollution_status,
                    fog_detected=fog_detected,
                    em_lanes=em_lanes,
                )
                signal_state = "GREEN" if any(value > 0.0 for value in signal_times.values()) else "RED"
                road_polygon = np.array(
                    [[0, analyzed_height // 2], [analyzed_width, analyzed_height // 2],
                     [analyzed_width, analyzed_height], [0, analyzed_height]],
                    np.int32,
                )
                pedestrian_risk_alert, p_count, pedestrian_on_road = pedestrian_tracker.detect(
                    analyzed_frame,
                    model,
                    road_polygon,
                    signal_state,
                    results=results,
                )
                if pedestrian_risk_alert or pedestrian_on_road:
                    log_pedestrian_event(p_count, pedestrian_risk_alert)

                # Map inference coordinates onto the displayed frame (normally
                # identity because both use the same capped 1280px image).
                if detection_scale_x != 1.0 or detection_scale_y != 1.0:
                    for det in detections:
                        x1, y1, x2, y2 = det["bbox"]
                        det["bbox"] = [
                            round(x1 * detection_scale_x),
                            round(y1 * detection_scale_y),
                            round(x2 * detection_scale_x),
                            round(y2 * detection_scale_y),
                        ]
                        det["trajectory"] = [
                            (round(x * detection_scale_x), round(y * detection_scale_y))
                            for x, y in det.get("trajectory", [])
                        ]
                    acc_locations = [
                        (round(x * detection_scale_x), round(y * detection_scale_y))
                        for x, y in acc_locations
                    ]
            except Exception as exc:
                inference_future = None
                print(f"YOLO inference warning: {exc}")
        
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

        # Publish a fresh snapshot four times per second. This uses detections
        # already produced for this frame and does not launch another model pass.
        if current_time - last_telemetry_time >= TELEMETRY_INTERVAL_SECONDS:
            lane_counts = {lane: len(lanes_vehicles.get(lane, [])) for lane in range(1, 5)}
            vehicle_distribution = {}
            for det in detections:
                name = str(det.get("class_name", "unknown")).lower()
                vehicle_distribution[name] = vehicle_distribution.get(name, 0) + 1

            telemetry_payload = {
                    "connected": True,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "video_path": video_path,
                    "live_video_url": video_server.url if video_server else None,
                    "frame_width": source_width or source_frame_width,
                    "frame_height": source_height or source_frame_height,
                    "display_width": width,
                    "display_height": height,
                    "processing_fps": inference_fps,
                    "detection_timestamp": detection_timestamp,
                    "detection_age_seconds": (
                        round(max(0.0, current_time - last_detection_wall_time), 2)
                        if last_detection_wall_time is not None
                        else None
                    ),
                    "total_vehicles": len(detections),
                    "lane_counts": lane_counts,
                    "lane_loads": {str(k): v for k, v in lane_loads.items()},
                    "total_load": round(sum(lane_loads.values()), 2),
                    "signal_times": {str(k): v for k, v in signal_times.items()},
                    "vehicle_distribution": vehicle_distribution,
                    "emergency_detected": bool(em_detected),
                    "emergency_lanes": em_lanes,
                    "emergency_types": em_types,
                    "accident_detected": bool(acc_detected),
                    "accident_locations": acc_locations,
                    "wrong_lane_detected": bool(wl_detected),
                    "wrong_lane_track_ids": wl_track_ids,
                    "pedestrian_count": int(p_count),
                    "pedestrian_on_road": bool(pedestrian_on_road),
                    "pedestrian_risk": bool(pedestrian_risk_alert),
                    "pollution_load": pollution_load,
                    "pollution_level": pollution_status,
                    "fog_detected": bool(fog_detected),
                    "visibility_score": round(vis_score, 2)
                }
            if telemetry_future is None or telemetry_future.done():
                if telemetry_future is not None:
                    try:
                        telemetry_future.result()
                    except Exception as exc:
                        print(f"Telemetry write warning: {exc}")
                telemetry_future = output_pool.submit(write_telemetry, telemetry_payload)
            last_telemetry_time = current_time

        # Encode only twice per second to keep the shared dashboard preview
        # responsive without adding another inference pass.
        if current_time - last_snapshot_time >= LIVE_FRAME_INTERVAL_SECONDS:
            if snapshot_future is None or snapshot_future.done():
                if snapshot_future is not None:
                    try:
                        snapshot_future.result()
                    except Exception as exc:
                        print(f"Annotated preview warning: {exc}")
                snapshot_future = output_pool.submit(write_annotated_snapshot, frame.copy())
            last_snapshot_time = current_time

        # Send annotated images continuously to the dashboard's MJPEG endpoint.
        # Encoding runs away from the render loop, without a growing frame queue.
        if (
            video_server is not None
            and current_time - last_stream_frame_time >= LIVE_STREAM_INTERVAL_SECONDS
        ):
            if stream_frame_future is None or stream_frame_future.done():
                if stream_frame_future is not None:
                    try:
                        stream_frame_future.result()
                    except Exception as exc:
                        print(f"Live video frame warning: {exc}")
                stream_frame_future = output_pool.submit(
                    publish_live_mjpeg_frame,
                    frame.copy(),
                    video_server,
                )
            last_stream_frame_time = current_time

        # Render display
        cv2.imshow("Smart Adaptive Junction Optimization", frame)
        # Respect the source frame rate. Without this delay the decoder can
        # race through frames while YOLO is busy, causing missed detections.
        remaining = frame_interval - (time.perf_counter() - frame_started)
        wait_ms = max(1, round(remaining * 1000))
        if cv2.waitKey(wait_ms) & 0xFF == ord('q'):
            print("Simulation terminated by user.")
            break
            
    cap.release()
    cv2.destroyAllWindows()
    inference_pool.shutdown(wait=False, cancel_futures=True)
    output_pool.shutdown(wait=True)
    if telemetry_future is not None:
        try:
            telemetry_future.result()
        except Exception as exc:
            print(f"Telemetry write warning: {exc}")
    if snapshot_future is not None:
        try:
            snapshot_future.result()
        except Exception as exc:
            print(f"Annotated preview warning: {exc}")
    if stream_frame_future is not None:
        try:
            stream_frame_future.result()
        except Exception as exc:
            print(f"Live video frame warning: {exc}")
    if video_server is not None:
        video_server.stop()
    publish_disconnected("Simulation ended or stopped")
