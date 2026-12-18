"""
pedestrian_detection.py

Purpose: Stateful YOLO tracker to flag pedestrians dynamically crossing inner road regions.
"""
import cv2
import os
import time
import pandas as pd

class PedestrianTracker:
    def __init__(self, persistence_threshold=3):
        # Maps tracker_id to the number of consecutive frames they've spent inside the road bounds.
        self.history = {}
        self.persistence_threshold = persistence_threshold
        
    def detect(self, frame, model, road_polygon, signal_state, results=None):
        """
        Maintains tracking identities of pedestrians.
        """
        # A single unified model.track call for all frame detections is significantly 
        # more stable than separate calls per module.
        if results is None:
            results = model.track(frame, classes=[0], persist=True, conf=0.25, verbose=False)
        
        pedestrian_count = 0
        pedestrian_on_road = False
        pedestrian_risk_alert = False
        
        current_ids = set()
        
        for result in results:
            boxes = result.boxes
            if boxes is None or boxes.id is None:
                continue
                
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].cpu().item())
                # Only process class 0 (person)
                if cls_id != 0:
                    continue
                    
                x1, y1, x2, y2 = map(int, boxes.xyxy[i].cpu().numpy())
                track_id = int(boxes.id[i].cpu().item())
                current_ids.add(track_id)
                pedestrian_count += 1
                
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                
                # Check if center lies inside the structural road polygon
                inside_road = cv2.pointPolygonTest(road_polygon, (cx, cy), False) >= 0
                
                if inside_road:
                    self.history[track_id] = self.history.get(track_id, 0) + 1
                    color = (255, 255, 0) # CYAN alert
                else:
                    self.history[track_id] = 0
                    color = (0, 255, 0) # GREEN otherwise
                    
                # Only draw pedestrian info if the ID has persisted enough to be a confirmed detection
                if self.history.get(track_id, 0) >= self.persistence_threshold:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"Person {track_id}", (x1, max(y1 - 5, 0)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    pedestrian_on_road = True

        # Clean up stale IDs
        stale_ids = set(self.history.keys()) - current_ids
        for s_id in stale_ids:
            del self.history[s_id]
            
        if pedestrian_on_road and signal_state == "GREEN":
            pedestrian_risk_alert = True
            
        return pedestrian_risk_alert, pedestrian_count, pedestrian_on_road

def log_pedestrian_event(pedestrian_count, alert_triggered, filepath="data/pedestrian_events.csv"):
    """
    Logs pedestrian alerts directly to a CSV file.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    file_exists = os.path.isfile(filepath)
    
    new_row = pd.DataFrame([{
        "timestamp": timestamp,
        "pedestrian_count": pedestrian_count,
        "alert_triggered": alert_triggered
    }])
    
    new_row.to_csv(filepath, mode='a', header=not file_exists, index=False)
