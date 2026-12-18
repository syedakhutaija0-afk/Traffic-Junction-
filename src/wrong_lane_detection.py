"""
wrong_lane_detection.py

Module to detect vehicles moving opposite to the expected lane direction over multiple frames.
"""

class WrongLaneDetector:
    def __init__(self):
        # Differentiates stable trackers across history: { track_id: [(cx, cy), ...] } maxlen=30
        self.history = {}
        
    def get_expected_direction(self, lane_num):
        """
        Defines lane flowing logic
        Lanes 1 & 2 vehicles flow "UP" towards the vanishing point (y value decreasing)
        Lanes 3 & 4 vehicles flow "DOWN" towards camera (y value increasing)
        """
        return "UP" if lane_num in [1, 2] else "DOWN"
        
    def detect(self, detections, frame_width):
        """
        Uses tracking ID history to confidently evaluate 10 continuous frames avoiding single-faults.
        """
        wrong_lane_alerts = []
        lane_width = frame_width // 4
        
        current_ids = set()
        
        for det in detections:
            track_id = det.get("track_id", -1)
            if track_id == -1: 
                continue
                
            current_ids.add(track_id)
            x1, y1, x2, y2 = det["bbox"]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            
            if track_id not in self.history:
                self.history[track_id] = []
                
            self.history[track_id].append((cx, cy))
            
            # Keep short sliding window for trajectory
            if len(self.history[track_id]) > 30:
                self.history[track_id].pop(0)
                
            history = self.history[track_id]
            
            # Mutate dictionary inline to expose historical trajectory for visualization
            det["trajectory"] = history.copy()
            
            lane_num = min(max((cx // lane_width) + 1, 1), 4)
            expected_dir = self.get_expected_direction(lane_num)
            
            # Requirement: Evaluate over 20 steady frames to confirm direction
            if len(history) >= 20:
                # Compare current center with past history center
                past_cy = history[-20][1]
                delta_y = cy - past_cy
                
                # Check for strictly inverted flow with 40 pixel padding to ignore wobble
                if expected_dir == "UP" and delta_y > 40:
                    wrong_lane_alerts.append(track_id)
                elif expected_dir == "DOWN" and delta_y < -40:
                    wrong_lane_alerts.append(track_id)
                    
        # Flush destroyed trackers
        self.history = {tid: hist for tid, hist in self.history.items() if tid in current_ids}
        
        return len(wrong_lane_alerts) > 0, wrong_lane_alerts
