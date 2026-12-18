"""
accident_detection.py

Module to detect possible vehicle accidents based on bounding box overlaps.
"""

def detect_accidents(detections):
    """
    Checks if multiple heavy vehicles overlap heavily indicating a possible crash.
    Returns boolean flag and list of (x, y) center coordinates of suspected accidents.
    """
    accidents = []
    
    # Compare each detection bounding box with every other in the list
    for i in range(len(detections)):
         # motorcycles easily overlap through traffic visibly, ignore them for rudimentary IOUs
        if detections[i]["class_name"] == "motorcycle": 
            continue
            
        for j in range(i + 1, len(detections)):
            if detections[j]["class_name"] == "motorcycle": 
                continue
                
            boxA = detections[i]["bbox"]
            boxB = detections[j]["bbox"]
            
            # Calculate intersection boundary
            xA = max(boxA[0], boxB[0])
            yA = max(boxA[1], boxB[1])
            xB = min(boxA[2], boxB[2])
            yB = min(boxA[3], boxB[3])
            
            interArea = max(0, xB - xA) * max(0, yB - yA)
            
            if interArea > 0:
                boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
                boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
                
                # Intersection over Union (IoU) ratio
                iou = interArea / float(boxAArea + boxBArea - interArea)
                
                # If bounding boxes intersect heavily (>85% overlap), mark possible accident
                if iou > 0.85:
                    cx = (boxA[0] + boxB[2]) // 2
                    cy = (boxA[1] + boxB[3]) // 2
                    accidents.append((cx, cy))
                    
    return len(accidents) > 0, accidents
