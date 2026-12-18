"""
emergency_detector.py

Purpose: Detect emergency vehicles (like ambulances) to grant them priority signals.
"""

def check_for_emergency(detections):
    """
    Simple placeholder logic to detect an emergency vehicle.
    Returns a boolean indicating if an emergency vehicle was detected and a status message.
    
    Note: Standard YOLOv8 COCO models don't have a specific 'ambulance' class.
    For this hackathon placeholder, if you use a custom trained model where ambulance 
    has a specific class_id (e.g., 99), this function behaves correctly.
    """
    # Assuming the ambulance is classified with ID 99 from a custom model
    AMBULANCE_CLASS_ID = 99
    q
    for det in detections:
        if det["class_id"] == AMBULANCE_CLASS_ID:
            return True, "EMERGENCY VEHICLE DETECTED! Priority green signal activated."
            
    return False, "No emergency vehicles."
