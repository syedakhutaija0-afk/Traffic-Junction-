"""
vehicle_detection.py

Purpose: Detect and track vehicles in traffic video feeds using YOLO model's built-in tracker.
"""
from ultralytics import YOLO

# Mappings for target base classes according to requirement
# Standard COCO vehicle classes + common custom-model IDs for emergency vehicles
TARGET_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

_CLASS_ALIASES = {
    "car": "car",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "bus": "bus",
    "truck": "truck",
    "ambulance": "ambulance",
    "fire_truck": "fire_truck",
    "firetruck": "fire_truck",
    "fire_engine": "fire_truck",
}


def _model_class_names(model):
    """Return model class names as an integer-keyed mapping across YOLO versions."""
    names = getattr(model, "names", {})
    if isinstance(names, dict):
        return {int(class_id): str(name) for class_id, name in names.items()}
    if isinstance(names, (list, tuple)):
        return {class_id: str(name) for class_id, name in enumerate(names)}
    return {}


def get_vehicle_class_ids(model):
    """Select vehicle and emergency classes by label, not assumed custom COCO IDs."""
    class_names = _model_class_names(model)
    detected_ids = [
        class_id
        for class_id, name in class_names.items()
        if name.strip().lower().replace(" ", "").replace("-", "_") in _CLASS_ALIASES
    ]
    return sorted(detected_ids or TARGET_CLASSES)

def load_model(weights_path="models/yolo_model/yolov8n.pt"):
    """Loads the YOLO model"""
    return YOLO(weights_path)


def detect_vehicles(frame, model, results=None):
    """
    Detects and tracks vehicles. Limits outputs to TARGET_CLASSES dictionary.
    Args:
        frame: The image/frame to process.
        model: The YOLO model object.
        results: Optional pre-computed YOLO tracking results to avoid redundant calls.
    Returns a list of dicts containing bbox, class_name, conf, and class_id, track_id.
    """
    if results is None:
        # Fallback if results aren't passed from simulation.py
        # Use a lower confidence threshold (0.25) for better recall on small vehicles
        results = model.track(frame, persist=True, conf=0.25, verbose=False)
    
    detections = []
    model_names = _model_class_names(model)
    
    for result in results:
        boxes = result.boxes
        # Skip frames with no detections at all
        if boxes is None or len(boxes) == 0:
            continue
            
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].cpu().item())
            
            raw_name = model_names.get(cls_id, "").strip().lower().replace(" ", "").replace("-", "_")
            class_name = _CLASS_ALIASES.get(raw_name)
            if class_name is None and not model_names:
                class_name = TARGET_CLASSES.get(cls_id)
            if class_name:
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                conf = boxes.conf[i].cpu().item()
                # Tracker IDs may be None on the very first frame or after an ID reset.
                # Fall back to -1 so the detection is still counted in lane loads.
                if boxes.id is not None:
                    track_id = int(boxes.id[i].cpu().item())
                else:
                    track_id = -1
                detections.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "class_name": class_name,
                    "conf": conf,
                    "class_id": cls_id,
                    "track_id": track_id
                })
                
    return detections
