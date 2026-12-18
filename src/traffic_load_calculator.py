"""
traffic_load_calculator.py

Purpose: Compute a weighted, temporally-smoothed traffic load value for each
lane every frame.

Weighting:
    car        = 1.0
    motorcycle = 0.5
    bus        = 3.0
    truck      = 3.0
    ambulance  = 2.0   (also matched as AMBULANCE sentinel from emergency module)
    fire_truck = 2.0   (also matched as FIRE_TRUCK sentinel)

Stability:
    An Exponential Moving Average (EMA) is applied per lane across frames to
    suppress transient mis-detection spikes without introducing noticeable lag.
    Alpha = 0.4 → new frame contributes 40 %, history contributes 60 %.
    Set alpha = 1.0 to disable smoothing and get raw per-frame loads.
"""

# ---------------------------------------------------------------------------
# Vehicle-type weight table (class_name lowercase → load units)
# ---------------------------------------------------------------------------
VEHICLE_WEIGHTS = {
    "car":        1.0,
    "motorcycle": 0.5,
    "bus":        3.0,
    "truck":      3.0,
    "ambulance":  2.0,
    "ambulance":  2.0,   # normalised lower-case alias
    "fire_truck": 2.0,
}

# Sentinel names produced by emergency_vehicle_detection (uppercase)
_SENTINEL_MAP = {
    "AMBULANCE":  "ambulance",
    "FIRE_TRUCK": "fire_truck",
}

# EMA smoothing factor: 0 < alpha ≤ 1
# Lower alpha = smoother but slower to react; higher = more responsive.
EMA_ALPHA = 0.7

# Module-level EMA state – persists across frames (reset on import/restart)
_ema_loads = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}


def _weight_for(class_name: str) -> float:
    """Return the load weight for a given class name string."""
    # Normalise uppercase sentinels → canonical key
    normalised = _SENTINEL_MAP.get(class_name, class_name).lower()
    return VEHICLE_WEIGHTS.get(normalised, 1.0)   # unknown → treat as car


def calculate_lane_loads(lanes_vehicles: dict) -> dict:
    """
    Calculate weighted, EMA-smoothed traffic loads per lane.

    Args:
        lanes_vehicles : dict[int, list] – output from get_vehicles_per_lane().
                         Each value is a list of full detection dicts (preferred)
                         OR a list of raw class_id integers (legacy fallback).

    Returns:
        dict[int, float] – lane_id → smoothed load value, rounded to 2 d.p.
        Structure: {1: load1, 2: load2, 3: load3, 4: load4}
    """
    global _ema_loads

    raw_loads = {}

    for lane_id, vehicles in lanes_vehicles.items():
        raw = 0.0
        for v in vehicles:
            if isinstance(v, dict):
                # Full detection dict – preferred path
                raw += _weight_for(v.get("class_name", "car"))
            else:
                # Legacy fallback: v is a COCO class_id integer
                # Map common COCO IDs to weights directly
                _LEGACY_WEIGHTS = {2: 1.0, 3: 0.5, 5: 3.0, 7: 3.0,
                                   8: 2.0, 9: 2.0}
                raw += _LEGACY_WEIGHTS.get(int(v), 1.0)
        raw_loads[lane_id] = raw

    # Apply per-lane EMA smoothing
    smoothed = {}
    for lane_id in range(1, 5):
        raw = raw_loads.get(lane_id, 0.0)
        prev = _ema_loads.get(lane_id, 0.0)
        ema = EMA_ALPHA * raw + (1.0 - EMA_ALPHA) * prev
        _ema_loads[lane_id] = ema
        smoothed[lane_id] = round(ema, 2)

    return smoothed


def reset_ema():
    """Reset the EMA state (useful for tests or on new video load)."""
    global _ema_loads
    _ema_loads = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
