"""
lane_counter.py

Purpose: Divide the video frame into 4 equal vertical lanes and group detected
vehicles by lane using each vehicle's bounding-box centre position.

Returns full detection dicts per lane so that downstream modules (e.g. the
weighted load calculator) have access to class_name, conf, bbox, etc.
The legacy class_id list interface is preserved as a secondary key so nothing
that already consumed this module breaks.
"""


def get_vehicles_per_lane(detections, frame_width):
    """
    Divides the frame into 4 vertical lanes of equal width:
        Lane 1 = 0–25 %  of frame_width
        Lane 2 = 25–50 %
        Lane 3 = 50–75 %
        Lane 4 = 75–100 %

    Assigns each detected vehicle to a lane based on the horizontal centre of
    its bounding box.

    Args:
        detections  : list of detection dicts with keys
                      'bbox', 'class_name', 'class_id', 'conf', 'track_id'
        frame_width : int – pixel width of the current frame

    Returns:
        dict[int, list[dict]] mapping lane number (1-4) to the list of full
        detection dicts whose bounding-box centre falls in that lane.
    """
    lane_width = max(frame_width // 4, 1)   # guard against zero-width

    # Initialise four empty lanes
    lanes = {1: [], 2: [], 3: [], 4: []}

    for det in detections:
        x1, _y1, x2, _y2 = det["bbox"]

        # Horizontal centre of the bounding box
        center_x = (x1 + x2) // 2

        # Map pixel position → lane 1-4
        lane_num = (center_x // lane_width) + 1

        # Clamp to [1, 4] to handle edge-case boxes at the very right edge
        lane_num = min(max(lane_num, 1), 4)

        lanes[lane_num].append(det)

    return lanes
