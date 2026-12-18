"""
signal_optimizer.py

Purpose: Optimize dynamic signal timing based on real-time traffic data load.
"""

def optimize_signals(lane_loads, pollution_level="LOW", fog_detected=False, em_lanes=None):
    """
    Calculates dynamic green signal times for all lanes using the proportion of traffic load.
    Formula: GreenTime = BaseTime + (LaneLoad / TotalLoad) * CycleTime
    BaseTime = 10s, CycleTime = 85s if fog else 60s
    If pollution_level is "HIGH", gives the most congested lane extra green time to reduce emissions.
    Returns a dictionary of optimized green signal times in seconds for each lane.
    """
    base_time = 10
    cycle_time = 85 if fog_detected else 60
    
    if em_lanes is None:
        em_lanes = []
    
    total_load = sum(lane_loads.values())
    
    optimized_times = {}
    
    max_lane = None
    if lane_loads:
        max_lane = max(lane_loads, key=lane_loads.get)
    
    for lane_id, load in lane_loads.items():
        if total_load == 0:
            # If there is absolutely zero traffic, distribute the time equally
            green_time = base_time + (cycle_time / len(lane_loads))
        else:
            # Compute proportional green time based on the structural load of that lane
            green_time = base_time + (load / total_load) * cycle_time
            
        # Add a feature: If pollution is HIGH, increase green signal time for congested lane 
        # to reduce vehicle idle time.
        if pollution_level == "HIGH" and lane_id == max_lane and load > 0:
            green_time += 15
            
        # Trigger massive signal flush explicitly targeting active Emergency lanes
        if lane_id in em_lanes:
            green_time += 25
            
        # Round the result to 2 decimal places for cleaner output
        optimized_times[lane_id] = round(green_time, 2)
        
    return optimized_times
