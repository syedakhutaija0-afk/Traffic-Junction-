"""
Purpose: Main entry point script that executes the complete
Smart Adaptive Junction Optimization pipeline.
"""

import sys
import os
from src.simulation import run_simulation

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)


def main():
    print("=" * 60)
    print(" Smart Adaptive Junction Optimization for Mixed Traffic ")
    print("=" * 60)

    # Default video path
    video_path = os.path.join(
        "data",
        "traffic_videos",
        "sample.mp4"
    )

    # Accept video path from terminal
    if len(sys.argv) > 1:
        video_path = sys.argv[1]

    if not os.path.exists(video_path):
        print(f"ERROR: Video not found: {video_path}")
        return

    print(f"\nInitializing system with video source: {video_path}")
    print("Press 'q' in the video window to stop the simulation.\n")

    run_simulation(video_path)


if __name__ == "__main__":
    main()