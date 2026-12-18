# AI Junction Optimizer

AI-driven traffic management system for mixed urban intersections. This project combines computer vision, historical traffic analysis, and real-time dashboard monitoring to optimize junction control and improve safety, pollution tracking, and emergency vehicle awareness.

## Features

- Real-time traffic simulation and signal optimization
- Vehicle, pedestrian, fog, and emergency vehicle detection using computer vision
- Historical load, pollution, and event logging
- Streamlit dashboard for monitoring traffic trends and KPI metrics

## Project Structure

- `run.py` - Main simulation entry point for the adaptive junction optimizer.
- `dashboard.py` - Streamlit dashboard to visualize traffic status and analytics.
- `dashboard/app.py` - Alternative dashboard implementation with summarized analytics.
- `src/` - Core detection, analysis, and optimization modules.
- `data/` - Sample event logs and traffic data used by the dashboard.
- `models/yolo_model/` - Pre-trained YOLO model for vehicle and object detection.

## Requirements

Install the dependencies listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Usage

### Run the simulation

```bash
python run.py
```

Optionally pass a video file path to `run.py`:

```bash
python run.py data/traffic_videos/sample.mp4
```

### Start the dashboard

```bash
python -m streamlit run dashboard.py
```

Open the local URL shown by Streamlit (usually `http://localhost:8501`).

## Notes

- `dashboard.py` loads CSV logs from the `data/` folder and updates metrics dynamically.
- If the dashboard shows no data, verify that the CSV files exist and have valid headers.
- The `run.py` simulation uses the `src/simulation.py` module to process traffic video input.

## Contact

For development or troubleshooting, inspect the `src/` package and the dashboard source in `dashboard.py` and `dashboard/app.py`.
