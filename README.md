# AI-Based Smart Surveillance System

Real-time video surveillance system with object detection, tracking, behavior analysis, and action recognition.

## System Architecture

- **Backend**: Flask + OpenCV + YOLOv8 + DeepSORT
- **Frontend**: React.js
- **Communication**: MJPEG Streaming + REST API

## Project Structure

```
project/
├── backend/
│   ├── app.py                  # Flask application
│   ├── requirements.txt        # Python dependencies
│   └── utils/
│       ├── detector.py        # YOLOv8 object detection
│       ├── tracker.py          # DeepSORT tracking
│       ├── action_recognizer.py # Action recognition
│       └── behavior_analyzer.py # Behavior analysis & alerts
├── frontend/
│   ├── package.json            # Node dependencies
│   ├── public/
│   │   └── index.html
│   └── src/
│       ├── App.js             # Main React component
│       ├── App.css            # Styles
│       └── index.js           # Entry point
└── README.md                   # This file
```

## Installation Steps

### Prerequisites

- Python 3.8+ (Compatible with Python 3.12)
- Node.js 16+
- Webcam or video file
- NVIDIA GPU (optional, for faster processing)

### Backend Setup

1. Navigate to backend directory:
```bash
cd backend
```

2. Create virtual environment:
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

3. Install Python dependencies:
```bash
pip install -r requirements.txt
```

4. Run the backend server:
```bash
python app.py
```

The backend will start on `http://localhost:5000`

### Frontend Setup

1. Navigate to frontend directory:
```bash
cd frontend
```

2. Install Node dependencies:
```bash
npm install
```

3. Start the React development server:
```bash
npm start
```

The frontend will start on `http://localhost:3000`

## Usage

1. Start the backend server (port 5000)
2. Start the frontend application (port 3000)
3. Open `http://localhost:3000` in your browser
4. Click "Start Camera" to begin surveillance
5. View real-time detection, tracking, and action recognition

## Features

### Object Detection
- YOLOv8 pretrained on COCO dataset
- Detects: persons, vehicles, animals, and common objects
- Configurable confidence threshold

### Multi-Object Tracking
- DeepSORT algorithm implementation
- Unique ID assignment per object
- Persistent tracking across frames

### Action Recognition
- Classification: walking, running, sitting, standing
- Motion analysis using trajectory patterns
- Speed-based classification

### Behavior Analysis
- Loitering detection
- Line crossing counter
- Zone-based alerts
- Abnormal speed detection

## API Endpoints

- `GET /` - Main page
- `GET /video` - MJPEG video stream
- `GET /stats` - Current statistics
- `POST /start` - Start camera
- `POST /stop` - Stop camera
- `GET /status` - Camera status

## Performance Notes

- Uses YOLOv8n (nano) for fastest inference
- Target: 20-30 FPS on CPU
- Target: 30+ FPS on GPU
- MJPEG streaming at 30 FPS max
