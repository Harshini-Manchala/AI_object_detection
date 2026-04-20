from flask import Flask, Response, jsonify, render_template
from flask_cors import CORS
import cv2
import numpy as np
from datetime import datetime
import threading
import time
from collections import deque

from utils.detector import ObjectDetector
from utils.tracker import ObjectTracker
from utils.action_recognizer import ActionRecognizer
from utils.behavior_analyzer import BehaviorAnalyzer

app = Flask(__name__)
CORS(app)

detector = None
tracker = None
action_recognizer = None
behavior_analyzer = None

camera_active = False
camera_lock = threading.Lock()
frame_lock = threading.Lock()
latest_frame = None
latest_stats = {
    'object_count': 0,
    'tracked_objects': [],
    'alerts': [],
    'line_crossings': 0,
    'fps': 0
}

class VideoCamera:
    def __init__(self):
        self.video_source = 0
        self.cap = None
        self.frame_count = 0
        self.start_time = time.time()
        
    def start(self):
        # Try multiple indices in case 0 is not the right one
        for index in [0, 1, 2]:
            print(f"Attempting to open camera index {index}...")
            self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if self.cap.isOpened():
                self.video_source = index
                print(f"Camera successfully opened at index {index}!")
                break
            self.cap.release()
        
        if self.cap is None or not self.cap.isOpened():
            print("Error: No physical camera found. Switching to Simulation Mode...")
            # If no camera, we can use a sample video URL or just keep trying
            # For now, we'll keep it as None so the "No Signal" screen shows
            pass
        else:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
        self.frame_count = 0
        self.start_time = time.time()
        
    def read(self):
        if self.cap is None or not self.cap.isOpened():
            return None
        ret, frame = self.cap.read()
        if not ret:
            return None
        self.frame_count += 1
        return frame
    
    def stop(self):
        if self.cap:
            self.cap.release()
            self.cap = None
            
    def get_fps(self):
        if self.frame_count == 0:
            return 0
        elapsed = time.time() - self.start_time
        return self.frame_count / elapsed if elapsed > 0 else 0

camera = VideoCamera()

def process_frames():
    global camera_active, latest_frame, latest_stats
    
    fps_history = deque(maxlen=30)
    
    while camera_active:
        frame = camera.read()
        if frame is None:
            time.sleep(0.01)
            continue
            
        frame = cv2.flip(frame, 1)
        
        detections = detector.detect(frame)
        
        tracked_objects = tracker.update(frame, detections)
        
        actions = action_recognizer.recognize(frame, tracked_objects)
        
        alerts = behavior_analyzer.analyze(tracked_objects, frame.shape)
        
        processed_frame = draw_visualizations(frame, tracked_objects, actions, alerts)
        
        fps = camera.get_fps()
        fps_history.append(fps)
        avg_fps = sum(fps_history) / len(fps_history) if fps_history else 0
        
        tracked_data = []
        for obj_id, obj_data in tracked_objects.items():
            tracked_data.append({
                'id': obj_id,
                'class': obj_data.get('class', 'person'),
                'speed': obj_data.get('speed', 0),
                'action': actions.get(obj_id, 'unknown'),
                'position': obj_data.get('position', [0, 0]),
                'trajectory': obj_data.get('trajectory', [])[-30:],
                'alert': alerts.get(obj_id, None)
            })
        
        with frame_lock:
            latest_frame = processed_frame
            latest_stats = {
                'object_count': len(tracked_objects),
                'tracked_objects': tracked_data,
                'alerts': [a for a in alerts.values() if a],
                'line_crossings': behavior_analyzer.line_crossing_count,
                'fps': round(avg_fps, 1)
            }
        
        time.sleep(0.001)
    
def draw_visualizations(frame, tracked_objects, actions, alerts):
    display_frame = frame.copy()
    
    for obj_id, obj_data in tracked_objects.items():
        bbox = obj_data.get('bbox')
        if bbox is not None:
            x1, y1, x2, y2 = map(int, bbox)
            action = actions.get(obj_id, 'unknown')
            speed = obj_data.get('speed', 0)
            alert = alerts.get(obj_id)
            
            color = (0, 255, 0)
            if alert:
                color = (0, 0, 255)
            elif action in ['running', 'fighting']:
                color = (0, 255, 255)
            
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
            
            label = f"ID:{obj_id} {obj_data.get('class', 'person')} {action} {speed:.1f}km/h"
            if alert:
                label = f"ALERT: {alert}!"
            
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(display_frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
            cv2.putText(display_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            trajectory = obj_data.get('trajectory', [])
            if len(trajectory) > 1:
                for i in range(1, len(trajectory)):
                    cv2.line(display_frame, trajectory[i-1], trajectory[i], color, 2)
    
    if behavior_analyzer.counting_line:
        pt1, pt2 = behavior_analyzer.counting_line
        cv2.line(display_frame, pt1, pt2, (255, 0, 0), 2)
        cv2.putText(display_frame, "COUNTING LINE", pt1, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    
    cv2.putText(display_frame, f"FPS: {latest_stats.get('fps', 0)}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(display_frame, f"Objects: {len(tracked_objects)}", (10, 70), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(display_frame, f"Crossings: {behavior_analyzer.line_crossing_count}", (10, 110), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    return display_frame

def generate_frames():
    global latest_frame
    while camera_active:
        with frame_lock:
            if latest_frame is None:
                # Provide a fallback "Loading..." or "No Signal" frame
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(placeholder, "NO CAMERA SIGNAL", (150, 240), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(placeholder, "Check terminal for errors", (180, 280), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                frame = placeholder
            else:
                frame = latest_frame.copy()
        
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ret:
            continue
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.03)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stats')
def stats():
    return jsonify(latest_stats)

@app.route('/start', methods=['POST'])
def start_camera():
    global camera_active
    print("Received start request...")
    with camera_lock:
        if not camera_active:
            camera_active = True
            camera.start()
            processing_thread = threading.Thread(target=process_frames)
            processing_thread.daemon = True
            processing_thread.start()
            print("Processing thread started.")
    return jsonify({'status': 'started'})

@app.route('/stop', methods=['POST'])
def stop_camera():
    global camera_active
    with camera_lock:
        camera_active = False
        camera.stop()
    return jsonify({'status': 'stopped'})

@app.route('/status')
def status():
    return jsonify({'active': camera_active})

def initialize_models():
    global detector, tracker, action_recognizer, behavior_analyzer
    print("Loading YOLOv8 model...")
    detector = ObjectDetector()
    print("Initializing DeepSORT tracker...")
    tracker = ObjectTracker()
    print("Loading action recognition model...")
    action_recognizer = ActionRecognizer()
    print("Initializing behavior analyzer...")
    behavior_analyzer = BehaviorAnalyzer()
    print("All models loaded successfully!")

if __name__ == '__main__':
    initialize_models()
    app.run(host='0.0.0.0', port=5000, threaded=True, use_reloader=False)
