import numpy as np
import cv2
from collections import deque

class ActionRecognizer:
    def __init__(self, sequence_length=16):
        self.sequence_length = sequence_length
        self.frame_sequences = {}
        self.actions = ['standing', 'walking', 'running', 'sitting', 'unknown']
        
    def recognize(self, frame, tracked_objects):
        actions = {}
        
        for obj_id, obj_data in tracked_objects.items():
            bbox = obj_data.get('bbox')
            if bbox is None:
                continue
            
            x1, y1, x2, y2 = map(int, bbox)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            
            if x2 <= x1 or y2 <= y1:
                continue
            
            person_crop = frame[y1:y2, x1:x2]
            if person_crop.size == 0:
                continue
            
            if obj_id not in self.frame_sequences:
                self.frame_sequences[obj_id] = deque(maxlen=self.sequence_length)
            
            resized = cv2.resize(person_crop, (64, 64))
            normalized = resized.astype(np.float32) / 255.0
            self.frame_sequences[obj_id].append(normalized)
        
        for obj_id in list(self.frame_sequences.keys()):
            if obj_id not in tracked_objects:
                del self.frame_sequences[obj_id]
                continue
            
            sequence = list(self.frame_sequences[obj_id])
            if len(sequence) < 5:
                actions[obj_id] = 'unknown'
                continue
            
            action = self._classify_action(sequence, tracked_objects[obj_id])
            actions[obj_id] = action
        
        return actions
    
    def _classify_action(self, sequence, obj_data):
        trajectory = obj_data.get('trajectory', [])
        speed = obj_data.get('speed', 0)
        total_distance = obj_data.get('total_distance', 0)
        trajectory_length = len(trajectory)
        
        if trajectory_length < 2:
            return 'standing'
        
        recent_positions = trajectory[-5:] if len(trajectory) >= 5 else trajectory
        
        movement_pattern = self._analyze_movement(recent_positions)
        
        if speed > 15:
            return 'running'
        elif speed > 5:
            return 'walking'
        elif speed < 1 and total_distance < 50:
            bbox = obj_data.get('bbox')
            if bbox:
                x1, y1, x2, y2 = bbox
                height = y2 - y1
                width = x2 - x1
                aspect_ratio = width / height if height > 0 else 0
                if aspect_ratio > 0.6:
                    return 'sitting'
            return 'standing'
        elif movement_pattern == 'slow':
            return 'walking'
        elif movement_pattern == 'fast':
            return 'running'
        
        return 'walking'
    
    def _analyze_movement(self, positions):
        if len(positions) < 2:
            return 'stationary'
        
        displacements = []
        for i in range(1, len(positions)):
            dx = positions[i][0] - positions[i-1][0]
            dy = positions[i][1] - positions[i-1][1]
            dist = np.sqrt(dx**2 + dy**2)
            displacements.append(dist)
        
        avg_displacement = np.mean(displacements)
        std_displacement = np.std(displacements)
        
        if avg_displacement < 2:
            return 'stationary'
        elif std_displacement / avg_displacement > 0.5:
            return 'irregular'
        elif avg_displacement < 10:
            return 'slow'
        else:
            return 'fast'
