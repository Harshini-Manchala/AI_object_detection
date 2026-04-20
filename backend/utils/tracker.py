import numpy as np
from collections import deque
import time

class ObjectTracker:
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracked_objects = {}
        self.next_id = 1
        self.frame_count = 0
        
    def update(self, frame, detections):
        self.frame_count += 1
        current_tracks = {}
        
        if len(self.tracked_objects) == 0:
            for det in detections:
                obj_id = self.next_id
                self.next_id += 1
                current_tracks[obj_id] = self._create_track(obj_id, det, frame.shape)
        else:
            matched, unmatched_dets, unmatched_tracks = self._associate(detections)
            
            for det_idx, track_id in matched:
                det = detections[det_idx]
                track = self.tracked_objects[track_id]
                self._update_track(track, det, frame.shape)
                current_tracks[track_id] = track
            
            for det_idx in unmatched_dets:
                obj_id = self.next_id
                self.next_id += 1
                current_tracks[obj_id] = self._create_track(obj_id, detections[det_idx], frame.shape)
            
            for track_id in unmatched_tracks:
                track = self.tracked_objects[track_id]
                track['age'] += 1
                if track['age'] < self.max_age:
                    current_tracks[track_id] = track
        
        self.tracked_objects = current_tracks
        return current_tracks
    
    def _create_track(self, obj_id, detection, frame_shape):
        bbox = detection['bbox']
        centroid = self._get_centroid(bbox)
        return {
            'id': obj_id,
            'bbox': bbox,
            'class': detection['class_name'],
            'class_id': detection['class_id'],
            'confidence': detection['confidence'],
            'centroid': centroid,
            'position': list(centroid),
            'trajectory': deque(maxlen=60),
            'trajectory': deque([centroid], maxlen=60),
            'speed': 0,
            'prev_centroid': centroid,
            'last_update': time.time(),
            'age': 0,
            'total_distance': 0,
            'frame_history': deque(maxlen=30)
        }
    
    def _update_track(self, track, detection, frame_shape):
        track['bbox'] = detection['bbox']
        track['confidence'] = detection['confidence']
        new_centroid = self._get_centroid(detection['bbox'])
        old_centroid = track['centroid']
        
        distance = np.sqrt((new_centroid[0] - old_centroid[0])**2 + 
                          (new_centroid[1] - old_centroid[1])**2)
        track['trajectory'].append(new_centroid)
        track['frame_history'].append({
            'centroid': new_centroid,
            'bbox': detection['bbox'],
            'frame': self.frame_count
        })
        
        elapsed = time.time() - track['last_update']
        if elapsed > 0:
            pixels_per_second = distance / elapsed
            pixels_per_meter = 100
            speed_ms = pixels_per_second / pixels_per_meter
            speed_kmh = speed_ms * 3.6
            track['speed'] = speed_kmh
        
        track['total_distance'] += distance
        track['centroid'] = new_centroid
        track['position'] = list(new_centroid)
        track['prev_centroid'] = old_centroid
        track['last_update'] = time.time()
        track['age'] = 0
    
    def _get_centroid(self, bbox):
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    def _calculate_iou(self, bbox1, bbox2):
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2
        
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        
        bbox1_area = (x1_max - x1_min) * (y1_max - y1_min)
        bbox2_area = (x2_max - x2_min) * (y2_max - y2_min)
        
        union_area = bbox1_area + bbox2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def _associate(self, detections):
        if len(self.tracked_objects) == 0:
            return [], list(range(len(detections))), []
        
        track_ids = list(self.tracked_objects.keys())
        track_bboxes = [self.tracked_objects[tid]['bbox'] for tid in track_ids]
        det_bboxes = [det['bbox'] for det in detections]
        
        iou_matrix = np.zeros((len(track_ids), len(detections)))
        for i, track_bbox in enumerate(track_bboxes):
            for j, det_bbox in enumerate(det_bboxes):
                iou_matrix[i, j] = self._calculate_iou(track_bbox, det_bbox)
        
        matched_indices = []
        unmatched_detections = list(range(len(detections)))
        unmatched_tracks = list(range(len(track_ids)))
        
        for i in range(len(track_ids)):
            if len(unmatched_detections) == 0:
                unmatched_tracks = list(range(i, len(track_ids)))
                break
            
            max_iou_idx = np.argmax(iou_matrix[i, unmatched_detections])
            max_iou_det = unmatched_detections[max_iou_idx]
            max_iou = iou_matrix[i, max_iou_det]
            
            if max_iou >= self.iou_threshold:
                matched_indices.append((max_iou_det, track_ids[i]))
                unmatched_detections.remove(max_iou_det)
            else:
                if i not in [m[1] for m in matched_indices]:
                    pass
        
        unmatched_tracks = [tid for i, tid in enumerate(track_ids) 
                           if i not in [m[1] for m in matched_indices]]
        
        return matched_indices, unmatched_detections, unmatched_tracks
