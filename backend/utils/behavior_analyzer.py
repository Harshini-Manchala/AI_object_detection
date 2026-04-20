import numpy as np
from collections import deque
import time

class BehaviorAnalyzer:
    def __init__(self):
        self.loitering_threshold = 300
        self.loitering_distance_threshold = 50
        self.loitering_time_threshold = 10
        self.alert_zones = []
        self.counting_line = None
        self.line_crossing_count = 0
        self.line_crossing_history = {}
        self.loitering_tracks = {}
        self.zone_alerts = {}
        
    def analyze(self, tracked_objects, frame_shape):
        alerts = {}
        
        for obj_id, obj_data in tracked_objects.items():
            alerts[obj_id] = None
            
            position = obj_data.get('position', [0, 0])
            trajectory = obj_data.get('trajectory', [])
            speed = obj_data.get('speed', 0)
            
            if self._check_loitering(obj_id, position, trajectory):
                alerts[obj_id] = 'LOITERING'
            
            if self._check_abnormal_speed(speed):
                alerts[obj_id] = 'ABNORMAL_SPEED'
            
            if self.counting_line and self._check_line_crossing(obj_id, position, trajectory):
                self.line_crossing_count += 1
            
            if self._check_zone_violation(position):
                alerts[obj_id] = 'ZONE_VIOLATION'
        
        return alerts
    
    def _check_loitering(self, obj_id, position, trajectory):
        current_time = time.time()
        
        if obj_id not in self.loitering_tracks:
            self.loitering_tracks[obj_id] = {
                'positions': deque(maxlen=100),
                'start_time': current_time,
                'last_position': position
            }
        
        track = self.loitering_tracks[obj_id]
        
        if len(trajectory) > 0:
            track['positions'].append(trajectory[-1])
        
        track['last_position'] = position
        
        elapsed_time = current_time - track['start_time']
        
        if elapsed_time > self.loitering_time_threshold:
            positions = list(track['positions'])
            if len(positions) > 10:
                total_movement = sum(
                    np.sqrt((positions[i][0] - positions[i-1][0])**2 + 
                           (positions[i][1] - positions[i-1][1])**2)
                    for i in range(1, len(positions))
                )
                
                if total_movement < self.loitering_distance_threshold:
                    return True
        
        return False
    
    def _check_abnormal_speed(self, speed):
        if speed > 50:
            return True
        return False
    
    def _check_line_crossing(self, obj_id, position, trajectory):
        if self.counting_line is None:
            return False
        
        if len(trajectory) < 2:
            return False
        
        pt1, pt2 = self.counting_line
        line_vec = np.array([pt2[0] - pt1[0], pt2[1] - pt1[1]])
        line_len = np.linalg.norm(line_vec)
        
        if line_len == 0:
            return False
        
        line_unit_vec = line_vec / line_len
        
        prev_pos = trajectory[-2] if len(trajectory) >= 2 else None
        curr_pos = trajectory[-1] if len(trajectory) >= 1 else position
        
        if prev_pos is None:
            return False
        
        prev_vec = np.array(prev_pos)
        curr_vec = np.array(curr_pos)
        
        movement_vec = curr_vec - prev_vec
        
        prev_to_line = prev_vec - np.array(pt1)
        curr_to_line = curr_vec - np.array(pt1)
        
        prev_proj = np.dot(prev_to_line, line_unit_vec)
        curr_proj = np.dot(curr_to_line, line_unit_vec)
        
        prev_dist_to_line = np.linalg.norm(prev_to_line - prev_proj * line_unit_vec)
        curr_dist_to_line = np.linalg.norm(curr_to_line - curr_proj * line_unit_vec)
        
        if obj_id not in self.line_crossing_history:
            self.line_crossing_history[obj_id] = {
                'last_proj': prev_proj,
                'crossed': False
            }
        
        history = self.line_crossing_history[obj_id]
        
        if not history['crossed']:
            if prev_proj < 0 and curr_proj >= 0:
                history['crossed'] = True
                history['last_proj'] = curr_proj
                return True
            elif prev_proj > line_len and curr_proj <= line_len:
                history['crossed'] = True
                history['last_proj'] = curr_proj
                return True
        else:
            if prev_proj >= 0 and curr_proj < 0:
                history['crossed'] = False
            elif prev_proj <= line_len and curr_proj > line_len:
                history['crossed'] = False
        
        history['last_proj'] = curr_proj
        return False
    
    def _check_zone_violation(self, position):
        if not self.alert_zones:
            return False
        
        pos = np.array(position)
        
        for zone_idx, zone in enumerate(self.alert_zones):
            if self._point_in_polygon(pos, zone):
                if zone_idx not in self.zone_alerts:
                    self.zone_alerts[zone_idx] = set()
                self.zone_alerts[zone_idx].add(time.time())
                
                if len(self.zone_alerts[zone_idx]) > 3:
                    return True
        
        return False
    
    def _point_in_polygon(self, point, polygon):
        x, y = point
        n = len(polygon)
        inside = False
        
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        
        return inside
    
    def set_counting_line(self, pt1, pt2):
        self.counting_line = (tuple(pt1), tuple(pt2))
        self.line_crossing_count = 0
        self.line_crossing_history = {}
    
    def set_alert_zones(self, zones):
        self.alert_zones = [list(zone) for zone in zones]
        self.zone_alerts = {}
    
    def reset_counters(self):
        self.line_crossing_count = 0
        self.line_crossing_history = {}
        self.loitering_tracks = {}
        self.zone_alerts = {}
