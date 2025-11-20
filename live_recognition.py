from ultralytics import YOLO
import cv2
import numpy as np

def calculate_angle(point1, point2, point3):

    a = np.array(point1)
    b = np.array(point2)  # vertex
    c = np.array(point3)
    
    
    ba = a - b
    bc = c - b
    

    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    angle = np.arccos(cosine_angle)
    
    return np.degrees(angle)

def calculate_knee_angle(hip, knee, ankle):
    if hip is None or knee is None or ankle is None:
        return None
    return calculate_angle(hip, knee, ankle)

def calculate_hip_angle(shoulder, hip, knee):
    if shoulder is None or hip is None or knee is None:
        return None
    return calculate_angle(shoulder, hip, knee)

def draw_angle_arc(frame, center, point1, point2, angle_deg, radius=50, thickness=3):
   
    center = (int(center[0]), int(center[1]))
    point1 = (int(point1[0]), int(point1[1])) #vertex
    point2 = (int(point2[0]), int(point2[1]))
    
    
    vec1 = np.array(point1) - np.array(center)
    vec2 = np.array(point2) - np.array(center)
    
    angle1 = np.degrees(np.arctan2(vec1[1], vec1[0]))
    angle2 = np.degrees(np.arctan2(vec2[1], vec2[0]))
    
    # Normalize angles 
    angle1 = angle1 % 360
    angle2 = angle2 % 360
    
    
    cv2.circle(frame, center, 10, (0, 255, 255), -1)  # Yellow filled circle
    cv2.circle(frame, center, 10, (0, 0, 0), 2)  
    
    
    triangle_pts = np.array([center, point1, point2], np.int32)
    cv2.polylines(frame, [triangle_pts], True, (255, 255, 0), 2)  # Cyan 
    return frame

def draw_body_segments(frame, shoulder, hip, knee, ankle, thickness=7):
    """
    Draw yellow lines for body segments: torso, thigh, shin (like reference image)
    """
    yellow = (0, 255, 255)  # Yellow 
    
    if shoulder is not None and hip is not None:
        cv2.line(frame, (int(shoulder[0]), int(shoulder[1])), 
                (int(hip[0]), int(hip[1])), yellow, thickness)
    
    if hip is not None and knee is not None:
        cv2.line(frame, (int(hip[0]), int(hip[1])), 
                (int(knee[0]), int(knee[1])), yellow, thickness)
    
    if knee is not None and ankle is not None:
        cv2.line(frame, (int(knee[0]), int(knee[1])), 
                (int(ankle[0]), int(ankle[1])), yellow, thickness)
    
    return frame

def get_side_visibility(left_shoulder, left_hip, left_knee, left_ankle,
                        right_shoulder, right_hip, right_knee, right_ankle):
    
    left_count = sum([left_shoulder is not None, left_hip is not None, 
                      left_knee is not None, left_ankle is not None])
    right_count = sum([right_shoulder is not None, right_hip is not None, 
                       right_knee is not None, right_ankle is not None])
    if left_count == 4 and right_count == 4:
        return 'both'
    elif left_count >= 4 and right_count < 2:
        return 'left'
    elif right_count >= 4 and left_count < 2:
        return 'right'
    elif left_count > right_count:
        return 'left'
    elif right_count > left_count:
        return 'right'
    else:
        return 'both'

class SquatTracker:
    def __init__(self, lower_knee_threshold=120, ascent_threshold=170):
        self.lower_knee_threshold = lower_knee_threshold
        self.ascent_threshold = ascent_threshold
        self._in_squat = False
        self._current_min_knee = None
        self._current_min_hip = None
        self.depths = {"knee": [], "hip": []}

    def update(self, knee_angle, hip_angle):
        if knee_angle is None:
            self._reset_current()
            return 0

        if hip_angle is not None:
            if self._in_squat and (self._current_min_hip is None or hip_angle < self._current_min_hip):
                self._current_min_hip = hip_angle
        

        if self._in_squat:
            if self._current_min_knee is None or knee_angle < self._current_min_knee:
                self._current_min_knee = knee_angle

        if knee_angle <= self.lower_knee_threshold:
            self._in_squat = True
            if self._current_min_knee is None or knee_angle < self._current_min_knee:
                self._current_min_knee = knee_angle
            if hip_angle is not None and (self._current_min_hip is None or hip_angle < self._current_min_hip):
                self._current_min_hip = hip_angle
            return 0

        hip_ok = hip_angle is None or hip_angle >= self.ascent_threshold - 10
        if knee_angle >= self.ascent_threshold and hip_ok and self._in_squat:
            self._log_depth()
            return 1

        return 0

    def _log_depth(self):
        self._in_squat = False
        if self._current_min_knee is not None:
            self.depths["knee"].append(self._current_min_knee)
        if self._current_min_hip is not None:
            self.depths["hip"].append(self._current_min_hip)
        self._reset_current()

    def _reset_current(self):
        self._current_min_knee = None
        self._current_min_hip = None

    def average_min_knee_angle(self):
        values = self.depths["knee"]
        return sum(values) / len(values) if values else None

    def average_min_hip_angle(self):
        values = self.depths["hip"]
        return sum(values) / len(values) if values else None

# COCO keypoints  
KEYPOINTS = {
    'nose': 0,
    'left_eye': 1,
    'right_eye': 2,
    'left_ear': 3,
    'right_ear': 4,
    'left_shoulder': 5,
    'right_shoulder': 6,
    'left_elbow': 7,
    'right_elbow': 8,
    'left_wrist': 9,
    'right_wrist': 10,
    'left_hip': 11,
    'right_hip': 12,
    'left_knee': 13,
    'right_knee': 14,
    'left_ankle': 15,
    'right_ankle': 16
}

def main():
    
    model = YOLO('yolo11n-pose.pt')
    
    
    cap = cv2.VideoCapture(0)      
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) if cap.get(cv2.CAP_PROP_FPS) > 0 else 30
    
    print("Starting live human detection...")
    print(f"Webcam: {width}x{height} @ {fps} fps")
    print("Press 'q' to quit")
    
    
    squat_count = 0
    squat_tracker = SquatTracker()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        
        
        frame = cv2.flip(frame, 1)
        
        
        results = model.track(frame, persist=True, verbose=False)
        
        
        if results[0].keypoints is not None and len(results[0].keypoints.data) > 0:
            keypoints = results[0].keypoints.data[0].cpu().numpy()  
            
            # (x, y, confidence)
            left_hip = keypoints[KEYPOINTS['left_hip']][:2] if keypoints[KEYPOINTS['left_hip']][2] > 0.3 else None
            right_hip = keypoints[KEYPOINTS['right_hip']][:2] if keypoints[KEYPOINTS['right_hip']][2] > 0.3 else None
            left_knee = keypoints[KEYPOINTS['left_knee']][:2] if keypoints[KEYPOINTS['left_knee']][2] > 0.3 else None
            right_knee = keypoints[KEYPOINTS['right_knee']][:2] if keypoints[KEYPOINTS['right_knee']][2] > 0.3 else None
            left_ankle = keypoints[KEYPOINTS['left_ankle']][:2] if keypoints[KEYPOINTS['left_ankle']][2] > 0.3 else None
            right_ankle = keypoints[KEYPOINTS['right_ankle']][:2] if keypoints[KEYPOINTS['right_ankle']][2] > 0.3 else None
            left_shoulder = keypoints[KEYPOINTS['left_shoulder']][:2] if keypoints[KEYPOINTS['left_shoulder']][2] > 0.3 else None
            right_shoulder = keypoints[KEYPOINTS['right_shoulder']][:2] if keypoints[KEYPOINTS['right_shoulder']][2] > 0.3 else None
            
            
            left_knee_angle = calculate_knee_angle(left_hip, left_knee, left_ankle)
            right_knee_angle = calculate_knee_angle(right_hip, right_knee, right_ankle)
            left_hip_angle = calculate_hip_angle(left_shoulder, left_hip, left_knee)
            right_hip_angle = calculate_hip_angle(right_shoulder, right_hip, right_knee)
            
            # Average angles for both legs
            avg_knee_angle = None
            if left_knee_angle is not None and right_knee_angle is not None:
                avg_knee_angle = (left_knee_angle + right_knee_angle) / 2
            elif left_knee_angle is not None:
                avg_knee_angle = left_knee_angle
            elif right_knee_angle is not None:
                avg_knee_angle = right_knee_angle
            
            avg_hip_angle = None
            if left_hip_angle is not None and right_hip_angle is not None:
                avg_hip_angle = (left_hip_angle + right_hip_angle) / 2
            elif left_hip_angle is not None:
                avg_hip_angle = left_hip_angle
            elif right_hip_angle is not None:
                avg_hip_angle = right_hip_angle
            
            
            side_visibility = get_side_visibility(left_shoulder, left_hip, left_knee, left_ankle,
                                                  right_shoulder, right_hip, right_knee, right_ankle)
            
            
            annotated_frame = frame.copy()

            # squat tracking
            squat_increment = 0
            squat_phase = "WAITING"
            if avg_knee_angle is not None:
                squat_increment = squat_tracker.update(avg_knee_angle, avg_hip_angle)
                if avg_knee_angle <= 130:
                    squat_phase = "DOWN"
                elif avg_knee_angle >= 170:
                    squat_phase = "UP"
                else:
                    squat_phase = "TRANSITION"

            if squat_increment == 1:
                squat_count += 1
            
            
            if side_visibility in ['left', 'both']:
                if left_shoulder is not None and left_hip is not None:
                    draw_body_segments(annotated_frame, left_shoulder, left_hip, left_knee, left_ankle, thickness=5)
                
            if side_visibility in ['right', 'both']:
                if right_shoulder is not None and right_hip is not None:
                    draw_body_segments(annotated_frame, right_shoulder, right_hip, right_knee, right_ankle, thickness=5)
                
            
            if side_visibility in ['left', 'both']:
                # Left knee angle
                if left_knee_angle is not None and left_hip is not None and left_knee is not None and left_ankle is not None:
                    draw_angle_arc(annotated_frame, left_knee, left_hip, left_ankle, left_knee_angle, 
                                  radius=60, thickness=3)
                    
                    text_pos = (int(left_knee[0]) + 70, int(left_knee[1]))
                    cv2.putText(annotated_frame, f'{left_knee_angle:.0f}°', 
                               text_pos, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4)
                    cv2.putText(annotated_frame, f'{left_knee_angle:.0f}°', 
                               text_pos, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

                
            if side_visibility in ['right', 'both']:
                # Right knee angle
                if right_knee_angle is not None and right_hip is not None and right_knee is not None and right_ankle is not None:
                    draw_angle_arc(annotated_frame, right_knee, right_hip, right_ankle, right_knee_angle, 
                                  radius=60, thickness=3)
                    
                    text_pos = (int(right_knee[0]) + 70, int(right_knee[1]))
                    cv2.putText(annotated_frame, f'{right_knee_angle:.0f}°', 
                               text_pos, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4)
                    cv2.putText(annotated_frame, f'{right_knee_angle:.0f}°', 
                               text_pos, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                    
                
            
            keypoint_color = (0, 255, 255)  # Yellow
            if side_visibility in ['left', 'both']:
                if left_hip is not None:
                    cv2.circle(annotated_frame, (int(left_hip[0]), int(left_hip[1])), 6, keypoint_color, -1)
                if left_knee is not None:
                    cv2.circle(annotated_frame, (int(left_knee[0]), int(left_knee[1])), 6, keypoint_color, -1)
                if left_ankle is not None:
                    cv2.circle(annotated_frame, (int(left_ankle[0]), int(left_ankle[1])), 6, keypoint_color, -1)
            
            if side_visibility in ['right', 'both']:
                if right_hip is not None:
                    cv2.circle(annotated_frame, (int(right_hip[0]), int(right_hip[1])), 6, keypoint_color, -1)
                if right_knee is not None:
                    cv2.circle(annotated_frame, (int(right_knee[0]), int(right_knee[1])), 6, keypoint_color, -1)
                if right_ankle is not None:
                    cv2.circle(annotated_frame, (int(right_ankle[0]), int(right_ankle[1])), 6, keypoint_color, -1)
            
            hud_lines = []
            if avg_knee_angle is not None:
                hud_lines.append(f'Knee: {avg_knee_angle:.1f}°')
            else:
                hud_lines.append('Knee: --')

            if avg_hip_angle is not None:
                hud_lines.append(f'Hip: {avg_hip_angle:.1f}°')
            else:
                hud_lines.append('Hip: --')
            hud_lines.append(f'Squats: {squat_count}')
            hud_lines.append(f'Phase: {squat_phase}')

            hud_x, hud_y = 10, 20
            line_height = 35
            box_padding = 15
            box_width = 260
            box_height = line_height * len(hud_lines) + box_padding

            cv2.rectangle(annotated_frame,
                          (hud_x, hud_y),
                          (hud_x + box_width, hud_y + box_height),
                          (0, 0, 0), -1)
            cv2.rectangle(annotated_frame,
                          (hud_x, hud_y),
                          (hud_x + box_width, hud_y + box_height),
                          (50, 200, 255), 2)

            for idx, text in enumerate(hud_lines):
                text_pos = (hud_x + 15, hud_y + 30 + idx * line_height)
                cv2.putText(annotated_frame, text,
                            text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            
            status_y = hud_y + box_height + 40
            cv2.putText(annotated_frame, 'HUMAN DETECTED', 
                       (hud_x + 5, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
            cv2.putText(annotated_frame, 'HUMAN DETECTED', 
                       (hud_x + 5, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            
            cv2.imshow('Live Human Detection', annotated_frame)
        
        else:
            
            cv2.putText(frame, 'No Human Detected', 
                       (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4)
            cv2.putText(frame, 'No Human Detected', 
                       (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            cv2.imshow('Live Human Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("\nLive detection stopped.")
    print(f'SQUAT COUNT: {squat_count}')
    avg_min_angle = squat_tracker.average_min_knee_angle()
    avg_min_hip_angle = squat_tracker.average_min_hip_angle()
    if avg_min_angle is not None:
        print(f'Average minimal knee angle: {avg_min_angle:.1f}°')
    else:
        print('Average minimal knee angle: N/A')
    if avg_min_hip_angle is not None:
        print(f'Average minimal hip angle: {avg_min_hip_angle:.1f}°')
    else:
        print('Average minimal hip angle: N/A')
if __name__ == "__main__":
    main()

