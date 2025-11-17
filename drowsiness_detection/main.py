import cv2
import mediapipe as mp
import numpy as np
import pygame
import threading

# -------------------------------
# Mediapipe Face Mesh Initialization
# -------------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False,
                                  max_num_faces=1,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)

# -------------------------------
# EAR (Eye Aspect Ratio) Calculation
# -------------------------------
def euclidean_dist(pt1, pt2):
    return np.linalg.norm(np.array(pt1) - np.array(pt2))

def eye_aspect_ratio(eye_points, landmarks):
    A = euclidean_dist(landmarks[eye_points[1]], landmarks[eye_points[5]])
    B = euclidean_dist(landmarks[eye_points[2]], landmarks[eye_points[4]])
    C = euclidean_dist(landmarks[eye_points[0]], landmarks[eye_points[3]])
    ear = (A + B) / (2.0 * C)
    return ear

# -------------------------------
# Eye landmark indices (mediapipe reference)
# -------------------------------
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# -------------------------------
# Parameters
# -------------------------------
EYE_AR_THRESH = 0.25     # below this = closed
EYE_AR_CONSEC_FRAMES = 15  # frames to trigger alert
COUNTER = 0
ALARM_ON = False

# -------------------------------
# Initialize Pygame for Alarm
# -------------------------------
pygame.mixer.init()

def play_alarm():
    """Play alarm sound once."""
    pygame.mixer.music.load("alarm.mp3")
    pygame.mixer.music.play(-1)  # Loop indefinitely until stopped

def stop_alarm():
    """Stop the alarm sound."""
    if pygame.mixer.music.get_busy():
        pygame.mixer.music.stop()

# -------------------------------
# Start Video Capture
# -------------------------------
cap = cv2.VideoCapture(0)
print("🎥 Starting camera... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(frame_rgb)
    h, w = frame.shape[:2]

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark]

            left_ear = eye_aspect_ratio(LEFT_EYE, landmarks)
            right_ear = eye_aspect_ratio(RIGHT_EYE, landmarks)
            avg_ear = (left_ear + right_ear) / 2.0

            cv2.putText(frame, f"EAR: {avg_ear:.2f}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            if avg_ear < EYE_AR_THRESH:
                COUNTER += 1
                if COUNTER >= EYE_AR_CONSEC_FRAMES and not ALARM_ON:
                    ALARM_ON = True
                    threading.Thread(target=play_alarm, daemon=True).start()
                if ALARM_ON:
                    cv2.putText(frame, "🚨 DROWSINESS ALERT!", (100, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            else:
                # Reset counter and stop alarm when eyes reopen
                COUNTER = 0
                if ALARM_ON:
                    ALARM_ON = False
                    stop_alarm()

    cv2.imshow("Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------------
# Cleanup
# -------------------------------
cap.release()
stop_alarm()
cv2.destroyAllWindows()
