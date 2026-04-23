import cv2
import mediapipe as mp
import math
import platform
import os
import time

# --- Setup MediaPipe Face Mesh ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- EAR Configuration ---
EAR_THRESHOLD = 0.21
MAX_DROWSY_FRAMES = 60
ALARM_THRESHOLD_PERCENT = 80

# --- State variables ---
drowsy_frames = 0
alarm_ringing = False
last_beep_time = 0

# --- Eye indices ---
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


def euclidean_distance(point1, point2):
    return math.sqrt((point1.x - point2.x)**2 + (point1.y - point2.y)**2)


def calculate_ear(landmarks, eye_indices):
    v1 = euclidean_distance(landmarks[eye_indices[1]], landmarks[eye_indices[5]])
    v2 = euclidean_distance(landmarks[eye_indices[2]], landmarks[eye_indices[4]])
    h = euclidean_distance(landmarks[eye_indices[0]], landmarks[eye_indices[3]])
    return (v1 + v2) / (2.0 * h)


def trigger_alarm():
    global last_beep_time
    current_time = time.time()

    if current_time - last_beep_time > 0.5:
        if platform.system() == "Windows":
            import winsound
            winsound.Beep(1000, 500)
        elif platform.system() == "Darwin":
            os.system("afplay /System/Library/Sounds/Ping.aiff &")
        else:
            print('\a')
        last_beep_time = current_time


# ===============================
# 🚨 ONLY CHANGE: PROTECT MAIN LOOP
# ===============================

def run_opencv_detector():
    """
    This function runs the original OpenCV webcam loop.
    Used ONLY when running driver.py directly.
    """
    global drowsy_frames

    cap = cv2.VideoCapture(0)

    print("Starting Driver Drowsiness Detector... Press 'q' to quit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                landmarks = face_landmarks.landmark

                left_ear = calculate_ear(landmarks, LEFT_EYE)
                right_ear = calculate_ear(landmarks, RIGHT_EYE)
                avg_ear = (left_ear + right_ear) / 2.0

                if avg_ear < EAR_THRESHOLD:
                    drowsy_frames += 1
                else:
                    drowsy_frames = max(0, drowsy_frames - 2)

                drowsiness_percentage = min(
                    100,
                    int((drowsy_frames / MAX_DROWSY_FRAMES) * 100)
                )

                if drowsiness_percentage >= ALARM_THRESHOLD_PERCENT:
                    status_text = "DANGER: WAKE UP!"
                    color = (0, 0, 255)
                    trigger_alarm()
                elif drowsiness_percentage > 40:
                    status_text = "WARNING: Getting Drowsy"
                    color = (0, 165, 255)
                else:
                    status_text = "SAFE: Alert"
                    color = (0, 255, 0)

                cv2.rectangle(frame, (10, 10), (450, 120), (0, 0, 0), -1)

                cv2.putText(frame, f"Drowsiness: {drowsiness_percentage}%",
                            (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

                cv2.putText(frame, status_text,
                            (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                for i in LEFT_EYE + RIGHT_EYE:
                    x = int(landmarks[i].x * frame.shape[1])
                    y = int(landmarks[i].y * frame.shape[0])
                    cv2.circle(frame, (x, y), 2, (255, 255, 0), -1)

        else:
            drowsy_frames = max(0, drowsy_frames - 1)

        cv2.imshow("Drowsiness Detector (Py 3.11)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ===============================
# ENTRY POINT
# ===============================
if __name__ == "__main__":
    run_opencv_detector()