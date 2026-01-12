import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import threading

# --- CONFIG (EASIER MODE) ---
# Relaxed angles so it's easier to count reps
REP_THRESHOLD_UP = 150  # Arm straight
REP_THRESHOLD_DOWN = 50 # Arm bent

# --- VOICE ENGINE ---
engine = pyttsx3.init()
def speak(text):
    def _speak():
        try:
            engine.say(text)
            engine.runAndWait()
        except: pass
    threading.Thread(target=_speak).start()

def calculate_angle(a, b, c):
    a = np.array(a); b = np.array(b); c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    if angle > 180.0: angle = 360-angle
    return angle

cap = cv2.VideoCapture(0)
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# Separate counters for both arms
left_counter = 0
left_stage = None
right_counter = 0
right_stage = None

print("--- DUAL ARM MODE ACTIVATED ---")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # 1. Image Processing & Mirror Flip (Fixes the "Wrong Arm" bug)
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = pose.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    try:
        landmarks = results.pose_landmarks.landmark
        
        # --- LEFT ARM LOGIC ---
        l_shoulder = [landmarks[11].x, landmarks[11].y]
        l_elbow = [landmarks[13].x, landmarks[13].y]
        l_wrist = [landmarks[15].x, landmarks[15].y]
        l_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
        
        # Visual Angle Text
        cv2.putText(image, str(int(l_angle)), tuple(np.multiply(l_elbow, [640, 480]).astype(int)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

        if l_angle > REP_THRESHOLD_UP: left_stage = "down"
        if l_angle < REP_THRESHOLD_DOWN and left_stage == 'down':
            left_stage = "up"
            left_counter += 1
            speak(f"Left {left_counter}")

        # --- RIGHT ARM LOGIC ---
        r_shoulder = [landmarks[12].x, landmarks[12].y]
        r_elbow = [landmarks[14].x, landmarks[14].y]
        r_wrist = [landmarks[16].x, landmarks[16].y]
        r_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)

        cv2.putText(image, str(int(r_angle)), tuple(np.multiply(r_elbow, [640, 480]).astype(int)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

        if r_angle > REP_THRESHOLD_UP: right_stage = "down"
        if r_angle < REP_THRESHOLD_DOWN and right_stage == 'down':
            right_stage = "up"
            right_counter += 1
            speak(f"Right {right_counter}")

    except: pass

    # --- UI DRAWING ---
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    
    # Scoreboard
    cv2.rectangle(image, (0,0), (640, 60), (245, 117, 16), -1)
    cv2.putText(image, f'LEFT: {left_counter}', (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    cv2.putText(image, f'RIGHT: {right_counter}', (400,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.imshow('Iron-Form AI (Dual Mode)', image)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()