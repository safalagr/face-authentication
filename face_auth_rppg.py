import os
import time
import random
import numpy as np
import cv2
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from scipy.signal import butter, filtfilt

# ------------------ Config ------------------
SECURE_DIR = "secure_store"
os.makedirs(SECURE_DIR, exist_ok=True)

EMBED_THRESHOLD = 0.85 # Tightened for higher security
RPPG_DURATION = 4.0
RPPG_FPS = 30.0
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = 'face_landmarker.task'

# ------------------ Models ------------------
mtcnn = MTCNN(keep_all=False, device=DEVICE)
facenet = InceptionResnetV1(pretrained='vggface2').eval().to(DEVICE)

# MediaPipe Tasks GPU Setup
base_options = python.BaseOptions(model_asset_path=MODEL_PATH, delegate=python.BaseOptions.Delegate.GPU)
options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1)
landmarker = vision.FaceLandmarker.create_from_options(options)

# ------------------ Global Calibration ------------------
baseline_ratio = None

# ------------------ Utilities ------------------
def get_dist(p1, p2):
    return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def get_face_embedding(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_tensor = mtcnn(rgb)
    if face_tensor is None: return None
    with torch.no_grad():
        emb = facenet(face_tensor.unsqueeze(0).to(DEVICE)).cpu().numpy()
    return emb.flatten().astype(np.float32)

# ------------------ Calibrated Liveness ------------------
def head_pose_calibrated(lm):
    global baseline_ratio
    # Ratio of Nose-to-Eye over Nose-to-Chin
    current_ratio = get_dist(lm[1], lm[159]) / (get_dist(lm[1], lm[152]) + 1e-8)
    
    if baseline_ratio is None:
        baseline_ratio = current_ratio
        return "center"
    
    # 15% threshold for movement relative to baseline
    if current_ratio < baseline_ratio * 0.85: return "down"
    if current_ratio > baseline_ratio * 1.15: return "up"
    return "center"

# ------------------ rPPG with Landmark ROI ------------------
class rPPG_CHROM_Dynamic:
    def __init__(self, window_size=int(RPPG_DURATION*RPPG_FPS)):
        self.window = []
        self.window_size = window_size

    def update(self, frame, landmarks):
        h, w = frame.shape[:2]
        # Dynamic ROI anchored to forehead: 10, 151, 67, 297
        pts = np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in [10, 151, 67, 297]])
        x1, x2 = np.min(pts[:, 0]), np.max(pts[:, 0])
        y1, y2 = np.min(pts[:, 1]), np.max(pts[:, 1])
        
        roi = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if roi.size == 0: return None, 0.0
        
        mean = np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB).reshape(-1, 3), axis=0)
        self.window.append(mean)
        
        if len(self.window) < self.window_size: return None, 0.0
        win = np.array(self.window[-self.window_size:])
        
        X = 3.0*win[:,0] - 2.0*win[:,1]
        Y = 1.5*win[:,0] + win[:,1] - 1.5*win[:,2]
        
        # Filtering
        ny = 0.5 * RPPG_FPS
        b, a = butter(3, [0.7/ny, 4.0/ny], btype='band')
        Xf, Yf = filtfilt(b, a, X), filtfilt(b, a, Y)
        S = Xf - (np.std(Xf)/np.std(Yf)) * Yf
        
        fft = np.abs(np.fft.rfft(S))
        freqs = np.fft.rfftfreq(len(S), d=1.0/RPPG_FPS)
        valid = (freqs*60 >= 40) & (freqs*60 <= 180)
        
        bpm = freqs[valid][np.argmax(fft[valid])] * 60.0
        score = np.max(fft[valid]) / (np.mean(fft[valid]) + 1e-8)
        return bpm, (1.0 if score > 2.5 else 0.0)

rppg = rPPG_CHROM_Dynamic()

# ------------------ Main Pipeline Functions ------------------
def enroll():
    name = input("Enter name: ").strip()
    print("Press C to Capture")
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        cv2.imshow("Enroll - Press 'C' to Capture", frame)
        if cv2.waitKey(1) & 0xFF == ord('c'):
            emb = get_face_embedding(frame)
            if emb is not None:
                np.save(os.path.join(SECURE_DIR, f"{name}.npy"), emb)
                print(f"[+] {name} Enrolled.")
                break
    cap.release(); cv2.destroyAllWindows()

def authenticate():
    global baseline_ratio
    baseline_ratio = None 
    cap = cv2.VideoCapture(0)
    challenges = random.sample(["blink", "open_mouth", "look_up", "look_down"], 2)
    
    # Phase 1: Calibrated L1
    for challenge in challenges:
        print(f"[*] Task: {challenge.upper()}")
        passed = False
        while not passed:
            ret, frame = cap.read()
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = landmarker.detect(mp_img)
            if res.face_landmarks:
                lm = res.face_landmarks[0]
                ear = (get_dist(lm[160], lm[144]) + get_dist(lm[158], lm[153])) / (2 * get_dist(lm[33], lm[133]))
                mouth = get_dist(lm[13], lm[14]) / get_dist(lm[78], lm[308])
                vert = head_pose_calibrated(lm)
                
                if (challenge == "blink" and ear < 0.15) or \
                   (challenge == "open_mouth" and mouth > 0.35) or \
                   (challenge == "look_up" and vert == "up") or \
                   (challenge == "look_down" and vert == "down"):
                    passed = True
            
            cv2.putText(frame, f"DO: {challenge.upper()}", (20, 50), 1, 1.5, (0,0,255), 2)
            cv2.imshow("Auth Pipeline", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): return

    # Phase 2: rPPG & Recognition
    print("[*] Pulse Capture...")
    start_time = time.time()
    while time.time() - start_time < RPPG_DURATION:
        ret, frame = cap.read()
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = landmarker.detect(mp_img)
        if res.face_landmarks:
            bpm, live = rppg.update(frame, res.face_landmarks[0])
            cv2.putText(frame, f"Pulse: {int(bpm) if bpm else 'Scanning'}", (20, 50), 1, 1.5, (0,255,0), 2)
        cv2.imshow("Auth Pipeline", frame)
        cv2.waitKey(1)

    emb = get_face_embedding(frame)
    # Comparison against secure_store
    best_name, min_dist = "Unknown", float("inf")
    for f in os.listdir(SECURE_DIR):
        stored = np.load(os.path.join(SECURE_DIR, f))
        dist = np.linalg.norm(emb - stored)
        if dist < min_dist: min_dist, best_name = dist, f[:-4]
    
    print(f"[✔] Result: {best_name if min_dist < EMBED_THRESHOLD else 'Access Denied'}")
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    while True:
        print("\n[E] Enroll  [A] Auth  [Q] Quit")
        choice = input("Choice: ").lower()
        if choice == 'e': enroll()
        elif choice == 'a': authenticate()
        elif choice == 'q': break