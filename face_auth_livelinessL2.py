import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import random
import numpy as np
import os
from facenet_pytorch import MTCNN, InceptionResnetV1
import torch

# --------------------------------------
# DEVICE CONFIG (GPU Support)
# --------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --------------------------------------
# PREPARE EMBEDDING FOLDER
# --------------------------------------
if not os.path.exists("embeddings"):
    os.makedirs("embeddings")

# --------------------------------------
# FACENET + MTCNN SETUP
# --------------------------------------
mtcnn = MTCNN(keep_all=False, device=device)
facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# --------------------------------------
# MEDIAPIPE TASKS SETUP (Error Prevention Fix)
# --------------------------------------
# This replaces the broken mp_face_mesh.FaceMesh logic
base_options = python.BaseOptions(
    model_asset_path='face_landmarker.task',
    delegate=python.BaseOptions.Delegate.GPU if torch.cuda.is_available() else python.BaseOptions.Delegate.CPU
)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=True,
    num_faces=1
)
landmarker = vision.FaceLandmarker.create_from_options(options)

# --------------------------------------
# LOAD EMBEDDINGS
# --------------------------------------
def load_embeddings():
    embeds = {}
    for f in os.listdir("embeddings"):
        if f.endswith(".npy"):
            embeds[f[:-4]] = np.load(os.path.join("embeddings", f))
    return embeds

# --------------------------------------
# RECOGNITION
# --------------------------------------
def recognize_face(face_tensor, registered_embeds, threshold=0.9):
    if not registered_embeds:
        print("⚠ No user enrolled yet. Please enroll first.")
        return None

    with torch.no_grad():
        emb = facenet(face_tensor.unsqueeze(0).to(device)).cpu().numpy()

    for name, saved_emb in registered_embeds.items():
        # Handle shape mismatch if necessary
        dist = np.linalg.norm(emb.flatten() - saved_emb.flatten())
        if dist < threshold:
            return name
    return None

# --------------------------------------
# FACE ENROLLMENT
# --------------------------------------
def enroll_user():
    name = input("Enter your name for enrollment: ").strip()
    if not name:
        print("Invalid name.")
        return

    # 1. Ensure any previous windows are closed
    cv2.destroyAllWindows()
    
    cap = cv2.VideoCapture(0)
    
    # 2. Check if camera opened successfully
    if not cap.isOpened():
        print("[-] Error: Could not open webcam for enrollment. Check if another app is using it.")
        return

    print("[*] Align your face. Press 'C' to Capture or 'Q' to Cancel.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[-] Failed to grab frame.")
            break

        cv2.imshow("Enrollment - Capture", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face, prob = mtcnn(rgb, return_prob=True)

            if face is None or prob < 0.90:
                print("[-] Face not detected clearly. Try again.")
            else:
                with torch.no_grad():
                    # Ensure embedding is flattened for storage
                    emb = facenet(face.unsqueeze(0).to(device)).cpu().numpy().flatten()
                
                np.save(f"embeddings/{name}.npy", emb)
                print(f"[+] Enrollment successful for {name}!")
                break
        
        elif key == ord('q'):
            print("[!] Enrollment cancelled.")
            break

    # 3. Explicitly release and close
    cap.release()
    cv2.destroyAllWindows()

# --------------------------------------
# LIVENESS HELPERS (Updated for Tasks API)
# --------------------------------------
def get_dist(p1, p2):
    return ((p1.x - p2.x)**2 + (p1.y - p2.y)**2) ** 0.5

def eye_aspect_ratio(lm):
    # Mapping indices for Eye Aspect Ratio in new Landmarker
    # Left Eye: 33, 160, 158, 133, 153, 144
    v1 = get_dist(lm[160], lm[144])
    v2 = get_dist(lm[158], lm[153])
    h = get_dist(lm[33], lm[133])
    return (v1 + v2) / (2.0 * h)

def mouth_open_ratio(lm):
    return get_dist(lm[13], lm[14]) / (get_dist(lm[78], lm[308]) + 1e-6)

def head_pose_vertical(lm):
    ratio = get_dist(lm[1], lm[159]) / (get_dist(lm[1], lm[152]) + 1e-6)
    if ratio < 0.38: return "down"
    elif ratio > 0.48: return "up"
    return "center"

def random_challenge():
    return random.choice(["blink", "open_mouth", "look_up", "look_down"])

# --------------------------------------
# AUTHENTICATION PIPELINE
# --------------------------------------
def authenticate_user():
    registered = load_embeddings()
    completed, TOTAL = 0, 5
    
    # Initialize first challenge
    current_challenge = random_challenge()
    print(f"\nStarting Liveness Check...\nChallenge 1: {current_challenge.upper()}")
    
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        if completed >= TOTAL:
            print("[+] Liveness passed! Proceeding to face recognition...")
            break

        ret, frame = cap.read()
        if not ret: break

        # Prepare for Landmarker
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        res = landmarker.detect(mp_image)

        if res.face_landmarks:
            lm = res.face_landmarks[0]
            
            # Reset action_done for every frame to ensure fresh evaluation
            is_satisfied = False 
            
            # Detect states
            blink = eye_aspect_ratio(lm) < 0.15 # Adjusted threshold for higher sensitivity
            mouth_open = mouth_open_ratio(lm) > 0.35
            vert = head_pose_vertical(lm)

            # Check current challenge
            if current_challenge == "blink" and blink: is_satisfied = True
            elif current_challenge == "open_mouth" and mouth_open: is_satisfied = True
            elif current_challenge == "look_up" and vert == "up": is_satisfied = True
            elif current_challenge == "look_down" and vert == "down": is_satisfied = True

            if is_satisfied:
                completed += 1
                print(f"[✔] {current_challenge.upper()} Completed ({completed}/{TOTAL})")
                
                # Visual feedback on screen
                cv2.putText(frame, "SUCCESS!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                cv2.imshow("Liveness Check", frame)
                cv2.waitKey(500) # Short pause so user sees the success
                
                # FORCE NEW RANDOM CHALLENGE
                if completed < TOTAL:
                    new_challenge = random_challenge()
                    # Ensure the same challenge isn't picked twice in a row for better variety
                    while new_challenge == current_challenge:
                        new_challenge = random_challenge()
                    current_challenge = new_challenge
                    print(f"[*] Next Challenge: {current_challenge.upper()}")

        # UI Overlay
        cv2.putText(frame, f"TASK: {current_challenge.upper()}", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(frame, f"Progress: {completed}/{TOTAL}", (20, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        cv2.imshow("Liveness Check", frame)
        if cv2.waitKey(1) == ord('q'):
            cap.release(); cv2.destroyAllWindows(); return

    # ---------- FACE AUTH ----------
    print("Recognizing face...")
    ret, frame = cap.read()
    if ret:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face, prob = mtcnn(rgb, return_prob=True)
        if face is not None and prob > 0.90:
            user = recognize_face(face, registered)
            print(f"\nAUTH SUCCESS → Welcome, {user}!\n" if user else "\nAUTH FAILED → Face not recognized.\n")
    
    cap.release()
    cv2.destroyAllWindows()

# --------------------------------------
# MAIN MENU
# --------------------------------------
if __name__ == "__main__":
    while True:
        print("\n------------------------")
        print("AI SECURITY PROJECT MENU (GPU)")
        print("------------------------")
        print("E - Enroll New Face")
        print("A - Authenticate")
        print("Q - Quit")
        choice = input("Option: ").lower().strip()
        if choice == 'e': 
            cv2.destroyAllWindows()
            enroll_user()
        elif choice == 'a': 
            cv2.destroyAllWindows()
            authenticate_user()
        elif choice == 'q': break