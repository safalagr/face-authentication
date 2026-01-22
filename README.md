# Face Security Authentication System

A robust, multi-level face authentication system built with Python, utilizing **FaceNet** (via `facenet-pytorch`) for state-of-the-art face recognition and **MediaPipe** for advanced liveness detection.

This project demonstrates a progression of security measures from basic face matching to advanced anti-spoofing techniques including blink/smile detection, head pose challenges, and remote photoplethysmography (rPPG) for vital sign analysis.

## Features

The system is divided into four varying levels of security:

### 1. Basic Authentication (`face_auth_basic.py`)
- **Core Function**: Simple face enrollment and matching.
- **Tech**: Uses MTCNN for detection and InceptionResnetV1 (VGGFace2) for embeddings.
- **Flow**: Detect face -> Compute embedding -> Euclidean distance match against database.

### 2. Hardened Authentication (`face_auth_hardened.py`)
- **Enhanced Security**: Adds multiple layers of defense.
- **Liveness Challenge**: Requires user to perform randomized head turns (left/right).
- **Anti-Spoofing**: 
    - **JPEG Roundtrip**: Preprocesses images to degrade quality of replay attacks.
    - **Cosine Similarity**: Uses a stricter threshold (0.85).
    - **Consistency Check**: Requires 3 consecutive matching frames.
- **Audit Logging**: Logs all attempts to `attack_log.csv`.

### 3. Liveness L2 (`face_auth_livelinessL2.py`)
- **Interactive Challenges**: Uses MediaPipe Face Landmarker for real-time gesture recognition.
- **Challenges Included**: 
    - **Blink Detection**: Monitors Eye Aspect Ratio (EAR).
    - **Mouth Open**: Checks mouth aspect ratio.
    - **Head Posture**: Verifies looking UP/DOWN.
- **Workflow**: User must complete a sequence of 5 random challenges before facial recognition is attempted.

### 4. rPPG Vital Signs (`face_auth_rppg.py`)
- **Biometric Liveness**: Remote Photoplethysmography (rPPG) to detect heart rate from facial skin color variations.
- **Algorithm**: Chrominance-based rPPG (CHROM) with dynamic ROI selection on the forehead.
- **Pipeline**: 
    1. **Calibrated Liveness**: Checks geometric ratios (eyes/nose) relative to a baseline.
    2. **Pulse Check**: Scans for a valid heart rate signal (40-180 BPM) and spectral quality.
    3. **Authentication**: Only proceeds to face matching if a live pulse is confirmed.

## Installation

Ensure you have Python 3.8+ and a webcam.

1.  **Clone the repository**
    ```bash
    git clone https://github.com/yourusername/face-authentication.git
    cd face-authentication
    ```

2.  **Install Dependencies**
    ```bash
    pip install torch torchvision opencv-python facenet-pytorch mediapipe scipy numpy Pillow
    ```
    *Note: GPU support (CUDA) is automatically detected and used if available for faster inference.*

## Usage

Run any of the scripts directly. Follow the on-screen prompts to **(E)nroll** a face or **(A)uthenticate**.

### Basic Mode
```bash
python face_auth_basic.py
```

### Hardened Mode
```bash
python face_auth_hardened.py
```

### Interactive Liveness (L2)
```bash
python face_auth_livelinessL2.py
```

### rPPG Biometrics
```bash
python face_auth_rppg.py
```

## Project Structure

- **`face_db.pkl`**: (Basic/Hardened) Pickle file storing name-to-embedding mappings.
- **`embeddings/`**: (L2) Directory storing `.npy` embedding files.
- **`secure_store/`**: (rPPG) Secure directory for confirmed user embeddings.
- **`attack_log.csv`**: Log file recording authentication attempts and results.
- **`face_landmarker.task`**: MediaPipe model bundle (required for L2 and rPPG scripts).
