from flask import Flask, Response
import cv2
import mediapipe as mp
import os
import time
import numpy as np

app = Flask(__name__)

# ========== Configuration ==========
DATASET_DIR = "dataset"
MAX_SAMPLES = 50
MIN_DETECTION_CONFIDENCE = 0.7   # Quality control
MIN_FACE_SIZE = 80               # Minimum face width/height
# ===================================

# MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

face_detection = mp_face_detection.FaceDetection(
    model_selection=0,                    # 0 = short-range (selfie), 1 = full-range
    min_detection_confidence=MIN_DETECTION_CONFIDENCE
)

# Global variables
person_name = None
person_dir = None
count = 0
collecting = False
done = False
IP_WEBCAM_URL = None


def is_good_face(detection, frame_width, frame_height):
    """Check if face is good quality for training"""
    bbox = detection.location_data.relative_bounding_box

    # Convert relative to absolute
    x = int(bbox.xmin * frame_width)
    y = int(bbox.ymin * frame_height)
    w = int(bbox.width * frame_width)
    h = int(bbox.height * frame_height)

    # Size check
    if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
        return False, None

    # Confidence already filtered by MediaPipe, but double check
    if detection.score[0] < MIN_DETECTION_CONFIDENCE:
        return False, None

    # Return cropped coordinates (with small padding)
    pad = 10
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(frame_width, x + w + pad)
    y2 = min(frame_height, y + h + pad)

    return True, (x1, y1, x2, y2)


def generate_frames():
    global count, collecting, done

    cap = cv2.VideoCapture(IP_WEBCAM_URL)
    if not cap.isOpened():
        print("Error: Cannot connect to IP Webcam")
        print(f"URL tried: {IP_WEBCAM_URL}")
        return

    print(f"Connected! Collecting high-quality faces for → {person_name}")

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            continue

        # Termux optimization
        frame = cv2.resize(frame, (480, 360))
        h, w = frame.shape[:2]

        # Convert BGR → RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb_frame)

        if collecting and not done and results.detections:
            for detection in results.detections:
                is_good, coords = is_good_face(detection, w, h)

                if is_good:
                    x1, y1, x2, y2 = coords
                    face_roi = frame[y1:y2, x1:x2]

                    # Convert to grayscale + resize for training
                    gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                    face_img = cv2.resize(gray_face, (200, 200))

                    file_path = os.path.join(person_dir, f"{count + 1}.jpg")
                    cv2.imwrite(file_path, face_img)
                    count += 1

                    # Green box = good face captured
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    if count >= MAX_SAMPLES:
                        collecting = False
                        done = True
                        print(f"\nDONE! {MAX_SAMPLES} faces saved for {person_name}")
                        break
                else:
                    # Red box = detected but low quality
                    bbox = detection.location_data.relative_bounding_box
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    bw = int(bbox.width * w)
                    bh = int(bbox.height * h)
                    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 0, 255), 2)

        # Minimal status text
        if done:
            cv2.putText(frame, "DONE", (15, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
        else:
            cv2.putText(frame, f"{count}/{MAX_SAMPLES}", (15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        time.sleep(0.04)

    cap.release()


@app.route('/')
def index():
    return f'''
    <html>
        <head>
            <title>MediaPipe Face Collect - Termux</title>
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
                body {{ background:#111; color:white; text-align:center; font-family:Arial; margin:0; padding:10px; }}
                img {{ max-width:100%; border:2px solid #0f0; margin-top:10px; }}
                h2 {{ margin:10px 0; color:#0f0; }}
            </style>
        </head>
        <body>
            <h2>MediaPipe Face Collection</h2>
            <p>Person: <b>{person_name}</b></p>
            <p>Green = High quality (saved) | Red = Low quality</p>
            <img src="/video_feed">
        </body>
    </html>
    '''


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    print("\n========== MediaPipe Face Collector (Termux) ==========")

    # IP Webcam address
    ip_input = input("IP Webcam address (example: 192.168.1.5:8080): ").strip()

    if ip_input.startswith("http://"):
        IP_WEBCAM_URL = ip_input
    else:
        IP_WEBCAM_URL = "http://" + ip_input

    if not IP_WEBCAM_URL.endswith("/video"):
        IP_WEBCAM_URL = IP_WEBCAM_URL.rstrip("/") + "/video"

    print(f"Using → {IP_WEBCAM_URL}")

    # Person name
    person_name = input("Person name: ").strip()
    if not person_name:
        print("Name cannot be empty!")
        exit()

    person_dir = os.path.join(DATASET_DIR, person_name)
    os.makedirs(person_dir, exist_ok=True)

    collecting = True
    count = 0
    done = False

    print("\nOpen browser → http://YOUR_PHONE_IP:5000")
    print(f"Collecting {MAX_SAMPLES} high-quality faces for: {person_name}")
    print("Press Ctrl+C to stop\n")

    app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)