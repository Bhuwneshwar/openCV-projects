from flask import Flask, Response
import cv2
import os
import time

app = Flask(__name__)

# ========== Configuration ==========
DATASET_DIR = "dataset"
MAX_SAMPLES = 50
# ===================================

# ---------- Cascade Loader (Termux friendly) ----------
def load_cascade(name):
    # 1. Try OpenCV built-in path
    path1 = cv2.data.haarcascades + name
    if os.path.exists(path1):
        cascade = cv2.CascadeClassifier(path1)
        if not cascade.empty():
            return cascade

    # 2. Try current folder
    if os.path.exists(name):
        cascade = cv2.CascadeClassifier(name)
        if not cascade.empty():
            return cascade

    print(f"[Warning] Cascade not found: {name}")
    return None

# face_cascade = load_cascade("haarcascade_frontalface_default.xml")
# eye_cascade  = load_cascade("haarcascade_eye.xml")
# nose_cascade = load_cascade("haarcascade_mcs_nose.xml")   # optional
# mouth_cascade = load_cascade("haarcascade_mcs_mouth.xml") # optional
# 
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier("haarcascade_eye.xml")
nose_cascade = cv2.CascadeClassifier("haarcascade_mcs_nose.xml")
mouth_cascade = cv2.CascadeClassifier("haarcascade_mcs_mouth.xml")


if face_cascade is None:
    print("ERROR: Face cascade not found!")
    print("Download haarcascade_frontalface_default.xml and put it in same folder.")
    exit()

# ---------- Global variables ----------
person_name = None
person_dir = None
count = 0
collecting = False
done = False
IP_WEBCAM_URL = None


def is_valid_face(gray_face):
    """Check quality - Eyes required, Nose/Mouth optional"""
    if eye_cascade is None:
        return True  # agar eye cascade nahi mila to sirf face accept karo

    eyes = eye_cascade.detectMultiScale(gray_face, 1.1, 4, minSize=(15, 15))
    if len(eyes) < 1:
        return False

    # Nose aur Mouth optional hain (Termux mein aksar missing hote hain)
    if nose_cascade is not None:
        nose = nose_cascade.detectMultiScale(gray_face, 1.1, 3, minSize=(15, 15))
        if len(nose) < 1:
            return False

    if mouth_cascade is not None:
        mouth = mouth_cascade.detectMultiScale(gray_face, 1.1, 3, minSize=(20, 12))
        if len(mouth) < 1:
            return False

    return True


def generate_frames():
    global count, collecting, done

    cap = cv2.VideoCapture(IP_WEBCAM_URL)
    if not cap.isOpened():
        print("Error: Cannot connect to IP Webcam")
        print(f"URL tried: {IP_WEBCAM_URL}")
        return

    print(f"Connected! Collecting faces for → {person_name}")

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            continue

        # Termux optimization - chhota frame
        frame = cv2.resize(frame, (480, 360))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.15, 5, minSize=(80, 80))

        if collecting and not done:
            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]

                if is_valid_face(face_roi):
                    face_img = cv2.resize(face_roi, (200, 200))
                    file_path = os.path.join(person_dir, f"{count + 1}.jpg")
                    cv2.imwrite(file_path, face_img)
                    count += 1

                    # Green = Captured
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

                    if count >= MAX_SAMPLES:
                        collecting = False
                        done = True
                        print(f"\nDONE! {MAX_SAMPLES} faces saved for {person_name}")
                        break
                else:
                    # Red = Face detected but quality low
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)

        # Minimal text (speed ke liye)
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

        time.sleep(0.05)   # Termux ke liye thoda kam delay

    cap.release()


@app.route('/')
def index():
    return f'''
    <html>
        <head>
            <title>Face Collect - Termux</title>
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
                body {{ background:#111; color:white; text-align:center; font-family:Arial; margin:0; padding:10px; }}
                img {{ max-width:100%; border:2px solid #0f0; margin-top:10px; }}
                h2 {{ margin:10px 0; }}
            </style>
        </head>
        <body>
            <h2>Face Collection</h2>
            <p>Person: <b>{person_name}</b></p>
            <p>Green = Good quality (saved)</p>
            <img src="/video_feed">
        </body>
    </html>
    '''


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    print("\n========== Termux Face Collector ==========")
    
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
    print(f"Collecting {MAX_SAMPLES} faces for: {person_name}")
    print("Press Ctrl+C to stop\n")

    app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)