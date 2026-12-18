from flask import Flask, Response
import cv2
import os
import time
from datetime import datetime

app = Flask(__name__)

# ========== Configuration ==========
CASCADE_PATH = "haarcascade_frontalface_default.xml"
TRAINER_PATH = "trainer/trainer.yml"
LABELS_PATH = "trainer/labels.txt"
ATTENDANCE_FILE = "attendance.csv"
# ===================================

# Ask for IP Webcam URL at startup
ip = input("Enter IP Webcam address (e.g. 100.122.118.233:8080): ").strip()
if not ip.startswith("http"):
    IP_WEBCAM_URL = f"http://{ip}/video"
else:
    IP_WEBCAM_URL = ip if ip.endswith("/video") else f"{ip}/video"

print(f"Using stream: {IP_WEBCAM_URL}")

# Load model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(TRAINER_PATH)

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

# Load labels
label_map = {}
with open(LABELS_PATH, "r") as f:
    for line in f:
        id_, name = line.strip().split(":")
        label_map[int(id_)] = name

# Already marked attendance today
marked_today = set()

def mark_attendance(name):
    today = datetime.now().strftime("%Y-%m-%d")
    key = f"{name}_{today}"
    
    if key in marked_today:
        return False

    with open(ATTENDANCE_FILE, "a") as f:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"{name},{now}\n")
    
    marked_today.add(key)
    print(f"Attendance marked: {name} at {now}")
    return True


def generate_frames():
    cap = cv2.VideoCapture(IP_WEBCAM_URL)

    # Important: reduce buffering so we always get the newest frame
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print("Cannot connect to IP Webcam")
        return

    print("Attendance system started...")

    while True:
        # Grab + retrieve pattern: discard old frames, keep only the latest
        # This is more reliable than just reading when the stream is buffered
        for _ in range(2):          # discard a couple of buffered frames
            cap.grab()
        ret, frame = cap.retrieve()
        if not ret:
            # fallback if retrieve fails
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

        # Downscale a bit for faster detection (optional but helps)
        small = cv2.resize(frame, (0, 0), fx=0.6, fy=0.6)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        # Scale coordinates back to original frame size
        scale = 1 / 0.6

        for (x, y, w, h) in faces:
            # Convert coordinates to original resolution
            x = int(x * scale)
            y = int(y * scale)
            w = int(w * scale)
            h = int(h * scale)

            face_roi = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
            face_roi = cv2.resize(face_roi, (200, 200))

            id_, confidence = recognizer.predict(face_roi)

            if confidence < 70:
                name = label_map.get(id_, "Unknown")
                color = (0, 255, 0)          # green

                if mark_attendance(name):
                    # Only draw the extra text when we actually mark
                    cv2.putText(frame, "Attendance Marked!", (x, y + h + 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
            else:
                name = "Unknown"
                color = (0, 0, 255)          # red

            # Lightweight drawing
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{name} ({int(confidence)})", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)

        # Encode
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        # Small sleep to avoid 100% CPU when nothing is happening
        time.sleep(0.03)

    cap.release()


@app.route('/')
def index():
    return '''
    <html>
        <head><title>Face Attendance System</title></head>
        <body style="background:#111;color:white;text-align:center;font-family:Arial">
            <h2>Face Recognition Attendance</h2>
            <img src="/video_feed" style="max-width:95%;border:3px solid #0f0">
            <p>Attendance is automatically saved to attendance.csv</p>
        </body>
    </html>
    '''


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    if not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "w") as f:
            f.write("Name,Timestamp\n")

    print("Starting Attendance System...")
    print("Open → http://YOUR_PC_IP:5000")
    app.run(host='0.0.0.0', port=5000, threaded=True)