from flask import Flask, Response
import cv2
import os
import time
from datetime import datetime

app = Flask(__name__)

# ========== Configuration ==========
IP_WEBCAM_URL = "http://100.122.118.233:8080/video"
CASCADE_PATH = "haarcascade_frontalface_default.xml"
TRAINER_PATH = "trainer/trainer.yml"
LABELS_PATH = "trainer/labels.txt"
ATTENDANCE_FILE = "attendance.csv"
# ===================================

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

    if not cap.isOpened():
        print("Cannot connect to IP Webcam")
        return

    print("Attendance system started...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (200, 200))

            id_, confidence = recognizer.predict(face_roi)

            if confidence < 70:  # Lower = better match
                name = label_map.get(id_, "Unknown")
                color = (0, 255, 0)
                
                # Mark attendance
                if mark_attendance(name):
                    cv2.putText(frame, "Attendance Marked!", (x, y + h + 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            else:
                name = "Unknown"
                color = (0, 0, 255)

            # Draw rectangle and name
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, f"{name} ({int(confidence)})", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Encode and stream
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        time.sleep(0.08)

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
    # Create attendance file with header if not exists
    if not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "w") as f:
            f.write("Name,Timestamp\n")

    print("Starting Attendance System...")
    print("Open → http://YOUR_PHONE_IP:5000")
    app.run(host='0.0.0.0', port=5000, threaded=True)