from flask import Flask, Response
import cv2
import time
import os

app = Flask(__name__)

# ========== Configuration ==========
IP_WEBCAM_URL = "http://100.95.30.218:8080/video"   # Your IP Webcam URL
WIDTH = 640
HEIGHT = 480
FPS = 12
# ===================================

# Load cascade from current directory
cascade_path = "haarcascade_frontalface_default.xml"

if not os.path.exists(cascade_path):
    print("Error: Cascade file not found!")
    print("Run this command first:")
    print('curl -L -o haarcascade_frontalface_default.xml https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml')
    exit()

face_cascade = cv2.CascadeClassifier(cascade_path)

def generate_frames():
    cap = cv2.VideoCapture(IP_WEBCAM_URL)

    if not cap.isOpened():
        print("Error: Cannot connect to IP Webcam")
        return

    print("Connected to IP Webcam - Face detection started")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        frame = cv2.resize(frame, (WIDTH, HEIGHT))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        # Draw rectangles
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, "Face", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Show number of faces
        cv2.putText(frame, f"Faces: {len(faces)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        time.sleep(1 / FPS)

    cap.release()


@app.route('/')
def index():
    return '''
    <html>
        <head>
            <title>Face Detection Stream</title>
            <style>
                body { background: #111; color: white; text-align: center; font-family: Arial; }
                img { max-width: 95%; border: 3px solid #0f0; margin-top: 15px; }
            </style>
        </head>
        <body>
            <h2>OpenCV Face Detection Stream</h2>
            <img src="/video_feed">
        </body>
    </html>
    '''


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    print("Starting Face Detection Stream...")
    print("Open → http://YOUR_PHONE_IP:5000")
    app.run(host='0.0.0.0', port=5000, threaded=True)