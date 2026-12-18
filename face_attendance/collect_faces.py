from flask import Flask, Response
import cv2
import os
import time

app = Flask(__name__)

# ========== Configuration ==========
IP_WEBCAM_URL = "http://100.95.30.218:8080/video"   # Your IP Webcam URL
CASCADE_PATH = "haarcascade_frontalface_default.xml"
DATASET_DIR = "dataset"
MAX_SAMPLES = 50
# ===================================

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

# Global variables
person_name = None
person_dir = None
count = 0
collecting = False

def generate_frames():
    global count, collecting

    cap = cv2.VideoCapture(IP_WEBCAM_URL)

    if not cap.isOpened():
        print("Error: Cannot connect to IP Webcam")
        return

    print("Connected to IP Webcam")
    print(f"Collecting faces for: {person_name}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        for (x, y, w, h) in faces:
            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            if collecting and count < MAX_SAMPLES:
                face_img = gray[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (200, 200))

                file_path = os.path.join(person_dir, f"{count + 1}.jpg")
                cv2.imwrite(file_path, face_img)
                count += 1

                # Show progress on frame
                cv2.putText(frame, f"Saved: {count}/{MAX_SAMPLES}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Status text
        status = f"Person: {person_name} | Samples: {count}/{MAX_SAMPLES}"
        if count >= MAX_SAMPLES:
            status += "  --> DONE!"
            collecting = False

        cv2.putText(frame, status, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        time.sleep(0.08)

    cap.release()


@app.route('/')
def index():
    return f'''
    <html>
        <head>
            <title>Collect Faces - {person_name}</title>
            <style>
                body {{ background: #111; color: white; text-align: center; font-family: Arial; }}
                img {{ max-width: 95%; border: 3px solid #0f0; margin-top: 15px; }}
                .info {{ margin: 15px; font-size: 18px; }}
            </style>
        </head>
        <body>
            <h2>Collecting Faces</h2>
            <div class="info">
                Person: <b>{person_name}</b><br>
                Samples: <b id="count">{count}</b> / {MAX_SAMPLES}
            </div>
            <img src="/video_feed">
            <p>Keep looking at the camera until it reaches {MAX_SAMPLES} samples</p>
        </body>
    </html>
    '''


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    # Ask for person name
    person_name = input("Enter person name (or ID): ").strip()
    if not person_name:
        print("Name cannot be empty!")
        exit()

    person_dir = os.path.join(DATASET_DIR, person_name)
    os.makedirs(person_dir, exist_ok=True)

    collecting = True
    count = 0

    print("\nStarting collection stream...")
    print("Open → http://YOUR_PHONE_IP:5000")
    print(f"Collecting faces for: {person_name}")

    app.run(host='0.0.0.0', port=5000, threaded=True)