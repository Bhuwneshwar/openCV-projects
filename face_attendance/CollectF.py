from flask import Flask, Response
import cv2
import os
import time

app = Flask(__name__)

# ========== Configuration ==========
DATASET_DIR = "dataset"
MAX_SAMPLES = 50
# ===================================

# Load cascades
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier("haarcascade_eye.xml")
nose_cascade = cv2.CascadeClassifier("haarcascade_mcs_nose.xml")
mouth_cascade = cv2.CascadeClassifier("haarcascade_mcs_mouth.xml")

person_name = None
person_dir = None
count = 0
collecting = False
done = False
IP_WEBCAM_URL = None


def is_valid_face(gray_face):
    """Check if eyes, nose and mouth are present"""
    eyes = eye_cascade.detectMultiScale(gray_face, 1.1, 4, minSize=(20, 20))
    nose = nose_cascade.detectMultiScale(gray_face, 1.1, 4, minSize=(20, 20))
    mouth = mouth_cascade.detectMultiScale(gray_face, 1.1, 4, minSize=(25, 15))

    if len(eyes) >= 1 and len(nose) >= 1 and len(mouth) >= 1:
        return True
    return False


def generate_frames():
    global count, collecting, done

    cap = cv2.VideoCapture(IP_WEBCAM_URL)
    if not cap.isOpened():
        print("Error: Cannot connect to IP Webcam")
        print(f"Tried URL: {IP_WEBCAM_URL}")
        return

    print(f"Connected! Collecting good quality faces for: {person_name}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))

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
                    cv2.putText(frame, "Captured", (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    if count >= MAX_SAMPLES:
                        collecting = False
                        done = True
                        break
                else:
                    # Red = Face detected but missing features
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)

        # ========== Display ==========
        if done:
            cv2.putText(frame, "DONE - 40 Faces Captured", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)
            cv2.putText(frame, f"Person: {person_name}", (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        else:
            cv2.putText(frame, f"{count}/{MAX_SAMPLES}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
            cv2.putText(frame, "Need: Eyes + Nose + Mouth", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        time.sleep(0.07)

    cap.release()


@app.route('/')
def index():
    return f'''
    <html>
        <head>
            <title>Collect Faces</title>
            <style>
                body {{ background: #111; color: white; text-align: center; font-family: Arial; }}
                img {{ max-width: 95%; border: 3px solid #0f0; margin-top: 15px; }}
            </style>
        </head>
        <body>
            <h2>High Quality Face Collection</h2>
            <p>Person: <b>{person_name}</b></p>
            <p>Only captures when Eyes + Nose + Mouth are detected</p>
            <img src="/video_feed">
        </body>
    </html>
    '''


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    # ===== Ask for IP Webcam address =====
    ip_input = input("Enter IP Webcam address (example: 192.168.1.5:8080): ").strip()

    # Clean the input
    if ip_input.startswith("http://"):
        IP_WEBCAM_URL = ip_input
    else:
        IP_WEBCAM_URL = "http://" + ip_input

    if not IP_WEBCAM_URL.endswith("/video"):
        IP_WEBCAM_URL = IP_WEBCAM_URL.rstrip("/") + "/video"

    print(f"Using URL → {IP_WEBCAM_URL}")

    # ===== Ask for person name =====
    person_name = input("Enter person name: ").strip()
    if not person_name:
        print("Name cannot be empty!")
        exit()

    person_dir = os.path.join(DATASET_DIR, person_name)
    os.makedirs(person_dir, exist_ok=True)

    collecting = True
    count = 0
    done = False

    print("\nOpen → http://YOUR_PHONE_IP:5000")
    print(f"Collecting 40 good quality faces for: {person_name}")
    app.run(host='0.0.0.0', port=5000, threaded=True)