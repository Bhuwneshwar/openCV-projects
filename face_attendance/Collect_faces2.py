from flask import Flask, Response
import cv2
import os
import time

app = Flask(__name__)

# ========== Configuration ==========
IP_WEBCAM_URL = "http://10.185.251.224:8080/video"   # Change to your IP Webcam URL
CASCADE_PATH = "haarcascade_frontalface_default.xml"
DATASET_DIR = "dataset"
MAX_SAMPLES = 50
# ===================================

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

person_name = None
person_dir = None
count = 0
collecting = False
done = False

def generate_frames():
    global count, collecting, done

    cap = cv2.VideoCapture(IP_WEBCAM_URL)

    if not cap.isOpened():
        print("Error: Cannot connect to IP Webcam")
        return

    print(f"Collecting faces for: {person_name}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize for better performance
        frame = cv2.resize(frame, (640, 480))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

        if collecting and not done:
            for (x, y, w, h) in faces:
                # Save face
                face_img = gray[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (200, 200))
                file_path = os.path.join(person_dir, f"{count + 1}.jpg")
                cv2.imwrite(file_path, face_img)
                count += 1

                # Draw only a simple green rectangle (minimal)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                if count >= MAX_SAMPLES:
                    collecting = False
                    done = True
                    break

        # ========== Clean Display ==========
        if done:
            # Final message only
            cv2.putText(frame, "DONE - 40 Faces Captured", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)
            cv2.putText(frame, f"Person: {person_name}", (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        else:
            # Simple progress only
            cv2.putText(frame, f"{count}/{MAX_SAMPLES}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)

        # Encode frame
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
                body {{
                    background: #111;
                    color: white;
                    text-align: center;
                    font-family: Arial, sans-serif;
                }}
                img {{
                    max-width: 95%;
                    border: 3px solid #0f0;
                    margin-top: 20px;
                }}
            </style>
        </head>
        <body>
            <h2>Face Collection</h2>
            <p>Person: <b>{person_name}</b></p>
            <img src="/video_feed">
        </body>
    </html>
    '''


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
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
    print(f"Collecting 40 faces for: {person_name}")
    app.run(host='0.0.0.0', port=5000, threaded=True)