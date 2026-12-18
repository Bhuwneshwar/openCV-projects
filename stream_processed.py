from flask import Flask, Response
import cv2
import time

app = Flask(__name__)

# ========== Your IP Webcam URL ==========
IP_WEBCAM_URL = "http://100.95.30.218:8080/video"   # Important: add /video
# ========================================

WIDTH = 640
HEIGHT = 480
FPS = 12

def generate_frames():
    cap = cv2.VideoCapture(IP_WEBCAM_URL)
    
    if not cap.isOpened():
        print("Error: Cannot connect to IP Webcam")
        print("Check the URL and make sure IP Webcam server is running")
        return

    print("Successfully connected to IP Webcam")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # ========== OpenCV Processing ==========
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)  # Convert back to 3 channels

        # Draw something
        cv2.rectangle(frame, (30, 30), (300, 120), (0, 255, 0), 2)
        cv2.putText(frame, "Processed Stream", (40, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        # ======================================

        # Encode as JPEG
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        time.sleep(1 / FPS)

    cap.release()


@app.route('/')
def index():
    return '''
    <html>
        <head><title>Processed OpenCV Stream</title></head>
        <body style="background:#111; color:white; text-align:center; font-family:Arial;">
            <h2>OpenCV Processed Stream</h2>
            <img src="/video_feed" style="max-width:95%; border:3px solid #0f0;">
        </body>
    </html>
    '''


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    print("Starting processed stream server...")
    print("Open this on any device → http://YOUR_PHONE_IP:5000")
    app.run(host='0.0.0.0', port=5000, threaded=True)