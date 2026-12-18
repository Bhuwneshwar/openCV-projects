import cv2

# Replace with your IP Webcam address
#url = "http://192.168.1.5:8080/video"
url = "http://100.95.30.218:8080/video"

cap = cv2.VideoCapture(url)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Your OpenCV processing here
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Save or process frame
    cv2.imwrite("frame.jpg", gray)   # example

    # Press Ctrl+C to stop
