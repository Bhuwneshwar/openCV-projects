from flask import Flask, Response
import cv2
import os
import time
import numpy as np

app = Flask(__name__)

# ========== SETTINGS ==========
DATASET_DIR = "dataset"
TRAINER_DIR = "trainer"
MODEL_PATH = os.path.join(TRAINER_DIR, "trainer.yml")
LABEL_MAP_PATH = os.path.join(TRAINER_DIR, "label_map.npy")

MAX_SAMPLES = 40
CONFIDENCE_THRESHOLD = 85
MIN_UNKNOWN_FRAMES = 8
FACE_SIZE = (200, 200)
# ==============================

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(TRAINER_DIR, exist_ok=True)

# ---------- Cascades (aapke working style) ----------
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier("haarcascade_eye.xml")
nose_cascade = cv2.CascadeClassifier("haarcascade_mcs_nose.xml")
mouth_cascade = cv2.CascadeClassifier("haarcascade_mcs_mouth.xml")

if face_cascade.empty():
    print("ERROR: haarcascade_frontalface_default.xml nahi mila (same folder mein rakho)")
    exit()

print("Cascades loaded:")
print(f"  Face : OK")
print(f"  Eye  : {'OK' if not eye_cascade.empty() else 'MISSING'}")
print(f"  Nose : {'OK' if not nose_cascade.empty() else 'MISSING'}")
print(f"  Mouth: {'OK' if not mouth_cascade.empty() else 'MISSING'}")


def is_complete_face(gray_face):
    """Eyes + Nose + Mouth structure check (safe, no crash)"""
    if gray_face is None or gray_face.size == 0:
        return False

    h, w = gray_face.shape[:2]
    if w < 70 or h < 70:
        return False

    has_eye = has_nose = has_mouth = False

    # Eyes
    if not eye_cascade.empty():
        try:
            eyes = eye_cascade.detectMultiScale(
                gray_face, 1.15, 3, minSize=(10, 10), maxSize=(w // 2, h // 2)
            )
            has_eye = len(eyes) >= 1
        except cv2.error:
            has_eye = False
    else:
        has_eye = True

    # Nose
    if not nose_cascade.empty():
        try:
            noses = nose_cascade.detectMultiScale(
                gray_face, 1.15, 3, minSize=(12, 12), maxSize=(w // 2, h // 2)
            )
            has_nose = len(noses) >= 1
        except cv2.error:
            has_nose = False
    else:
        has_nose = True

    # Mouth (lower half)
    if not mouth_cascade.empty():
        try:
            lower = gray_face[h // 2 :, :]
            if lower.size > 0:
                mouths = mouth_cascade.detectMultiScale(
                    lower, 1.15, 3, minSize=(12, 8), maxSize=(w // 2, h // 2)
                )
                has_mouth = len(mouths) >= 1
        except cv2.error:
            has_mouth = False
    else:
        has_mouth = True

    return has_eye and has_nose and has_mouth


def load_model():
    if not os.path.exists(MODEL_PATH):
        print("[INFO] No model — pehla complete face auto enroll hoga")
        return None, {}
    try:
        rec = cv2.face.LBPHFaceRecognizer_create()
        rec.read(MODEL_PATH)
        lm = {}
        if os.path.exists(LABEL_MAP_PATH):
            lm = np.load(LABEL_MAP_PATH, allow_pickle=True).item()
        print(f"[OK] Model loaded | Persons: {len(lm)}")
        return rec, lm
    except Exception as e:
        print("[WARN] Model load:", e)
        return None, {}


def save_model(rec, lm):
    rec.write(MODEL_PATH)
    np.save(LABEL_MAP_PATH, lm)
    print("[OK] Model saved")


def get_next_id(lm):
    return max(lm.keys()) + 1 if lm else 0


# ---------- Globals ----------
IP_WEBCAM_URL = None
recognizer = None
label_map = {}
unknown_counter = 0
enrolling = False
cooldown_until = 0


def generate_frames():
    global recognizer, label_map, unknown_counter, enrolling, cooldown_until

    cap = cv2.VideoCapture(IP_WEBCAM_URL)
    if not cap.isOpened():
        print("IP Webcam fail:", IP_WEBCAM_URL)
        return

    print("Camera connected...")
    recognizer, label_map = load_model()

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        frame = cv2.resize(frame, (480, 360))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.15, 5, minSize=(70, 70))

        now = time.time()
        face_found = False
        current_unknown = False

        for (x, y, w, h) in faces:
            face_found = True
            roi = gray[y : y + h, x : x + w]
            if roi.size == 0:
                continue
            roi_resized = cv2.resize(roi, FACE_SIZE)

            name = "Unknown"
            color = (0, 0, 255)

            if recognizer is not None:
                try:
                    lid, conf = recognizer.predict(roi_resized)
                    if conf < CONFIDENCE_THRESHOLD:
                        base = label_map.get(lid, f"ID_{lid}")
                        if is_complete_face(roi):
                            name = base
                            color = (0, 255, 0)      # green = full structure + known
                        else:
                            name = base + "?"
                            color = (0, 165, 255)    # orange = known but features weak
                        current_unknown = False
                    else:
                        current_unknown = True
                        name = f"Unknown ({int(conf)})"
                except Exception:
                    current_unknown = True
            else:
                current_unknown = True

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, name, (x, max(18, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

            # small feature marks (optional visual)
            if is_complete_face(roi):
                cv2.putText(frame, "E+N+M", (x, y + h + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        # Unknown counter
        if enrolling or now < cooldown_until:
            unknown_counter = 0
        elif face_found and current_unknown:
            unknown_counter += 1
        elif face_found and not current_unknown:
            unknown_counter = 0

        status = f"Persons:{len(label_map)}  Unknown:{unknown_counter}/{MIN_UNKNOWN_FRAMES}"
        cv2.putText(frame, status, (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # ========== AUTO ENROLL (complete faces only) ==========
        if (not enrolling) and unknown_counter >= MIN_UNKNOWN_FRAMES and now >= cooldown_until:
            enrolling = True
            unknown_counter = 0
            print("\n>>> NEW PERSON → capturing complete faces (Eyes+Nose+Mouth)...")

            new_id = get_next_id(label_map)
            person_name = f"Person_{new_id:03d}"
            person_dir = os.path.join(DATASET_DIR, person_name)
            os.makedirs(person_dir, exist_ok=True)

            count = 0
            faces_list = []
            labels_list = []

            while count < MAX_SAMPLES:
                ret2, frame2 = cap.read()
                if not ret2:
                    time.sleep(0.03)
                    continue

                frame2 = cv2.resize(frame2, (480, 360))
                gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
                faces2 = face_cascade.detectMultiScale(gray2, 1.15, 5, minSize=(70, 70))

                saved = False
                for (x2, y2, w2, h2) in faces2:
                    r = gray2[y2 : y2 + h2, x2 : x2 + w2]
                    if r.size == 0 or min(r.shape[:2]) < 60:
                        continue

                    if not is_complete_face(r):
                        cv2.rectangle(frame2, (x2, y2), (x2 + w2, y2 + h2), (0, 0, 255), 2)
                        cv2.putText(frame2, "Need E+N+M", (x2, y2 - 6),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
                        continue

                    img = cv2.resize(r, FACE_SIZE)
                    count += 1
                    cv2.imwrite(os.path.join(person_dir, f"{count}.jpg"), img)
                    faces_list.append(img)
                    labels_list.append(new_id)
                    saved = True

                    cv2.rectangle(frame2, (x2, y2), (x2 + w2, y2 + h2), (0, 255, 255), 2)
                    cv2.putText(frame2, f"OK {count}/{MAX_SAMPLES}", (x2, y2 - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                    break

                cv2.putText(frame2, f"CAPTURING: {person_name}", (6, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                cv2.putText(frame2, f"{count}/{MAX_SAMPLES} (Eyes+Nose+Mouth only)", (6, 48),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                ret_b, buf = cv2.imencode(".jpg", frame2, [cv2.IMWRITE_JPEG_QUALITY, 55])
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")

                if count >= MAX_SAMPLES:
                    break
                time.sleep(0.07 if saved else 0.03)

            # Train
            if count >= 20:
                try:
                    if recognizer is None:
                        recognizer = cv2.face.LBPHFaceRecognizer_create()
                        recognizer.train(faces_list, np.array(labels_list))
                    else:
                        recognizer.update(faces_list, np.array(labels_list))
                    label_map[new_id] = person_name
                    save_model(recognizer, label_map)
                    print(f">>> TRAINED: {person_name} ({count} complete faces)")
                except Exception as e:
                    print("Train error:", e)
            else:
                print(f"[WARN] Sirf {count} complete faces — train skip")

            enrolling = False
            cooldown_until = time.time() + 5
            unknown_counter = 0
            continue

        ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 55])
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
        time.sleep(0.03)

    cap.release()


@app.route("/")
def index():
    return """
    <html>
    <head>
      <title>Auto Face E+N+M</title>
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <style>
        body{background:#111;color:#fff;text-align:center;font-family:Arial;margin:0;padding:8px}
        img{max-width:100%;border:2px solid #0f0}
      </style>
    </head>
    <body>
      <h2>Auto Face (Eyes + Nose + Mouth)</h2>
      <p>Green = Known name | Orange = Known weak | Red = Unknown | Yellow = Capturing</p>
      <img src="/video_feed">
    </body>
    </html>
    """


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    print("\n===== Auto Face System (E+N+M) =====")
    ip = input("IP Webcam (e.g. 192.168.1.5:8080): ").strip()
    if not ip.startswith("http"):
        ip = "http://" + ip
    if not ip.endswith("/video"):
        ip = ip.rstrip("/") + "/video"
    IP_WEBCAM_URL = ip
    print("URL →", IP_WEBCAM_URL)
    print("Browser → http://PHONE_IP:5000")
    print("Capture only when Eyes + Nose + Mouth visible\n")
    app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)