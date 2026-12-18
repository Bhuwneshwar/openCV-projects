import cv2
import os
import numpy as np

DATASET_DIR = "dataset"
TRAINER_DIR = "trainer"
os.makedirs(TRAINER_DIR, exist_ok=True)

recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

faces = []
ids = []
label_map = {}
current_id = 0

print("Training started...")

for person_name in os.listdir(DATASET_DIR):
    person_path = os.path.join(DATASET_DIR, person_name)
    if not os.path.isdir(person_path):
        continue

    label_map[current_id] = person_name
    print(f"Processing: {person_name} (ID: {current_id})")

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        faces.append(img)
        ids.append(current_id)

    current_id += 1

if len(faces) == 0:
    print("No faces found in dataset!")
    exit()

recognizer.train(faces, np.array(ids))
recognizer.save(os.path.join(TRAINER_DIR, "trainer.yml"))

# Save label map
with open(os.path.join(TRAINER_DIR, "labels.txt"), "w") as f:
    for id_, name in label_map.items():
        f.write(f"{id_}:{name}\n")

print("Training completed successfully!")
print(f"Model saved in {TRAINER_DIR}/")
