import cv2
import os
import numpy as np
from PIL import Image

# ========== Configuration ==========
DATASET_DIR = "dataset"
TRAINER_DIR = "trainer"
MODEL_PATH = os.path.join(TRAINER_DIR, "trainer.yml")
LABEL_MAP_PATH = os.path.join(TRAINER_DIR, "label_map.npy")
# ===================================

os.makedirs(TRAINER_DIR, exist_ok=True)

def get_images_and_labels(dataset_path=DATASET_DIR):
    faces = []
    labels = []
    label_map = {}          # id → name
    current_id = 0

    if not os.path.exists(dataset_path):
        print(f"[Error] Dataset folder not found: {dataset_path}")
        return [], np.array([]), {}

    person_folders = sorted([f for f in os.listdir(dataset_path) 
                             if os.path.isdir(os.path.join(dataset_path, f))])

    if not person_folders:
        print("[Error] No person folders found in dataset/")
        return [], np.array([]), {}

    print(f"Found {len(person_folders)} persons:\n")

    for person_name in person_folders:
        person_path = os.path.join(dataset_path, person_name)
        label_map[current_id] = person_name
        print(f"  → ID {current_id} : {person_name}")

        image_count = 0
        for img_name in os.listdir(person_path):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            img_path = os.path.join(person_path, img_name)
            try:
                # Grayscale + resize for consistency
                img = Image.open(img_path).convert('L')
                img_np = np.array(img, 'uint8')
                img_np = cv2.resize(img_np, (200, 200))

                faces.append(img_np)
                labels.append(current_id)
                image_count += 1
            except Exception as e:
                print(f"    Skipping {img_name}: {e}")

        print(f"    Loaded {image_count} images")
        current_id += 1

    return faces, np.array(labels), label_map


def train():
    print("\n========== Training Started ==========\n")

    faces, labels, label_map = get_images_and_labels()

    if len(faces) == 0:
        print("No faces found. Please collect data first.")
        return

    print(f"\nTotal faces: {len(faces)}")
    print(f"Total persons: {len(label_map)}")

    # Create LBPH Recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    print("\nTraining model... Please wait...")
    recognizer.train(faces, labels)

    # Save model
    recognizer.write(MODEL_PATH)
    np.save(LABEL_MAP_PATH, label_map)

    print("\n========== Training Completed ==========")
    print(f"Model saved → {MODEL_PATH}")
    print(f"Label map saved → {LABEL_MAP_PATH}")
    print("\nLabel Map:")
    for id, name in label_map.items():
        print(f"  {id} → {name}")


if __name__ == "__main__":
    train()
