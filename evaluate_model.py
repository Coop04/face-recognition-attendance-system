import os
import cv2
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# -----------------------------
# Paths
# -----------------------------
DATASET_DIR = "datasets"
ARCFACE_MODEL = "arcface.onnx"
HAAR_MODEL = "haarcascade_frontalface_default.xml"

THRESHOLD = 0.45

# -----------------------------
# Load models
# -----------------------------
face_cascade = cv2.CascadeClassifier(HAAR_MODEL)
recognizer = cv2.FaceRecognizerSF.create(ARCFACE_MODEL, "")

# -----------------------------
# Get embedding
# -----------------------------
def get_embedding(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 3)

    if len(faces) == 0:
        return None

    x, y, w, h = faces[0]
    face = img[y:y+h, x:x+w]

    if face.size == 0:
        return None

    face = cv2.resize(face, (112, 112))
    return recognizer.feature(face)

# -----------------------------
# Load dataset
# -----------------------------
data = []
labels = []

for person in os.listdir(DATASET_DIR):
    person_path = os.path.join(DATASET_DIR, person)
    if not os.path.isdir(person_path):
        continue

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        emb = get_embedding(img)
        if emb is not None:
            data.append(emb)
            labels.append(person)

print(f"Total samples: {len(data)}")

# -----------------------------
# Compare embeddings
# -----------------------------
y_true = []
y_pred = []

for i in range(len(data)):
    best_score = 0
    pred_label = "Unknown"

    for j in range(len(data)):
        if i == j:
            continue

        score = recognizer.match(
            data[i], data[j], cv2.FaceRecognizerSF_FR_COSINE
        )

        if score > best_score and score > THRESHOLD:
            best_score = score
            pred_label = labels[j]

    y_true.append(labels[i])
    y_pred.append(pred_label)

# -----------------------------
# Metrics
# -----------------------------
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
cm = confusion_matrix(y_true, y_pred)

# -----------------------------
# Results
# -----------------------------
print("\n===== MODEL EVALUATION =====")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nConfusion Matrix:")
print(cm)