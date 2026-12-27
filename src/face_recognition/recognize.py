import os
import cv2
import numpy as np

data_path = './data/'
K = 5

# Set to a number (e.g. 9000) to label strangers as "Unknown".
# Leave as None first, run with PRINT_DIST = True, and look at the values for your own face.
UNKNOWN_THRESHOLD = None
PRINT_DIST = True


def knn(train_x, train_y, test, k=5):
    dist = np.linalg.norm(train_x - test, axis=1)
    idx = np.argsort(dist)[:k]
    labels, counts = np.unique(train_y[idx], return_counts=True)
    return labels[np.argmax(counts)], dist[idx[0]]


# ---- Load training data ----
face_data, labels, names = [], [], {}
class_id = 0

for fx in sorted(os.listdir(data_path)):
    if fx.endswith('.npy'):
        names[class_id] = fx[:-4]
        data = np.load(os.path.join(data_path, fx)).astype(np.float32)
        face_data.append(data)
        labels.append(np.full(data.shape[0], class_id))
        class_id += 1

if not face_data:
    raise SystemExit("No .npy files found in ./data/. Run facesDataCollection.py first.")

train_x = np.concatenate(face_data, axis=0)
train_y = np.concatenate(labels, axis=0)
print("Loaded people:", list(names.values()), "| samples:", train_x.shape)

# ---- Live recognition ----
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

print("Click the video window and press 'q' to quit.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            offset = 5
            x1, y1 = max(x - offset, 0), max(y - offset, 0)
            x2 = min(x + w + offset, frame.shape[1])
            y2 = min(y + h + offset, frame.shape[0])

            face = cv2.resize(frame[y1:y2, x1:x2], (100, 100))
            pred, dist = knn(train_x, train_y, face.flatten().astype(np.float32), K)

            name = names[int(pred)]
            if UNKNOWN_THRESHOLD is not None and dist > UNKNOWN_THRESHOLD:
                name = "Unknown"

            if PRINT_DIST:
                print(f"{name}: distance = {dist:.0f}")

            cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)

        cv2.imshow("Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
except KeyboardInterrupt:
    pass
finally:
    cap.release()
    cv2.destroyAllWindows()
