import os
import cv2
import numpy as np

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

skip = 0
face_data = []
data_path = './data/'
os.makedirs(data_path, exist_ok=True)

file_name = input("Enter the name of the person: ")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_frame, 1.3, 5)
    faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)

    if len(faces) > 0:
        skip += 1
        x, y, w, h = faces[0]

        offset = 5
        x1, y1 = max(x - offset, 0), max(y - offset, 0)
        x2 = min(x + w + offset, frame.shape[1])
        y2 = min(y + h + offset, frame.shape[0])

        face_section = frame[y1:y2, x1:x2]
        face_selection = cv2.resize(face_section, (100, 100))

        if skip % 10 == 0:
            face_data.append(face_selection)
            print(len(face_data))

        cv2.imshow("Face", face_selection)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)

    cv2.imshow("Frame", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

if face_data:
    face_data = np.asarray(face_data)
    face_data = face_data.reshape((face_data.shape[0], -1))
    print(face_data.shape)
    np.save(os.path.join(data_path, file_name + '.npy'), face_data)
    print("Data successfully saved at " + os.path.join(data_path, file_name + '.npy'))
else:
    print("No face data collected.")

#pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
#pip install opencv-python

#python -c "import cv2; print(cv2.__version__); print([l for l in cv2.getBuildInformation().splitlines() if 'GUI' in l or 'Win32' in l])"
