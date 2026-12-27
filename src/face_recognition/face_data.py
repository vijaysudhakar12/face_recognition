import cv2
import numpy as np

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

skip = 0
face_data = []
data_path = './data/'

file_name = input("Enter the name of the person: ")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_frame, 1.3, 5)

    if len(faces) == 0:
        continue
    k=1
    faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)

    skip += 1

    for face in faces[:1]:
        (x, y, w, h) = face

        offset = 5
        face_section = frame[y-offset:y+h+offset, x-offset:x+w+offset]
        face_selection = cv2.resize(face_section, (100, 100))

        if skip % 10 == 0:
            face_data.append(face_selection)
            print(len(face_data))

        cv2.imshow(str(k), face_selection)
        k+= 1
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)

    cv2.imshow("Frame", frame)

    key_pressed = cv2.waitKey(1) & 0xFF
    if key_pressed == ord('q'):
        break

face_data = np.asarray(face_data)
face_data = face_data.reshape((face_data.shape[0], -1))
print(face_data.shape)

np.save(data_path + file_name + '.npy', face_data)
print("Data successfully saved at " + data_path + file_name + '.npy')

cap.release()
cv2.destroyAllWindows()