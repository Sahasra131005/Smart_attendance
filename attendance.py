import cv2
from deepface import DeepFace
import pandas as pd
from datetime import datetime
import os

attendance_file = "attendance.csv"

if not os.path.exists(attendance_file):
    df = pd.DataFrame(columns=["Name", "Date", "Time"])
    df.to_csv(attendance_file, index=False)

known_faces = {
    "Sahasra": "Images/Sahasra.jpg",
    "Shishira": "Images/Shishira.jpg",
    "Jagan": "Images/Jagan.jpg",
    "Lakshmi": "Images/Lakshmi.jpg"}

cap = cv2.VideoCapture(0)

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    for name, img_path in known_faces.items():
        try:
            result = DeepFace.verify(
                frame,
                img_path,
                enforce_detection=False
            )

            if result["verified"]:
                now = datetime.now()
                date = now.strftime("%Y-%m-%d")
                time = now.strftime("%H:%M:%S")

                df = pd.read_csv(attendance_file)

                if not ((df["Name"] == name) & (df["Date"] == date)).any():
                    df.loc[len(df)] = [name, date, time]
                    df.to_csv(attendance_file, index=False)
                    print(f"Attendance marked for {name}")
        except:
            pass

    cv2.imshow("Smart Attendance", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
