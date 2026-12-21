import cv2
from ultralytics import YOLO
from pathlib import Path
from datetime import datetime

# Load YOLO face detection model
MODEL_PATH = Path("models/yolov8n-face-lindevs.pt")

model = YOLO(str(MODEL_PATH))

# Open webcam
CAMERA_INDEX = 0
camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Error: Webcam not available.")
    raise SystemExit

print("Online Meeting Monitoring Started")
print("Press Q to exit")

while True:
    ret, frame = camera.read()

    if not ret:
        print("Unable to capture video.")
        break

    # Detect faces
    results = model.predict(
        source=frame,
        conf=0.45,
        verbose=False
    )

    face_count = 0

    for result in results:
        for box in result.boxes:
            face_count += 1

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            confidence = float(box.conf[0])

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Display confidence
            cv2.putText(
                frame,
                f"Face {confidence:.2f}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # Meeting statistics
    cv2.putText(
        frame,
        f"Participants Visible: {face_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    status = "Participant Present" if face_count > 0 else "No Face Detected"

    cv2.putText(
        frame,
        status,
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Display date and time
    current_time = datetime.now().strftime(
        "%d-%m-%Y %H:%M:%S"
    )

    cv2.putText(
        frame,
        current_time,
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    # Display meeting monitoring window
    cv2.imshow("Online Meeting Monitoring System", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Meeting Monitoring Stopped")
