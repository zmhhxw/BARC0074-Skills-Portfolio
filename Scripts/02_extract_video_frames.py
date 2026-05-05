import cv2
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

video_path = os.path.join(PROJECT_ROOT, "data_raw", "video", "source_video.mp4")
output_folder = os.path.join(PROJECT_ROOT, "data_raw", "video_frames")

os.makedirs(output_folder, exist_ok=True)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise FileNotFoundError(f"Cannot open video: {video_path}")

fps = cap.get(cv2.CAP_PROP_FPS)
interval_seconds = 5
frame_interval = int(fps * interval_seconds)

frame_count = 0
saved_count = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    if frame_count % frame_interval == 0:
        output_path = os.path.join(output_folder, f"frame_{saved_count:04d}.jpg")
        cv2.imwrite(output_path, frame)
        saved_count += 1

    frame_count += 1

cap.release()

print(f"Saved {saved_count} frames.")