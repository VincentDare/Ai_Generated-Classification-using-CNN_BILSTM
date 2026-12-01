import cv2

# Tambahkan 'r' di depan tanda petik
video_path = r"C:\Project\Project_testing\stellachritstie_002.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Gagal membuka file video. Periksa kembali path atau format videonya!")
else:
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0

    print(f"Total Frame : {total_frames}")
    print(f"FPS         : {fps}")
    print(f"Durasi      : {duration:.2f} detik")

cap.release()