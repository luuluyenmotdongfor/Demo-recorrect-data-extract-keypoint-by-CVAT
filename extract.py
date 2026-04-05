import cv2
import mediapipe as mp
import pandas as pd

# 1. Khởi tạo MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

# ĐIỀN TÊN VIDEO MỚI CỦA CẬU VÀO ĐÂY:
video_name = 'D0103N.mp4' 
cap = cv2.VideoCapture(video_name)

data = []
frame_idx = 0
print(f"Đang trích xuất dữ liệu từ {video_name}...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    
    x, y, z = None, None, None

    if results.multi_hand_landmarks:
        # Lấy tọa độ điểm Cổ tay (Wrist)
        wrist = results.multi_hand_landmarks[0].landmark[mp_hands.HandLandmark.WRIST] 
        x, y, z = wrist.x, wrist.y, wrist.z

    data.append({'frame': frame_idx, 'X': x, 'Y': y, 'Z': z})
    frame_idx += 1

cap.release()

pd.DataFrame(data).to_csv('raw_data.csv', index=False)
print("=> XONG PHASE 1! Đã xuất file raw_data.csv. Mở ra xem frame nào bị rỗng (,,,) nhé!")