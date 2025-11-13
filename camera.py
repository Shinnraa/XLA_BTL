# -*- coding: utf-8 -*-
import numpy as np
import tensorflow as tf
import json
import cv2
from PIL import ImageFont, ImageDraw, Image
import os

# --- Tải Model và Classes (Sử dụng đường dẫn tuyệt đối như file GUI.py) ---
print("🔹 Đang tải model CNN (Transfer Learning)...")
try:
    model_path = 'C:/Users/long/python/XLA/cnn_model.h5'
    classes_path = 'C:/Users/long/python/XLA/classes.json'
    
    model = tf.keras.models.load_model(model_path, compile=False)
    with open(classes_path, 'r', encoding='utf-8') as f:
        classes = {int(k): v for k, v in json.load(f).items()}
    print(f"✅ Đã tải model và {len(classes)} lớp cảm xúc.")
except Exception as e:
    print(f"❌ Lỗi khi tải model: {e}")
    print(f"Hãy chắc chắn file 'cnn_model.h5' và 'classes.json' có tại: C:/Users/long/python/XLA/")
    exit()

# --- Tải Bộ phát hiện khuôn mặt (Haar Cascade) ---
print("🔹 Đang tải bộ phát hiện khuôn mặt...")
try:
    haar_file = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
    if not os.path.exists(haar_file):
        raise FileNotFoundError(f"Không tìm thấy file: {haar_file}")
    face_cascade = cv2.CascadeClassifier(haar_file)
    print("✅ Đã tải bộ phát hiện khuôn mặt.")
except Exception as e:
    print(f"❌ Lỗi khi tải Haar Cascade: {e}")
    exit()

# --- Mở camera ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Không thể mở camera.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# --- Load font Unicode (Giữ nguyên) ---
font_paths = [
    "C:/Windows/Fonts/arial.ttf",
    "arial.ttf", # Cho Windows
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", # Cho Linux
    "/System/Library/Fonts/Supplemental/Arial.ttf" # Cho macOS
]
font_path = None
for path in font_paths:
    if os.path.exists(path):
        font_path = path
        break

if font_path:
    print(f"Sử dụng font: {font_path}")
    font = ImageFont.truetype(font_path, 20)
    font_small = ImageFont.truetype(font_path, 15)
else:
    print("Không tìm thấy font. Chữ có thể bị lỗi.")
    font = ImageFont.load_default()
    font_small = ImageFont.load_default()

# --- Vòng lặp chính ---
while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    frame = cv2.flip(frame, 1)
    
    # Dùng ảnh xám CHỈ ĐỂ PHÁT HIỆN
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 1. Phát hiện khuôn mặt
    faces = face_cascade.detectMultiScale(
        gray_frame, 
        scaleFactor=1.1, 
        minNeighbors=5, 
        minSize=(50, 50)
    )
    
    # Chuẩn bị để vẽ bằng PIL
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    # 2. Xử lý từng khuôn mặt
    for (x, y, w, h) in faces:
        try:
            # A. Cắt vùng khuôn mặt TỪ ẢNH MÀU GỐC
            face_roi = frame[y:y+h, x:x+w]
            
            # B. Xử lý ảnh (resize 96x96, ẢNH MÀU)
            img_resized = cv2.resize(face_roi, (96, 96)) # <-- SỬA 96x96
            
            # C. Mở rộng chiều batch (1, 96, 96, 3)
            img_batch = np.expand_dims(img_resized, axis=0) 
            
            # D. KHÔNG cần chuẩn hóa, Lớp Rescaling trong model sẽ lo.
            #    KHÔNG cần expand dims kênh màu, vì đã là 3 kênh.

            # E. Dự đoán
            predictions_array = model.predict(img_batch)[0]
            pred_index = np.argmax(predictions_array)
            label = classes[pred_index]
            confidence = predictions_array[pred_index] * 100
            
            # F. Vẽ kết quả
            color = (0, 255, 0) # Xanh lá
            
            # Vẽ box
            draw.rectangle([(x, y), (x + w, y + h)], outline=color, width=2)
            
            # Vẽ nền cho chữ
            text_bbox = draw.textbbox((x, y - 20), f"{label} ({confidence:.0f}%)", font=font)
            draw.rectangle([text_bbox[0], text_bbox[1], text_bbox[2]+5, text_bbox[3]], fill=color)
            
            # Vẽ chữ
            draw.text((x + 3, y - 20), f"{label} ({confidence:.0f}%)", font=font, fill=(0, 0, 0)) # Chữ đen
            
        except Exception as e:
            print(f"Lỗi khi xử lý khuôn mặt: {e}")
            
    # Vẽ thông tin chung
    h, w = frame.shape[:2]
    draw.rectangle([(0, 0), (w, 30)], fill=(0, 0, 0, 180))
    draw.text((10, 5), f"Phat hien: {len(faces)} khuon mat", font=font, fill=(0, 255, 255))
    draw.text((w - 100, 5), "Q: Thoat", font=font, fill=(255, 255, 255))
    
    # Chuyển PIL Image về OpenCV frame
    frame = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    cv2.imshow("Nhan dien cam xuc - (An Q de thoat)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Giải phóng tài nguyên
cap.release()
cv2.destroyAllWindows()