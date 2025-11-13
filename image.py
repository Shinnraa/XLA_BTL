# -*- coding: utf-8 -*-
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import cv2
import json
from tensorflow.keras.models import load_model
import os
import traceback

# --- Tải Model và Classes ---
print("🔹 Đang tải model CNN...")
try:
    model = load_model('C:/Users/long/python/XLA/cnn_model.h5', compile=False)
    with open('C:/Users/long/python/XLA/classes.json', 'r', encoding='utf-8') as f:
        classes = {int(k): v for k, v in json.load(f).items()}
    print(f"✅ Đã tải model và {len(classes)} lớp cảm xúc.")
except Exception as e:
    print(f"❌ Lỗi khi tải model: {e}")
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

# --- Hàm đọc ảnh (Sửa lỗi tiếng Việt) ---
def read_image_with_unicode(file_path):
    try:
        n = np.fromfile(file_path, np.uint8)
        img = cv2.imdecode(n, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Không thể decode ảnh. File có thể bị hỏng.")
        return img
    except Exception as e:
        print(f"Lỗi đọc ảnh tại {file_path}: {e}")
        return None

# --- Hàm in kết quả ra ô Text ---
def print_to_output(message):
    """Hàm này sẽ in text vào ô output_text_area"""
    try:
        output_text_area.config(state=tk.NORMAL) # Mở khóa ô text
        output_text_area.delete("1.0", tk.END) # Xóa nội dung cũ
        output_text_area.insert(tk.END, message) # Thêm nội dung mới
        output_text_area.config(state=tk.DISABLED) # Khóa lại (chỉ đọc)
    except Exception as e:
        print(f"Lỗi khi in ra ô text: {e}")

# --- Hàm dự đoán (Phiên bản DEBUG) ---
# --- Hàm dự đoán (Phiên bản SỬA LỖI HIỂN THỊ) ---
def predict_image():
    file_path = filedialog.askopenfilename(
        title="Chọn ảnh khuôn mặt",
        filetypes=[("Image files", "*.jpg;*.jpeg;*.png")]
    )
    if not file_path:
        return

    try:
        # 1. Đọc ảnh màu
        frame = read_image_with_unicode(file_path)
        if frame is None:
            messagebox.showerror("Lỗi", "Không thể đọc file ảnh.")
            return

        # 2. Phát hiện khuôn mặt (dùng ảnh xám)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
        )
        
        if len(faces) == 0:
            print_to_output("Không tìm thấy khuôn mặt nào!")
            
            # --- PHẦN BỊ THIẾU CỦA BẠN NẰM Ở ĐÂY ---
            # Hiển thị ảnh gốc (dù không tìm thấy mặt)
            img_show = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img_show = img_show.resize((480, 480), Image.Resampling.LANCZOS) # Giữ 480x480
            img_tk = ImageTk.PhotoImage(img_show)
            lbl_img.config(image=img_tk)
            lbl_img.image = img_tk
            lbl_img.update_idletasks() # Ép nó vẽ lại
            # ------------------------------------
            return

        (x, y, w, h) = faces[0]

        # 3. Cắt vùng khuôn mặt TỪ ẢNH MÀU GỐC
        face_roi = frame[y:y+h, x:x+w]
        
        # 4. Xử lý ảnh (resize 96x96)
        img_resized = cv2.resize(face_roi, (96, 96)) # SỬA 96x96
        
        # 5. Mở rộng chiều batch (1, 96, 96, 3)
        img_batch = np.expand_dims(img_resized, axis=0) 
        
        # 6. Dự đoán
        predictions_array = model.predict(img_batch)[0] # Dùng img_batch
        pred_index = np.argmax(predictions_array)
        label = classes[pred_index]
        confidence = predictions_array[pred_index] * 100

        # 7. Vẽ hộp và hiển thị ảnh
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # --- PHẦN BỊ THIẾU CỦA BẠN NẰM Ở ĐÂY ---
        img_show = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        img_show = img_show.resize((480, 480), Image.Resampling.LANCZOS) # Giữ 480x480
        img_tk = ImageTk.PhotoImage(img_show)
        lbl_img.config(image=img_tk)
        lbl_img.image = img_tk
        lbl_img.update_idletasks() # Ép nó vẽ lại
        # ------------------------------------

        # 8. Hiển thị kết quả text
        new_text = f"Kết quả: {label}  |  Độ tin cậy: {confidence:.2f}%"
        print_to_output(new_text)

    except Exception as e:
        print("\n--- !!! GẶP LỖI NGHIÊM TRỌNG !!! ---")
        print(f"Lỗi trong hàm predict_image: {e}") 
        traceback.print_exc()
        try:
            print_to_output(f"Lỗi: {e}")
        except:
            pass
        messagebox.showerror("Lỗi", f"Lỗi xử lý ảnh:\n{e}")

# --- Giao diện Tkinter ---
root = tk.Tk()
root.title(" Nhận dạng Cảm xúc Khuôn mặt (v_Text)")
root.geometry("600x750") # Tăng chiều cao lên 1 chút
root.config(bg="#f3f4f6")
root.resizable(False, False)

lbl_title = tk.Label(
    root,
    text="HỆ THỐNG NHẬN DẠNG CẢM XÚC KHUÔN MẶT",
    font=("Arial", 15, "bold"),
    bg="#f3f4f6",
    fg="#2c3e50"
)
lbl_title.pack(pady=20)

# Frame chính (chỉ chứa nút và ảnh)
frame_main = tk.Frame(root, bg="white", relief="groove", bd=2)
frame_main.pack(padx=20, pady=10, fill="x") # Bỏ fill="both", expand=True

btn_select = tk.Button(
    frame_main,
    text="Chọn ảnh",
    font=("Arial", 12, "bold"),
    command=predict_image,
    bg="#3498db",
    fg="white",
    width=20
)
btn_select.pack(pady=20)

lbl_img = tk.Label(frame_main, bg="white")
lbl_img.pack(padx=10, pady=10)


lbl_output_title = tk.Label(
    root,
    text="--- KẾT QUẢ ---",
    font=("Arial", 12, "bold"),
    bg="#f3f4f6"
)
lbl_output_title.pack(pady=(10, 0))

output_text_area = tk.Text(
    root,
    height=2, 
    width=60,
    font=("Arial", 14),
    relief="sunken",
    bd=2
)
output_text_area.pack(pady=10, padx=20, fill="x")
output_text_area.insert(tk.END, "Kết quả.")
output_text_area.config(state=tk.DISABLED) 

root.mainloop()