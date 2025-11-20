"""
Main module - Giao diện chính của ứng dụng đếm cá
Sử dụng các module xử lý để đếm cá
"""
import cv2
import numpy as np
import sys
import os
from modules.video_processor import process_video

# --- HELPER FUNCTION ---
def get_resource_path(relative_path):
    """Get absolute path to resource, works for dev and for PyInstaller"""
    if getattr(sys, 'frozen', False) and hasattr(sys, '_MEIPASS'):
        base_path = os.path.dirname(sys.executable)
    else:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# --- GLOBAL VARIABLES ---
menu_choice = 0 
start_choice = 0

def draw_button(screen, x, y, w, h, text, bg_color, text_color, border_color):
    """Vẽ nút bấm đẹp với viền và bóng"""
    # Bóng nút (shadow)
    cv2.rectangle(screen, (x+5, y+5), (x+w+5, y+h+5), (30, 30, 30), -1)
    # Nền nút
    cv2.rectangle(screen, (x, y), (x+w, y+h), bg_color, -1)
    # Viền nút
    cv2.rectangle(screen, (x, y), (x+w, y+h), border_color, 3)
    # Text
    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
    text_x = x + (w - text_size[0]) // 2
    text_y = y + (h + text_size[1]) // 2
    cv2.putText(screen, text, (text_x, text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)

def handle_menu_click(event, x, y, flags, param):
    """Xử lý click chuột trên menu"""
    global menu_choice
    
    if event == cv2.EVENT_LBUTTONDOWN:
        if 175 <= y <= 235 and 150 <= x <= 450:
            print("Nguoi dung chon DEM TIEP")
            menu_choice = 1
        elif 260 <= y <= 320 and 150 <= x <= 450:
            print("Nguoi dung chon THOAT")
            menu_choice = 2

def handle_start_click(event, x, y, flags, param):
    """Xử lý click chuột trên màn hình bắt đầu"""
    global start_choice
    
    if event == cv2.EVENT_LBUTTONDOWN:
        if 200 <= y <= 260 and 150 <= x <= 450:
            print("Nguoi dung chon BAT DAU DEM")
            start_choice = 1
        elif 285 <= y <= 345 and 150 <= x <= 450:
            print("Nguoi dung chon THOAT")
            start_choice = 2

def show_start_screen():
    """Hiển thị màn hình bắt đầu"""
    global start_choice
    start_choice = 0
    
    # Tạo background gradient
    start_screen = np.zeros((400, 600, 3), dtype="uint8")
    for i in range(400):
        color_val = int(20 + (i / 400) * 40)
        start_screen[i, :] = [color_val, color_val//2, color_val//3]
    
    # Tiêu đề với viền
    title = "HE THONG DEM CA"
    cv2.putText(start_screen, title, (102, 72), 
                cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 0, 0), 5)
    cv2.putText(start_screen, title, (100, 70), 
                cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 255, 255), 3)
    
    # Icon cá (vẽ đơn giản)
    cv2.ellipse(start_screen, (300, 130), (40, 20), 0, 0, 360, (0, 200, 255), -1)
    cv2.circle(start_screen, (310, 125), 3, (0, 0, 0), -1)
    pts = np.array([[340, 130], [360, 120], [360, 140]], np.int32)
    cv2.fillPoly(start_screen, [pts], (0, 200, 255))
    
    # Subtitle
    cv2.putText(start_screen, "Chao mung ban den voi he thong!", (115, 165), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    
    # Nút "BẮT ĐẦU ĐẾM"
    draw_button(start_screen, 150, 200, 300, 60, "BAT DAU DEM", 
                (50, 200, 50), (255, 255, 255), (0, 255, 0))
    
    # Nút "THOÁT"
    draw_button(start_screen, 150, 285, 300, 60, "THOAT", 
                (50, 50, 200), (255, 255, 255), (0, 100, 255))
    
    cv2.imshow("He Thong Dem Ca", start_screen)
    cv2.setMouseCallback("He Thong Dem Ca", handle_start_click)
    
    # Chờ người dùng chọn
    while start_choice == 0:
        if cv2.waitKey(10) & 0xFF == 27:  # ESC key
            start_choice = 2
            break
    
    cv2.destroyAllWindows()
    return start_choice

# --- MAIN LOOP ---
# Hiển thị màn hình bắt đầu
if show_start_screen() == 2:
    print("Người dùng thoát trước khi bắt đầu.")
    sys.exit(0)

while True:
    # Nhập đường dẫn video (có thể thay đổi)
    SOURCE_PATH = get_resource_path("poc2.mp4") 
    # SOURCE_PATH = 0  # Uncomment để sử dụng webcam
    
    # Xử lý video và đếm cá sử dụng module
    print(f"Bắt đầu xử lý video: {SOURCE_PATH}")
    total_count = process_video(SOURCE_PATH)
    
    # Hiển thị menu kết quả
    menu_choice = 0 
    
    # Tạo background gradient
    menu_screen = np.zeros((380, 600, 3), dtype="uint8")
    for i in range(380):
        color_val = int(50 + (i / 380) * 30)
        menu_screen[i, :] = [color_val//3, color_val//2, color_val]
    
    # Tiêu đề
    title = "KET QUA DEM CA"
    cv2.putText(menu_screen, title, (127, 57), 
                cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 0, 0), 5)
    cv2.putText(menu_screen, title, (125, 55), 
                cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 255, 255), 3)
    
    # Khung kết quả
    cv2.rectangle(menu_screen, (100, 90), (500, 150), (255, 255, 255), 3)
    cv2.rectangle(menu_screen, (100, 90), (500, 150), (50, 150, 50), -1)
    
    # Hiển thị số lượng
    count_text = f"TONG SO LUONG: {total_count}"
    text_size = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)[0]
    text_x = (600 - text_size[0]) // 2
    cv2.putText(menu_screen, count_text, (text_x, 128), 
                cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2)
    
    # Nút "ĐẾM TIẾP"
    draw_button(menu_screen, 150, 175, 300, 60, "DEM TIEP", 
                (50, 200, 50), (255, 255, 255), (0, 255, 0))
    
    # Nút "THOÁT"
    draw_button(menu_screen, 150, 260, 300, 60, "THOAT", 
                (50, 50, 200), (255, 255, 255), (0, 100, 255))
    
    cv2.imshow("Ket Qua", menu_screen)
    cv2.setMouseCallback("Ket Qua", handle_menu_click)    # Chờ người dùng chọn
    while menu_choice == 0:
        if cv2.waitKey(10) & 0xFF == 27:  # ESC key
            menu_choice = 2 
            break
    
    # Xử lý lựa chọn
    if menu_choice == 1:
        print("Bắt đầu phiên đếm mới...")
        cv2.destroyAllWindows()
        continue 
    elif menu_choice == 2:
        print("Kết thúc hệ thống.")
        cv2.destroyAllWindows()
        break 

print("Đã thoát chương trình.")