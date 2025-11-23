"""
Utils module - Các hàm tiện ích
"""
import cv2
import numpy as np


def draw_panel_button(panel, x, y, w, h, text, icon_type=None, is_active=False):
    """Vẽ nút bấm trên panel bên phải"""
    # Màu nền
    if is_active:
        bg_color = (80, 180, 80)  # Xanh lá nếu active
        border_color = (0, 255, 0)
    else:
        bg_color = (70, 70, 70)   # Xám
        border_color = (150, 150, 150)
    
    # Bóng nút
    cv2.rectangle(panel, (x+3, y+3), (x+w+3, y+h+3), (20, 20, 20), -1)
    # Nền nút
    cv2.rectangle(panel, (x, y), (x+w, y+h), bg_color, -1)
    # Viền nút
    cv2.rectangle(panel, (x, y), (x+w, y+h), border_color, 2)
    
    # Vẽ icon nếu có
    icon_x = x + 10
    icon_y = y + h//2
    if icon_type == "stop":
        # Icon STOP (hình vuông đỏ)
        cv2.rectangle(panel, (icon_x, icon_y-8), (icon_x+16, icon_y+8), (0, 0, 255), -1)
    elif icon_type == "pause":
        # Icon PAUSE (2 thanh dọc)
        cv2.rectangle(panel, (icon_x, icon_y-10), (icon_x+5, icon_y+10), (255, 200, 0), -1)
        cv2.rectangle(panel, (icon_x+9, icon_y-10), (icon_x+14, icon_y+10), (255, 200, 0), -1)
    elif icon_type == "reset":
        # Icon RESET (vòng tròn với mũi tên)
        cv2.ellipse(panel, (icon_x+8, icon_y), (8, 8), 0, 45, 315, (0, 200, 255), 2)
        cv2.arrowedLine(panel, (icon_x+14, icon_y-6), (icon_x+16, icon_y-8), (0, 200, 255), 2)
    elif icon_type == "save":
        # Icon SAVE (đĩa)
        cv2.rectangle(panel, (icon_x, icon_y-8), (icon_x+16, icon_y+8), (255, 255, 0), 2)
        cv2.rectangle(panel, (icon_x+2, icon_y-8), (icon_x+14, icon_y-3), (255, 255, 0), -1)
    
    # Text
    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
    text_x = x + w//2 - text_size[0]//2
    if icon_type:
        text_x = icon_x + 25
    text_y = y + h//2 + text_size[1]//2
    cv2.putText(panel, text, (text_x, text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def create_control_panel(width, height, total_count, is_paused=False):
    """Tạo panel điều khiển bên phải"""
    panel = np.ones((height, width, 3), dtype=np.uint8) * 50  # Nền xám đậm
    
    # Tiêu đề
    cv2.putText(panel, "DIEU KHIEN", (width//2-60, 30), 
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2)
    cv2.line(panel, (10, 45), (width-10, 45), (100, 100, 100), 2)
    
    # Hiển thị số đếm
    cv2.rectangle(panel, (10, 60), (width-10, 120), (30, 30, 80), -1)
    cv2.rectangle(panel, (10, 60), (width-10, 120), (100, 100, 200), 2)
    cv2.putText(panel, "SO LUONG", (width//2-50, 85), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    count_text = str(total_count)
    text_size = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_DUPLEX, 1.2, 2)[0]
    cv2.putText(panel, count_text, (width//2 - text_size[0]//2, 110), 
                cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 255), 2)
    
    # Các nút chức năng
    button_width = width - 20
    button_height = 45
    button_x = 10
    
    # Nút DỪNG ĐẾM
    draw_panel_button(panel, button_x, 140, button_width, button_height, 
                     "DUNG DEM", icon_type="stop")
    
    # Nút TẠM DỪNG
    draw_panel_button(panel, button_x, 195, button_width, button_height, 
                     "TAM DUNG" if not is_paused else "TIEP TUC", 
                     icon_type="pause", is_active=is_paused)
    
    # Nút ĐẶT LẠI ĐẾM
    draw_panel_button(panel, button_x, 250, button_width, button_height, 
                     "DAT LAI", icon_type="reset")
    
    # Nút LƯU KẾT QUẢ
    draw_panel_button(panel, button_x, 305, button_width, button_height, 
                     "LUU KET QUA", icon_type="save")
    
    # Hướng dẫn
    cv2.line(panel, (10, height-80), (width-10, height-80), (100, 100, 100), 1)
    cv2.putText(panel, "PHIM TAT:", (15, height-55), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    cv2.putText(panel, "Q - Thoat", (15, height-35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    cv2.putText(panel, "S - Dung dem", (15, height-15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    return panel


def create_info_panel(width, height, vid_name="Camera", fps=0, frame_count=0):
    """Tạo panel thông tin bên trái"""
    panel = np.ones((height, width, 3), dtype=np.uint8) * 50
    
    # Tiêu đề
    cv2.putText(panel, "THONG TIN", (width//2-50, 30), 
                cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 2)
    cv2.line(panel, (10, 45), (width-10, 45), (100, 100, 100), 2)
    
    # Thông tin nguồn
    cv2.putText(panel, "Nguon:", (15, 70), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    # Cắt tên nếu quá dài
    display_name = vid_name if len(vid_name) <= 12 else vid_name[:9] + "..."
    cv2.putText(panel, display_name, (15, 90), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    # FPS
    cv2.putText(panel, f"FPS: {fps:.1f}", (15, 120), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    # Frame count
    cv2.putText(panel, f"Frame: {frame_count}", (15, 145), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    # Logo/Icon khu vực
    y_offset = 180
    cv2.putText(panel, "HE THONG", (15, y_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    cv2.putText(panel, "DEM CA", (15, y_offset+20), 
                cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 255), 2)
    
    # Vẽ icon cá
    fish_y = y_offset + 50
    cv2.ellipse(panel, (width//2, fish_y), (30, 15), 0, 0, 360, (0, 200, 255), -1)
    cv2.circle(panel, (width//2+5, fish_y-3), 2, (0, 0, 0), -1)
    pts = np.array([[width//2+30, fish_y], [width//2+45, fish_y-10], [width//2+45, fish_y+10]], np.int32)
    cv2.fillPoly(panel, [pts], (0, 200, 255))
    
    return panel


def draw_visualization(vis, tracks, dets, DET_LEFT_X, EXIT_X, h, total_count):
    """
    Vẽ visualization lên frame
    Args:
        vis: frame để vẽ
        tracks: dict của tracks
        dets: list của detections
        DET_LEFT_X: vị trí vạch left detection
        EXIT_X: vị trí vạch exit
        h: chiều cao frame
        total_count: số lượng đã đếm
    """
    # ẨN tất cả các vạch và tracking để người dùng không biết cách đếm
    # Không vẽ detection line
    # Không vẽ exit line
    # Không vẽ bounding boxes
    # Không vẽ track IDs
    
    # Chỉ hiển thị video gốc sạch sẽ
    # (Không có code vẽ gì cả - chỉ return frame gốc với số đếm)
    
    # Chỉ vẽ số đếm ở góc (không hiển thị "Count:" để tránh lộ thông tin)
    # cv2.rectangle(vis, (5, 5), (100, 45), (0, 0, 0), -1)
    # cv2.rectangle(vis, (5, 5), (100, 45), (0, 255, 0), 2)
    # cv2.putText(vis, f"{total_count}", 
    #            (35, 32), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 255), 2)
    
    return vis
