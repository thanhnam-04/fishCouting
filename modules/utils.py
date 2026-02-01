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
    elif icon_type == "rotate":
        # Icon ROTATE (mũi tên xoay tròn)
        cv2.ellipse(panel, (icon_x+8, icon_y), (8, 8), 0, 90, 360, (255, 100, 255), 2)
        cv2.arrowedLine(panel, (icon_x+8, icon_y-8), (icon_x+4, icon_y-10), (255, 100, 255), 2)
    
    # Text
    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
    text_x = x + w//2 - text_size[0]//2
    if icon_type:
        text_x = icon_x + 25
    text_y = y + h//2 + text_size[1]//2
    cv2.putText(panel, text, (text_x, text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def create_control_panel(width, height, total_count, is_paused=False, camera_rotation=0):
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
    button_height = 40  # Giảm từ 45 xuống 40
    button_x = 10
    button_spacing = 5  # Khoảng cách giữa các nút
    
    y_pos = 130
    
    # Nút DỪNG ĐẾM
    draw_panel_button(panel, button_x, y_pos, button_width, button_height, 
                     "DUNG DEM", icon_type="stop")
    y_pos += button_height + button_spacing
    
    # Nút TẠM DỪNG
    draw_panel_button(panel, button_x, y_pos, button_width, button_height, 
                     "TAM DUNG" if not is_paused else "TIEP TUC", 
                     icon_type="pause", is_active=is_paused)
    y_pos += button_height + button_spacing
    
    # Nút ĐẶT LẠI ĐẾM
    draw_panel_button(panel, button_x, y_pos, button_width, button_height, 
                     "DAT LAI", icon_type="reset")
    y_pos += button_height + button_spacing
    
    # Nút XOAY CAMERA với trạng thái hiện tại
    rotation_names = ["Khong xoay", "Lat doc", "Lat ngang", "Xoay 180"]
    rotation_text = rotation_names[camera_rotation]
    draw_panel_button(panel, button_x, y_pos, button_width, button_height, 
                     rotation_text, icon_type="rotate")
    y_pos += button_height + button_spacing
    
    # Nút LƯU KẾT QUẢ
    draw_panel_button(panel, button_x, y_pos, button_width, button_height, 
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


def draw_visualization(vis, tracks, dets, DET_START, EXIT_LINE, w, h, total_count, line_position='bottom'):
    """
    Vẽ visualization lên frame - HIỂN THỊ KHUNG DETECT CÁ VÀ VẠCH ĐẾM
    Args:
        vis: frame để vẽ
        tracks: dict của tracks
        dets: list của detections
        DET_START: vị trí vạch top detection (Y) hoặc left detection (X)
        EXIT_LINE: vị trí vạch exit (Y cho bottom, X cho right)
        w: chiều rộng frame
        h: chiều cao frame
        total_count: số lượng đã đếm
        line_position: 'bottom' (vạch ngang) hoặc 'right' (vạch dọc)
    """
    # ✅ VẼ VẠCH ĐẾM (EXIT LINE)
    dash_length = 20
    gap_length = 10
    
    if line_position == 'right':
        # Vẽ vạch DỌC bên phải
        y = 0
        while y < h:
            cv2.line(vis, (EXIT_LINE, y), (EXIT_LINE, min(y + dash_length, h)), (0, 0, 255), 3)
            y += dash_length + gap_length
    else:
        # Vẽ vạch NGANG dưới cùng (mặc định)
        x = 0
        while x < w:
            cv2.line(vis, (x, EXIT_LINE), (min(x + dash_length, w), EXIT_LINE), (0, 0, 255), 3)
            x += dash_length + gap_length
    
    # ✅ Vẽ detections (khung mỏng màu vàng nhạt)
    for det in dets:
        bx, by, bw, bh = det['bbox']
        
        # Vẽ khung mỏng màu vàng
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 255, 255), 2)
        
        # Vẽ centroid nhỏ gọn
        cx, cy = det['centroid']
        cv2.circle(vis, (int(cx), int(cy)), 3, (0, 255, 255), -1)
    
    # ✅ Vẽ tracks với MÀU KHÁC NHAU cho đã đếm / chưa đếm
    for tid, t in tracks.items():
        bx, by, bw, bh = t['bbox']
        bx, by = int(bx), int(by)
        bw, bh = int(bw), int(bh)
        cx = int(bx + bw / 2)
        cy = int(by + bh / 2)
        
        # Kiểm tra xem cá đã qua vạch đếm chưa
        if line_position == 'right':
            # Vạch dọc bên phải - kiểm tra X
            is_counted = cx >= EXIT_LINE
        else:
            # Vạch ngang dưới cùng - kiểm tra Y (mặc định)
            is_counted = cy >= EXIT_LINE
        
        # Chọn màu: XANH LÁ nếu đã đếm, XANH DƯƠNG nếu chưa đếm
        if is_counted:
            color = (0, 255, 0)  # Xanh lá - Đã đếm
            label_text = f"ID:{tid} DA DEM"
            label_color = (0, 255, 0)
        else:
            color = (255, 100, 0)  # Xanh dương - Đang theo dõi
            label_text = f"ID:{tid}"
            label_color = (255, 200, 0)
        
        # Vẽ khung
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), color, 2)
        
        # Vẽ centroid
        cv2.circle(vis, (cx, cy), 4, color, -1)
        
        # Vẽ ID và trạng thái phía trên bbox
        text_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        text_bg_x1 = bx
        text_bg_y1 = by - 25
        text_bg_x2 = bx + text_size[0] + 10
        text_bg_y2 = by - 5
        
        # Nền cho text
        cv2.rectangle(vis, (text_bg_x1, text_bg_y1), (text_bg_x2, text_bg_y2), (0, 0, 0), -1)
        cv2.rectangle(vis, (text_bg_x1, text_bg_y1), (text_bg_x2, text_bg_y2), label_color, 1)
        
        # Text ID
        cv2.putText(vis, label_text, (bx + 5, by - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, label_color, 2)
    
    # ✅ HIỂN THỊ SỐ ĐẾM TỔNG Ở GÓC TRÊN TRÁI VIDEO (nhỏ gọn)
    count_text = f"Count: {total_count}"
    
    # Tính kích thước text
    font_scale = 0.6
    thickness = 2
    text_size = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
    
    # Vị trí góc trên trái
    margin = 10
    text_x = margin + 5
    text_y = margin + text_size[1] + 5
    
    # Vẽ nền cho text (hình chữ nhật với padding)
    padding = 8
    bg_x1 = margin
    bg_y1 = margin
    bg_x2 = margin + text_size[0] + padding * 2
    bg_y2 = margin + text_size[1] + padding * 2
    
    # Nền đen với độ trong suốt
    overlay = vis.copy()
    cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, vis, 0.3, 0, vis)
    
    # Viền màu xanh lá
    cv2.rectangle(vis, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 255, 0), 2)
    
    # Text số đếm màu xanh lá sáng
    cv2.putText(vis, count_text, (text_x, text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)
    
    return vis
