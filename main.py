"""
Main PyQt6 Application - Giao diện đếm cá với PyQt6
"""
import sys
import os
import cv2
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QComboBox, QFileDialog, QMessageBox, QGroupBox, QInputDialog
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QImage, QPixmap, QFont

from modules.video_processor import process_video
from modules import config


def check_available_cameras():
    """Kiểm tra các camera có sẵn"""
    available = []
    for i in range(5):  # Thử từ 0-4
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)  # Windows backend
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                available.append(i)
                print(f"[INFO] Camera {i}: OK - Resolution: {frame.shape[1]}x{frame.shape[0]}")
            cap.release()
        else:
            print(f"[INFO] Camera {i}: Không khả dụng")
    return available


class VideoProcessThread(QThread):
    """Thread để xử lý video không block UI"""
    frame_ready = pyqtSignal(np.ndarray, int, float)  # (frame, total_count, fps)
    finished = pyqtSignal(int)  # total_count
    error = pyqtSignal(str)  # error message
    
    def __init__(self, video_path, fish_size, rotate_camera=False, camera_rotation=0, flip_horizontal=False, flip_vertical=False, save_output=False, output_path=None, debug_mode=False, line_position='bottom'):
        super().__init__()
        self.video_path = video_path
        self.fish_size = fish_size
        self.rotate_camera = rotate_camera
        self.camera_rotation = camera_rotation  # 0: 0°, 1: 90°, 2: 180°, 3: 270°
        self.flip_horizontal = flip_horizontal  # Lật trái/phải (horizontal flip)
        self.flip_vertical = flip_vertical  # Lật trên/dưới (vertical flip)
        self.is_running = True
        self.save_output = save_output  # Có lưu output không
        self.output_path = output_path  # Đường dẫn file output
        self.debug_mode = debug_mode  # Chế độ xem threshold/contour
        self.line_position = line_position  # 'bottom' hoặc 'right'
        
    def run(self):
        """Chạy video processing"""
        try:
            # Áp dụng preset cho kích thước cá
            config.apply_preset(self.fish_size)
            
            # Tắt SHOW_VIS và SAVE_OUTPUT vì sẽ hiển thị trong PyQt6
            config.SHOW_VIS = False
            config.SAVE_OUTPUT = False
            
            # Import lại các modules để dùng config mới
            from modules.detection import (
                preprocess_gray, find_detections, get_bg_motion
            )
            from modules.tracking import (
                create_new_track, match_detections_to_tracks,
                update_matched_tracks, update_unmatched_tracks,
                handle_fast_lost_tracks, handle_bottom_edge_exit,
                remove_stale_tracks, purge_old_recent_exits,
                update_track_state
            )
            from modules.utils import draw_visualization
            from collections import deque
            from math import sqrt
            import time
            
            # Kiểm tra xem là webcam hay video file
            is_camera = isinstance(self.video_path, int)
            
            # Mở video/webcam
            if not is_camera and not os.path.exists(self.video_path):
                self.error.emit(f"Video không tồn tại: {self.video_path}")
                return
            
            # Mở với backend DirectShow cho Windows camera
            if is_camera:
                cap = cv2.VideoCapture(self.video_path, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    # Thử lại không dùng backend
                    cap = cv2.VideoCapture(self.video_path)
            else:
                cap = cv2.VideoCapture(self.video_path)
            
            if not cap.isOpened():
                source_name = f"Camera {self.video_path}" if is_camera else self.video_path
                self.error.emit(f"Không thể mở: {source_name}\n\nKiểm tra:\n• Quyền camera trong Windows Settings\n• Đóng app khác đang dùng camera")
                return
            
            # ✅ ĐỌC FPS TỪ VIDEO/CAMERA NGAY TỪ ĐẦU
            if is_camera:
                fps = cap.get(cv2.CAP_PROP_FPS)
                if fps <= 0 or fps > 120:
                    fps = 20  # Camera của bạn là 20 FPS
                print(f"[INFO] Camera FPS: {fps:.1f}")
            else:
                fps = cap.get(cv2.CAP_PROP_FPS)
                if fps <= 0 or fps > 120:
                    fps = 30  # Fallback
                print(f"[INFO] Video file FPS: {fps:.1f}")
            
            # ✅ TÍNH DELAY CHO MỖI FRAME (giây)
            frame_delay = 1.0 / fps
            print(f"[INFO] Target delay: {frame_delay*1000:.1f}ms/frame")
            
            # Đọc frame đầu để init
            ret, f0 = cap.read()
            if not ret:
                self.error.emit("Không thể đọc frame từ nguồn video")
                cap.release()
                return
            
            # ✅ Áp dụng xoay/flip cho frame đầu tiên (để tính size đúng)
            if is_camera and self.camera_rotation > 0:
                if self.camera_rotation == 1:
                    f0 = cv2.rotate(f0, cv2.ROTATE_90_CLOCKWISE)
                elif self.camera_rotation == 2:
                    f0 = cv2.rotate(f0, cv2.ROTATE_180)
                elif self.camera_rotation == 3:
                    f0 = cv2.rotate(f0, cv2.ROTATE_90_COUNTERCLOCKWISE)
            
            # Áp dụng flip cho cả camera và video file
            if self.flip_horizontal:
                f0 = cv2.flip(f0, 1)  # Lật trái/phải
            if self.flip_vertical:
                f0 = cv2.flip(f0, 0)  # Lật trên/dưới
            
            h0, w0 = f0.shape[:2]
            w = int(w0 * config.SCALE)
            h = int(h0 * config.SCALE)
            
            # Cài đặt vạch đếm dựa trên vị trí (bottom hoặc right)
            if self.line_position == 'right':
                # Vạch dọc bên phải
                DET_LEFT_X = int(w * config.LEFT_DET_RATIO)
                EXIT_X = int(w * config.RIGHT_EXIT_RATIO)
                DET_RIGHT_X = EXIT_X
                # Không dùng top/bottom cho vạch dọc
                DET_TOP_Y = 0
                DET_BOTTOM_Y = h
                EXIT_Y = None  # Không dùng cho vạch dọc
            else:
                # Vạch ngang dưới cùng (mặc định)
                DET_TOP_Y = int(h * config.TOP_DET_RATIO)
                EXIT_Y = int(h * config.BOTTOM_EXIT_RATIO)
                DET_BOTTOM_Y = EXIT_Y
                # Không dùng left/right cho vạch ngang
                DET_LEFT_X = 0
                DET_RIGHT_X = w
                EXIT_X = None  # Không dùng cho vạch ngang
            
            # Reset states
            bg_state = {'bg': None}
            prev_gray = None
            prev2_gray = None
            tracks = {}
            next_id = 1
            frame_idx = 0
            total_count = 0
            recent_motion = deque(maxlen=config.RECENT_MOTION_FRAMES)
            recent_exits = []
            
            # Reset về frame đầu (chỉ cho video file, không cho webcam)
            if not is_camera:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            
            vid_basename = f"camera_{self.video_path}" if is_camera else os.path.basename(self.video_path)
            
            # Tạo thư mục lưu frames nếu cần (chỉ cho video file, không cho camera)
            frames_dir = None
            if config.SAVE_FRAMES and not is_camera:
                # Tạo tên thư mục dựa trên tên video
                video_name = os.path.splitext(vid_basename)[0]
                frames_dir = os.path.join(config.FRAMES_DIR, video_name)
                os.makedirs(frames_dir, exist_ok=True)
                print(f"[INFO] Lưu frames vào: {frames_dir}")
            
            # Khởi tạo VideoWriter nếu cần lưu output
            out_writer = None
            if self.save_output and self.output_path and not is_camera:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                # Sử dụng FPS đã đọc ở trên
                out_writer = cv2.VideoWriter(self.output_path, fourcc, fps, (w, h))
                print(f"[INFO] Lưu output vào: {self.output_path} (FPS: {fps})")
            
            # ✅ THÊM: Tracking thời gian xử lý
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_camera else 0
            frame_count = 0
            start_time = time.time()
            
            if not is_camera and total_frames > 0:
                duration = total_frames / fps
                print(f"[INFO] Video: {total_frames} frames, {duration:.1f}s @ {fps:.1f} FPS")
            
            # Process từng frame
            while self.is_running:
                # ✅ Đánh dấu thời điểm bắt đầu xử lý frame
                frame_start_time = time.time()
                
                ret, frame_raw = cap.read()
                if not ret:
                    # ✅ Log thống kê khi kết thúc
                    elapsed = time.time() - start_time
                    actual_fps = frame_count / elapsed if elapsed > 0 else 0
                    print(f"[INFO] Hoàn thành: {frame_count} frames trong {elapsed:.1f}s (Tốc độ thực: {actual_fps:.1f} FPS)")
                    break
                
                frame_idx += 1
                frame_count += 1
                
                # ✅ Log tiến độ mỗi 1 giây (số frames = fps)
                if not is_camera and frame_count % int(fps) == 0 and total_frames > 0:
                    elapsed = time.time() - start_time
                    progress = (frame_count / total_frames * 100)
                    current_fps = frame_count / elapsed if elapsed > 0 else 0
                    eta = (elapsed / frame_count) * (total_frames - frame_count) if frame_count > 0 else 0
                    print(f"[PROGRESS] {frame_count}/{total_frames} ({progress:.1f}%) - {elapsed:.1f}s - FPS: {current_fps:.1f} - ETA: {eta:.1f}s")
                
                # Xoay frame theo cài đặt camera_rotation (0°, 90°, 180°, 270°)
                if is_camera and self.camera_rotation > 0:
                    if self.camera_rotation == 1:  # Xoay 90° sang phải
                        frame_raw = cv2.rotate(frame_raw, cv2.ROTATE_90_CLOCKWISE)
                    elif self.camera_rotation == 2:  # Xoay 180°
                        frame_raw = cv2.rotate(frame_raw, cv2.ROTATE_180)
                    elif self.camera_rotation == 3:  # Xoay 270° (90° sang trái)
                        frame_raw = cv2.rotate(frame_raw, cv2.ROTATE_90_COUNTERCLOCKWISE)
                
                # Áp dụng flip cho cả camera và video file
                if self.flip_horizontal:
                    frame_raw = cv2.flip(frame_raw, 1)  # Lật trái/phải
                if self.flip_vertical:
                    frame_raw = cv2.flip(frame_raw, 0)  # Lật trên/dưới
                
                frame = cv2.resize(frame_raw, (w, h))
                gray = preprocess_gray(frame)
                
                dets = []
                combined_mask = None
                
                # Detection
                if frame_idx % config.DETECT_EVERY == 0:
                    if self.line_position == 'right':
                        # Detect cho vạch dọc bên phải
                        dets, combined_mask, _, _ = find_detections(
                            frame, gray, prev_gray, prev2_gray, 
                            DET_LEFT_X, DET_RIGHT_X, bg_state, direction='horizontal'
                        )
                    else:
                        # Detect cho vạch ngang dưới cùng
                        dets, combined_mask, _, _ = find_detections(
                            frame, gray, prev_gray, prev2_gray, 
                            DET_TOP_Y, DET_BOTTOM_Y, bg_state
                        )
                
                # Build motion boxes
                mboxes = []
                cnts_m, _ = cv2.findContours(
                    get_bg_motion(gray, bg_state), 
                    cv2.RETR_EXTERNAL, 
                    cv2.CHAIN_APPROX_SIMPLE
                )
                for c in cnts_m:
                    a = cv2.contourArea(c)
                    if a < 30:
                        continue
                    bx, by, bw_box, bh = cv2.boundingRect(c)
                    mboxes.append((bx, by, bw_box, bh))
                recent_motion.append(list(mboxes))
                
                # Predict
                pred_boxes = []
                track_ids = []
                track_preds = []
                for tid, t in list(tracks.items()):
                    st = t['kf'].predict()
                    pred_cx = float(st[0])
                    pred_cy = float(st[1])
                    pred_boxes.append([
                        pred_cx - t['bbox'][2] / 2.0, 
                        pred_cy - t['bbox'][3] / 2.0,
                        pred_cx + t['bbox'][2] / 2.0, 
                        pred_cy + t['bbox'][3] / 2.0
                    ])
                    track_ids.append(tid)
                    track_preds.append((pred_cx, pred_cy, st))
                
                # Matching
                if len(tracks) > 0 and len(dets) > 0:
                    matches, unmatched_t, unmatched_d = match_detections_to_tracks(
                        tracks, track_ids, track_preds, dets
                    )
                    
                    update_matched_tracks(tracks, track_ids, matches, dets)
                    update_unmatched_tracks(tracks, track_ids, unmatched_t)
                    
                    # FAST-LOST handling
                    if self.line_position == 'right':
                        counted_fast_lost, recent_exits = handle_fast_lost_tracks(
                            tracks, EXIT_X, frame_idx, recent_exits, vid_basename, direction='horizontal'
                        )
                    else:
                        counted_fast_lost, recent_exits = handle_fast_lost_tracks(
                            tracks, EXIT_Y, frame_idx, recent_exits, vid_basename
                        )
                    total_count += len(counted_fast_lost)
                    
                    # Unmatched detections -> new tracks
                    for j in unmatched_d:
                        if j < 0 or j >= len(dets):
                            continue
                        det = dets[j]
                        bx, by, bw_box, bh_box = det['bbox']
                        cx, cy = det['centroid']
                        
                        # Kiểm tra cạnh gần vạch đếm
                        if self.line_position == 'right':
                            right_edge_det = bx + bw_box
                            if right_edge_det >= (EXIT_X - config.EXIT_MARGIN):
                                continue
                        else:
                            bottom_edge_det = by + bh_box
                            if bottom_edge_det >= (EXIT_Y - config.EXIT_MARGIN):
                                continue
                        
                        skip_due_recent_exit = False
                        for re in recent_exits:
                            if frame_idx - re['frame'] > config.RECENT_EXIT_TTL:
                                continue
                            dist = sqrt((cx - re['cx']) ** 2 + (cy - re['cy']) ** 2)
                            if dist <= config.RECENT_EXIT_DIST:
                                skip_due_recent_exit = True
                                break
                        
                        if skip_due_recent_exit:
                            continue
                        
                        tracks[next_id] = create_new_track(next_id, det)
                        next_id += 1
                
                else:
                    # No existing tracks
                    if len(dets) > 0:
                        for det in dets:
                            bx, by, bw_box, bh_box = det['bbox']
                            cx, cy = det['centroid']
                            
                            # Kiểm tra cạnh gần vạch đếm
                            if self.line_position == 'right':
                                right_edge_det = bx + bw_box
                                if right_edge_det >= (EXIT_X - config.EXIT_MARGIN):
                                    continue
                            else:
                                bottom_edge_det = by + bh_box
                                if bottom_edge_det >= (EXIT_Y - config.EXIT_MARGIN):
                                    continue
                            
                            skip_due_recent_exit = False
                            for re in recent_exits:
                                if frame_idx - re['frame'] > config.RECENT_EXIT_TTL:
                                    continue
                                dist = sqrt((cx - re['cx']) ** 2 + (cy - re['cy']) ** 2)
                                if dist <= config.RECENT_EXIT_DIST:
                                    skip_due_recent_exit = True
                                    break
                            
                            if skip_due_recent_exit:
                                continue
                            
                            tracks[next_id] = create_new_track(next_id, det)
                            next_id += 1
                
                # CHECK BOTTOM-EDGE or RIGHT-EDGE ENTRY
                if self.line_position == 'right':
                    counted_edge, recent_exits = handle_bottom_edge_exit(
                        tracks, EXIT_X, config.EXIT_MARGIN, frame_idx, recent_exits, vid_basename, direction='horizontal'
                    )
                else:
                    counted_edge, recent_exits = handle_bottom_edge_exit(
                        tracks, EXIT_Y, config.EXIT_MARGIN, frame_idx, recent_exits, vid_basename
                    )
                total_count += len(counted_edge)
                
                # Remove stale tracks
                remove_stale_tracks(tracks)
                
                # Purge old recent_exits
                recent_exits = purge_old_recent_exits(recent_exits, frame_idx)
                
                # Update track state
                update_track_state(tracks)
                
                # Visualization - Chọn chế độ hiển thị
                if self.debug_mode and combined_mask is not None:
                    # Chế độ DEBUG: Hiển thị threshold/contour
                    vis = cv2.cvtColor(combined_mask, cv2.COLOR_GRAY2BGR)
                    
                    # Vẽ contours lên debug view
                    for det in dets:
                        bx, by, bw, bh = det['bbox']
                        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
                        cx, cy = det['centroid']
                        cv2.circle(vis, (int(cx), int(cy)), 3, (0, 0, 255), -1)
                    
                    # Vẽ vạch detection zone
                    if self.line_position == 'right':
                        cv2.line(vis, (DET_LEFT_X, 0), (DET_LEFT_X, h), (255, 0, 0), 2)
                        cv2.line(vis, (EXIT_X, 0), (EXIT_X, h), (0, 0, 255), 2)
                    else:
                        cv2.line(vis, (0, DET_TOP_Y), (w, DET_TOP_Y), (255, 0, 0), 2)
                        cv2.line(vis, (0, EXIT_Y), (w, EXIT_Y), (0, 0, 255), 2)
                    
                    # Chỉ hiển thị Count
                    cv2.putText(vis, f"Count: {total_count}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    # Chế độ NORMAL: Hiển thị video màu với tracking
                    vis = frame.copy()
                    if self.line_position == 'right':
                        vis = draw_visualization(vis, tracks, dets, DET_LEFT_X, EXIT_X, w, h, total_count, line_position='right')
                    else:
                        vis = draw_visualization(vis, tracks, dets, DET_TOP_Y, EXIT_Y, w, h, total_count, line_position='bottom')
                
                # Tự động lưu frame ảnh theo interval (chỉ cho video file)
                if frames_dir is not None and frame_idx % config.SAVE_FRAME_INTERVAL == 0:
                    if config.SAVE_ORIGINAL_FRAME:
                        # Lưu frame gốc FULL SIZE KHÔNG có visualization
                        frame_to_save = frame_raw
                    else:
                        # Lưu frame FULL SIZE CÓ visualization (upscale vis về kích thước gốc)
                        h0, w0 = frame_raw.shape[:2]
                        frame_to_save = cv2.resize(vis, (w0, h0))
                    
                    frame_filename = f"frame_{frame_idx:06d}.jpg"
                    frame_path = os.path.join(frames_dir, frame_filename)
                    cv2.imwrite(frame_path, frame_to_save)
                    if frame_idx % (config.SAVE_FRAME_INTERVAL * 10) == 0:  # Log mỗi 10 lần lưu
                        print(f"[INFO] Đã lưu frame: {frame_filename}")
                
                # Lưu frame vào output nếu cần
                if out_writer is not None:
                    out_writer.write(vis)
                
                # Emit frame để hiển thị
                self.frame_ready.emit(vis, total_count, 0.0)
                
                # ✅ KHÔNG CÓ DELAY - Xử lý nhanh nhất giống camera thực tế
                # Video sẽ chạy với tốc độ tối đa của CPU, giống như xử lý camera real-time
                
                # Shift gray buffers
                prev2_gray = prev_gray
                prev_gray = gray
            
            # Done
            cap.release()
            if out_writer is not None:
                out_writer.release()
                print(f"[INFO] Đã lưu video output: {self.output_path}")
            
            # Thông báo số lượng frames đã lưu
            if frames_dir is not None:
                saved_frames_count = len([f for f in os.listdir(frames_dir) if f.endswith('.jpg')])
                print(f"[INFO] Đã lưu {saved_frames_count} frames vào: {frames_dir}")
            
            self.finished.emit(total_count)
            
        except Exception as e:
            self.error.emit(f"Lỗi xử lý video: {str(e)}")
    
    def stop(self):
        """Dừng thread"""
        self.is_running = False


class FishCountingApp(QMainWindow):
    """Main Application Window"""
    
    def __init__(self):
        super().__init__()
        self.video_path = None
        self.is_using_camera = False
        self.camera_index = 0
        self.video_thread = None
        self.rotate_camera = False  # Xoay camera 90 độ sang phải
        self.camera_rotation = 0  # 0: 0°, 1: 90°, 2: 180°, 3: 270°
        self.flip_horizontal = False  # Lật trái/phải (horizontal flip)
        self.flip_vertical = False  # Lật trên/dưới (vertical flip)
        self.save_output = False  # Có lưu output không
        self.output_path = None  # Đường dẫn file output
        self.debug_mode = False  # Chế độ xem threshold/contour
        
        # Preview camera
        self.preview_timer = QTimer()
        self.preview_timer.timeout.connect(self.update_preview)
        self.preview_cap = None
        
        self.init_ui()
        
    def init_ui(self):
        """Khởi tạo giao diện"""
        self.setWindowTitle("Hệ Thống Đếm Cá")
        
        # Tự động điều chỉnh kích thước theo màn hình
        from PyQt6.QtWidgets import QApplication
        screen = QApplication.primaryScreen().geometry()
        width = min(1200, int(screen.width() * 0.85))  # Tối đa 85% màn hình
        height = min(700, int(screen.height() * 0.80))  # Tối đa 80% màn hình
        
        # Đảm bảo minimum size
        width = max(900, width)
        height = max(600, height)
        
        self.setGeometry(100, 100, width, height)
        self.setMinimumSize(800, 550)  # Minimum size cho app
        
        # Main widget và layout
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        
        # === LEFT SIDE: Video Display (3/4) ===
        self.video_label = QLabel()
        self.video_label.setMinimumSize(480, 360)  # Giảm minimum để fit màn hình nhỏ
        self.video_label.setScaledContents(False)  # Tắt scaled contents để dùng pixmap scaling
        self.video_label.setStyleSheet("""
            QLabel {
                background-color: #2b2b2b;
                border: 2px solid #555;
                border-radius: 5px;
            }
        """)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        # Set size policy để video có thể mở rộng
        from PyQt6.QtWidgets import QSizePolicy
        self.video_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        
        # Placeholder text
        placeholder_font = QFont("Arial", 14)
        self.video_label.setFont(placeholder_font)
        self.video_label.setText("Chưa có video\n\nNhấn 'Chọn Video' để bắt đầu")
        self.video_label.setStyleSheet("""
            QLabel {
                background-color: #2b2b2b;
                border: 2px solid #555;
                border-radius: 5px;
                color: #888;
            }
        """)
        
        # === RIGHT SIDE: Control Panel (1/4) ===
        from PyQt6.QtWidgets import QScrollArea
        
        # Container cho scroll area
        control_scroll = QScrollArea()
        control_scroll.setWidgetResizable(True)
        control_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        control_scroll.setStyleSheet("""
            QScrollArea {
                border: none;
                background-color: #f5f5f5;
            }
        """)
        
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        control_layout.setSpacing(10)  # Giảm spacing để tiết kiệm không gian
        control_layout.setContentsMargins(10, 10, 10, 10)
        
        control_scroll.setWidget(control_panel)
        
        # Title
        title_label = QLabel("BẢNG ĐIỀU KHIỂN")
        title_label.setFont(QFont("Arial", 12, QFont.Weight.Bold))  # Giảm font size
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_label.setStyleSheet("color: #2c3e50; padding: 5px;")
        control_layout.addWidget(title_label)
        
        # Count display
        count_group = QGroupBox("Số Lượng Đã Đếm")
        count_group.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        count_layout = QVBoxLayout()
        
        self.count_label = QLabel("0")
        self.count_label.setFont(QFont("Arial", 28, QFont.Weight.Bold))  # Giảm từ 36 xuống 28
        self.count_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.count_label.setStyleSheet("""
            QLabel {
                color: #27ae60;
                background-color: #ecf0f1;
                border-radius: 8px;
                padding: 15px;
            }
        """)
        count_layout.addWidget(self.count_label)
        count_group.setLayout(count_layout)
        control_layout.addWidget(count_group)
        
        # Video source selection
        source_group = QGroupBox("Nguồn Video")
        source_group.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        source_layout = QVBoxLayout()
        
        # Layout ngang cho 2 nút
        btn_layout = QHBoxLayout()
        
        # Video selection button
        self.select_video_btn = QPushButton("📁 File")
        self.select_video_btn.setFont(QFont("Arial", 9))
        self.select_video_btn.setMinimumHeight(38)
        self.select_video_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:pressed {
                background-color: #21618c;
            }
        """)
        self.select_video_btn.clicked.connect(self.select_video)
        btn_layout.addWidget(self.select_video_btn)
        
        # Camera button
        self.webcam_btn = QPushButton("📷 Camera")
        self.webcam_btn.setFont(QFont("Arial", 9))
        self.webcam_btn.setMinimumHeight(38)
        self.webcam_btn.setStyleSheet("""
            QPushButton {
                background-color: #9b59b6;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #8e44ad;
            }
            QPushButton:pressed {
                background-color: #7d3c98;
            }
        """)
        self.webcam_btn.clicked.connect(self.use_webcam)
        btn_layout.addWidget(self.webcam_btn)
        
        source_layout.addLayout(btn_layout)
        
        # Label hiển thị nguồn đã chọn
        self.source_label = QLabel("Chưa chọn nguồn")
        self.source_label.setWordWrap(True)
        self.source_label.setFont(QFont("Arial", 9))
        self.source_label.setStyleSheet("""
            QLabel {
                color: #7f8c8d;
                padding: 10px;
                background-color: #ecf0f1;
                border-radius: 5px;
            }
        """)
        self.source_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        source_layout.addWidget(self.source_label)
        
        source_group.setLayout(source_layout)
        control_layout.addWidget(source_group)
        
        # Fish size selection
        fish_size_group = QGroupBox("Kích Thước Cá")
        fish_size_group.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        fish_size_layout = QVBoxLayout()
        
        self.fish_size_combo = QComboBox()
        self.fish_size_combo.addItem("🐟 Cá Nhỏ", "small")
        self.fish_size_combo.addItem("🐋 Cá To", "large")
        self.fish_size_combo.setFont(QFont("Arial", 9))
        self.fish_size_combo.setMinimumHeight(35)
        self.fish_size_combo.setStyleSheet("""
            QComboBox {
                background-color: white;
                color: black;
                border: 2px solid #bdc3c7;
                border-radius: 5px;
                padding: 5px;
                padding-left: 10px;
            }
            QComboBox:hover {
                border: 2px solid #3498db;
                background-color: #f8f9fa;
            }
            QComboBox:on {
                background-color: white;
                color: black;
            }
            QComboBox::drop-down {
                border: none;
                width: 30px;
            }
            QComboBox::down-arrow {
                image: none;
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-top: 5px solid #333;
                width: 0;
                height: 0;
            }
            QComboBox QAbstractItemView {
                background-color: white;
                color: black;
                selection-background-color: #e3f2fd;
                selection-color: black;
                border: 1px solid #bdc3c7;
                outline: none;
            }
            QComboBox QAbstractItemView::item {
                padding: 8px;
                color: black;
            }
            QComboBox QAbstractItemView::item:hover {
                background-color: #e3f2fd;
                color: black;
            }
            QComboBox QAbstractItemView::item:selected {
                background-color: #bbdefb;
                color: black;
            }
        """)
        fish_size_layout.addWidget(self.fish_size_combo)
        
        # Info label
        info_label = QLabel("Chọn kích thước cá trước khi bắt đầu đếm")
        info_label.setWordWrap(True)
        info_label.setFont(QFont("Arial", 8))
        info_label.setStyleSheet("color: #7f8c8d; padding: 5px;")
        fish_size_layout.addWidget(info_label)
        
        fish_size_group.setLayout(fish_size_layout)
        control_layout.addWidget(fish_size_group)
        
        # Line position selection (Vị trí vạch đếm)
        line_pos_group = QGroupBox("📏 Vị Trí Vạch Đếm")
        line_pos_group.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        line_pos_layout = QVBoxLayout()
        
        self.line_position_combo = QComboBox()
        self.line_position_combo.addItem("⬇️ Vạch Ngang (Dưới cùng)", "bottom")
        self.line_position_combo.addItem("➡️ Vạch Dọc (Bên phải)", "right")
        self.line_position_combo.setFont(QFont("Arial", 9))
        self.line_position_combo.setMinimumHeight(35)
        self.line_position_combo.setStyleSheet("""
            QComboBox {
                background-color: white;
                color: black;
                border: 2px solid #bdc3c7;
                border-radius: 5px;
                padding: 5px;
                padding-left: 10px;
            }
            QComboBox:hover {
                border: 2px solid #3498db;
                background-color: #f8f9fa;
            }
            QComboBox:on {
                background-color: white;
                color: black;
            }
            QComboBox::drop-down {
                border: none;
                width: 30px;
            }
            QComboBox::down-arrow {
                image: none;
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-top: 5px solid #333;
                width: 0;
                height: 0;
            }
            QComboBox QAbstractItemView {
                background-color: white;
                color: black;
                selection-background-color: #e3f2fd;
                selection-color: black;
                border: 1px solid #bdc3c7;
                outline: none;
            }
            QComboBox QAbstractItemView::item {
                padding: 8px;
                color: black;
            }
            QComboBox QAbstractItemView::item:hover {
                background-color: #e3f2fd;
                color: black;
            }
            QComboBox QAbstractItemView::item:selected {
                background-color: #bbdefb;
                color: black;
            }
        """)
        line_pos_layout.addWidget(self.line_position_combo)
        
        # Info label
        line_pos_info = QLabel("⬇️ Dưới: Đếm cá đi xuống\n➡️ Phải: Đếm cá đi sang phải")
        line_pos_info.setWordWrap(True)
        line_pos_info.setFont(QFont("Arial", 8))
        line_pos_info.setStyleSheet("color: #7f8c8d; padding: 5px;")
        line_pos_layout.addWidget(line_pos_info)
        
        line_pos_group.setLayout(line_pos_layout)
        control_layout.addWidget(line_pos_group)
        
        # Save output group (chỉ hiện khi chọn file video)
        self.save_output_group = QGroupBox("💾 Lưu Video Output")
        self.save_output_group.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        self.save_output_group.setVisible(False)  # Ẩn mặc định
        save_output_layout = QVBoxLayout()
        
        # Checkbox lưu output
        from PyQt6.QtWidgets import QCheckBox
        self.save_output_checkbox = QCheckBox("Lưu video đã xử lý")
        self.save_output_checkbox.setFont(QFont("Arial", 10))
        self.save_output_checkbox.setStyleSheet("""
            QCheckBox {
                color: #2c3e50;
                padding: 5px;
            }
            QCheckBox::indicator {
                width: 20px;
                height: 20px;
            }
            QCheckBox::indicator:unchecked {
                border: 2px solid #bdc3c7;
                background-color: white;
                border-radius: 3px;
            }
            QCheckBox::indicator:checked {
                border: 2px solid #27ae60;
                background-color: #27ae60;
                border-radius: 3px;
            }
        """)
        self.save_output_checkbox.stateChanged.connect(self.toggle_save_output)
        save_output_layout.addWidget(self.save_output_checkbox)
        
        # Nút chọn đường dẫn lưu
        self.select_output_btn = QPushButton("📂 Chọn Nơi Lưu")
        self.select_output_btn.setFont(QFont("Arial", 9))
        self.select_output_btn.setMinimumHeight(35)
        self.select_output_btn.setEnabled(False)
        self.select_output_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 8px;
            }
            QPushButton:hover:enabled {
                background-color: #2980b9;
            }
            QPushButton:pressed:enabled {
                background-color: #21618c;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        self.select_output_btn.clicked.connect(self.select_output_path)
        save_output_layout.addWidget(self.select_output_btn)
        
        # Label hiển thị đường dẫn
        self.output_path_label = QLabel("Chưa chọn")
        self.output_path_label.setWordWrap(True)
        self.output_path_label.setFont(QFont("Arial", 8))
        self.output_path_label.setStyleSheet("""
            QLabel {
                color: #7f8c8d;
                padding: 8px;
                background-color: #ecf0f1;
                border-radius: 5px;
            }
        """)
        save_output_layout.addWidget(self.output_path_label)
        
        self.save_output_group.setLayout(save_output_layout)
        control_layout.addWidget(self.save_output_group)
        
        # Camera rotation selection (chỉ hiển khi dùng camera)
        self.rotation_group = QGroupBox("🔄 Xoay Camera")
        self.rotation_group.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        self.rotation_group.setVisible(False)  # Ẩn mặc định, chỉ hiện cho camera
        rotation_layout = QVBoxLayout()
        
        self.rotation_btn = QPushButton("↻ Xoay: 0°")
        self.rotation_btn.setFont(QFont("Arial", 9))
        self.rotation_btn.setMinimumHeight(38)
        self.rotation_btn.setStyleSheet("""
            QPushButton {
                background-color: #16a085;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #138d75;
            }
            QPushButton:pressed {
                background-color: #0e6655;
            }
        """)
        self.rotation_btn.clicked.connect(self.toggle_rotation)
        rotation_layout.addWidget(self.rotation_btn)
        
        rotation_info = QLabel("Xoay 90° mỗi lần nhấn")
        rotation_info.setWordWrap(True)
        rotation_info.setFont(QFont("Arial", 8))
        rotation_info.setStyleSheet("color: #7f8c8d; padding: 5px;")
        rotation_layout.addWidget(rotation_info)
        
        self.rotation_group.setLayout(rotation_layout)
        control_layout.addWidget(self.rotation_group)
        
        # Video flip group (hiển thị cho cả camera và video file)
        self.flip_group = QGroupBox("↔️ Lật Video")
        self.flip_group.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        flip_layout = QVBoxLayout()
        
        # Nút lật ngang (trái/phải)
        self.flip_h_btn = QPushButton("⬌ Lật Ngang: TẮT")
        self.flip_h_btn.setFont(QFont("Arial", 9))
        self.flip_h_btn.setMinimumHeight(38)
        self.flip_h_btn.setStyleSheet("""
            QPushButton {
                background-color: #8e44ad;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #7d3c98;
            }
            QPushButton:pressed {
                background-color: #6c3483;
            }
        """)
        self.flip_h_btn.clicked.connect(self.toggle_flip_horizontal)
        flip_layout.addWidget(self.flip_h_btn)
        
        # Nút lật dọc (trên/dưới)
        self.flip_v_btn = QPushButton("⇅ Lật Dọc: TẮT")
        self.flip_v_btn.setFont(QFont("Arial", 9))
        self.flip_v_btn.setMinimumHeight(38)
        self.flip_v_btn.setStyleSheet("""
            QPushButton {
                background-color: #e67e22;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #d35400;
            }
            QPushButton:pressed {
                background-color: #ba4a00;
            }
        """)
        self.flip_v_btn.clicked.connect(self.toggle_flip_vertical)
        flip_layout.addWidget(self.flip_v_btn)
        
        flip_info = QLabel("⬌ Lật trái/phải\n⇅ Lật trên/dưới")
        flip_info.setWordWrap(True)
        flip_info.setFont(QFont("Arial", 8))
        flip_info.setStyleSheet("color: #7f8c8d; padding: 5px;")
        flip_layout.addWidget(flip_info)
        
        self.flip_group.setLayout(flip_layout)
        control_layout.addWidget(self.flip_group)
        
        # Debug mode group (hiển thị cho cả camera và video)
        self.debug_group = QGroupBox("🔍 Chế Độ Xem")
        self.debug_group.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        debug_layout = QVBoxLayout()
        
        from PyQt6.QtWidgets import QCheckBox
        self.debug_checkbox = QCheckBox("🎯 Debug: Xem Threshold/Contour")
        self.debug_checkbox.setFont(QFont("Arial", 9))
        self.debug_checkbox.setStyleSheet("""
            QCheckBox {
                color: #2c3e50;
                padding: 8px;
            }
            QCheckBox::indicator {
                width: 22px;
                height: 22px;
            }
            QCheckBox::indicator:unchecked {
                border: 2px solid #bdc3c7;
                background-color: white;
                border-radius: 3px;
            }
            QCheckBox::indicator:checked {
                border: 2px solid #e74c3c;
                background-color: #e74c3c;
                border-radius: 3px;
            }
        """)
        self.debug_checkbox.stateChanged.connect(self.toggle_debug_mode)
        debug_layout.addWidget(self.debug_checkbox)
        
        debug_info = QLabel("☑ Bật: Xem ngưỡng & contour\n☐ Tắt: Video bình thường")
        debug_info.setWordWrap(True)
        debug_info.setFont(QFont("Arial", 8))
        debug_info.setStyleSheet("color: #7f8c8d; padding: 5px;")
        debug_layout.addWidget(debug_info)
        
        self.debug_group.setLayout(debug_layout)
        control_layout.addWidget(self.debug_group)
        
        # Start button
        self.start_btn = QPushButton("▶️ Bắt Đầu Đếm")
        self.start_btn.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        self.start_btn.setMinimumHeight(50)
        self.start_btn.setEnabled(False)
        self.start_btn.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 15px;
            }
            QPushButton:hover:enabled {
                background-color: #229954;
            }
            QPushButton:pressed:enabled {
                background-color: #1e8449;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        self.start_btn.clicked.connect(self.start_counting)
        control_layout.addWidget(self.start_btn)
        
        # Stop button
        self.stop_btn = QPushButton("⏹️ Dừng")
        self.stop_btn.setFont(QFont("Arial", 9))
        self.stop_btn.setMinimumHeight(45)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet("""
            QPushButton {
                background-color: #e67e22;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
            }
            QPushButton:hover:enabled {
                background-color: #d35400;
            }
            QPushButton:pressed:enabled {
                background-color: #ba4a00;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        self.stop_btn.clicked.connect(self.stop_counting)
        control_layout.addWidget(self.stop_btn)
        
        # Spacer
        control_layout.addStretch()
        
        # Exit button
        exit_btn = QPushButton("❌ Thoát")
        exit_btn.setFont(QFont("Arial", 9, QFont.Weight.Bold))
        exit_btn.setMinimumHeight(45)
        exit_btn.setStyleSheet("""
            QPushButton {
                background-color: #c0392b;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #a93226;
            }
            QPushButton:pressed {
                background-color: #922b21;
            }
        """)
        exit_btn.clicked.connect(self.close_application)
        control_layout.addWidget(exit_btn)
        
        # Add panels to main layout với tỉ lệ linh hoạt hơn
        main_layout.addWidget(self.video_label, 7)  # 70% cho video
        main_layout.addWidget(control_scroll, 3)     # 30% cho control panel
    
    def toggle_rotation(self):
        """Xoay camera 90 độ mỗi lần"""
        self.camera_rotation = (self.camera_rotation + 1) % 4
        rotation_icons = ["0°", "↻90°", "180°", "↺90°"]
        rotation_names = ["0°", "90° phải", "180°", "270° (90° trái)"]
        self.rotation_btn.setText(f"↻ Xoay: {rotation_icons[self.camera_rotation]}")
        print(f"[INFO] Xoay camera: {rotation_names[self.camera_rotation]}")
        # Preview sẽ tự động cập nhật ở frame tiếp theo
    
    def toggle_flip_horizontal(self):
        """Lật trái/phải video"""
        self.flip_horizontal = not self.flip_horizontal
        flip_icon = "↔️" if self.flip_horizontal else "⬌"
        flip_text = "BẬT" if self.flip_horizontal else "TẮT"
        self.flip_h_btn.setText(f"{flip_icon} Lật Ngang: {flip_text}")
        print(f"[INFO] Lật ngang (trái/phải): {flip_text}")
        # Preview sẽ tự động cập nhật ở frame tiếp theo
    
    def toggle_flip_vertical(self):
        """Lật trên/dưới video"""
        self.flip_vertical = not self.flip_vertical
        flip_icon = "⇵" if self.flip_vertical else "⇅"
        flip_text = "BẬT" if self.flip_vertical else "TẮT"
        self.flip_v_btn.setText(f"{flip_icon} Lật Dọc: {flip_text}")
        print(f"[INFO] Lật dọc (trên/dưới): {flip_text}")
        # Preview sẽ tự động cập nhật ở frame tiếp theo
    
    def toggle_debug_mode(self, state):
        """Toggle chế độ debug xem threshold/contour"""
        from PyQt6.QtCore import Qt
        self.debug_mode = (state == Qt.CheckState.Checked.value)
        mode_text = "DEBUG (Threshold/Contour)" if self.debug_mode else "NORMAL (Video màu)"
        print(f"[INFO] Chế độ hiển thị: {mode_text}")
        # Chỉ áp dụng khi đang chạy video processing, không ảnh hưởng preview
    
    def toggle_save_output(self, state):
        """Bật/tắt lưu output"""
        from PyQt6.QtCore import Qt
        self.save_output = (state == Qt.CheckState.Checked.value)
        self.select_output_btn.setEnabled(self.save_output)
        if self.save_output and self.output_path is None:
            # Tự động đề xuất tên file output
            if self.video_path and not self.is_using_camera:
                base_name = os.path.splitext(os.path.basename(self.video_path))[0]
                suggested_name = f"{base_name}_output.mp4"
                output_dir = os.path.dirname(self.video_path)
                self.output_path = os.path.join(output_dir, suggested_name)
                self.output_path_label.setText(f"📁 {os.path.basename(self.output_path)}")
                print(f"[INFO] Đề xuất đường dẫn output: {self.output_path}")
        print(f"[INFO] Lưu output: {'BẬT' if self.save_output else 'TẮT'}")
    
    def select_output_path(self):
        """Chọn đường dẫn lưu output"""
        # Đề xuất tên mặc định
        default_name = "output.mp4"
        if self.video_path and not self.is_using_camera:
            base_name = os.path.splitext(os.path.basename(self.video_path))[0]
            default_name = f"{base_name}_output.mp4"
            default_dir = os.path.dirname(self.video_path)
            default_path = os.path.join(default_dir, default_name)
        else:
            default_path = default_name
        
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Chọn Nơi Lưu Video Output",
            default_path,
            "Video Files (*.mp4 *.avi);;All Files (*)"
        )
        
        if file_path:
            # Đảm bảo có extension
            if not file_path.lower().endswith(('.mp4', '.avi')):
                file_path += '.mp4'
            self.output_path = file_path
            self.output_path_label.setText(f"📁 {os.path.basename(file_path)}")
            print(f"[INFO] Đường dẫn output: {file_path}")
        
    def select_video(self):
        """Chọn file video"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn Video",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)"
        )
        
        if file_path:
            self.video_path = file_path
            self.is_using_camera = False
            self.rotate_camera = False  # Tắt xoay cho video file
            self.rotation_group.setVisible(False)  # Ẩn nút xoay cho video file (chỉ dành cho camera)
            self.flip_group.setVisible(True)  # Hiện nút lật cho video file
            self.save_output_group.setVisible(True)  # Hiện nhóm lưu output
            self.start_btn.setEnabled(True)
            self.source_label.setText(f"📁 {os.path.basename(file_path)}")
            self.video_label.setText(f"Video đã chọn:\n{os.path.basename(file_path)}\n\nNhấn 'Bắt Đầu Đếm'")
            print(f"[INFO] Đã chọn video: {file_path}")
    
    def use_webcam(self):
        """Sử dụng camera"""
        # Quét camera có sẵn
        print("[INFO] Đang quét camera...")
        available_cameras = check_available_cameras()
        
        if not available_cameras:
            QMessageBox.critical(self, "Lỗi Camera", 
                "❌ Không tìm thấy camera nào!\n\n"
                "Kiểm tra:\n"
                "• Camera đã kết nối?\n"
                "• Driver camera đã cài?\n"
                "• Quyền camera: Settings → Privacy → Camera\n"
                "  - Bật 'Camera access'\n"
                "  - Bật 'Let desktop apps access camera'\n"
                "• Đóng app khác đang dùng camera (Teams, Zoom...)\n"
                "• Thêm Python vào Firewall (Private & Public)")
            return
        
        print(f"[INFO] Tìm thấy {len(available_cameras)} camera: {available_cameras}")
        
        # Nếu chỉ có 1 camera, tự động chọn không cần hỏi
        if len(available_cameras) == 1:
            self.camera_index = available_cameras[0]
            print(f"[INFO] Tự động chọn Camera {self.camera_index}")
        else:
            # Nếu có nhiều camera, cho phép chọn
            items = [f"Camera {idx}" for idx in available_cameras]
            
            # Hiển thị hộp thoại chọn camera
            item, ok = QInputDialog.getItem(
                self,
                "Chọn Camera",
                "Chọn camera bạn muốn sử dụng:",
                items,
                0,  # Chọn camera đầu tiên mặc định
                False
            )
            
            if ok and item:
                # Lấy số camera từ chuỗi "Camera X"
                self.camera_index = int(item.split()[-1])
                print(f"[INFO] Đã chọn Camera {self.camera_index}")
            else:
                print("[INFO] Người dùng hủy chọn camera")
                return
        
        # Gán camera đã chọn
        self.video_path = self.camera_index
        self.is_using_camera = True
        self.rotate_camera = True  # Bật xoay frame 90° cho camera ngoài
        self.rotation_group.setVisible(True)  # Hiện nút xoay cho camera
        self.flip_group.setVisible(True)  # Hiện nút lật cho camera
        self.save_output_group.setVisible(False)  # Ẩn nhóm lưu output cho camera
        self.start_btn.setEnabled(True)
        # Hiển thị đúng số camera
        self.source_label.setText(f"📷 Camera {self.camera_index}")
        
        # BẬT PREVIEW CAMERA NGAY LẬP TỨC
        self.start_camera_preview()
        print(f"[INFO] Đã bật preview Camera {self.camera_index}")
    
    def start_camera_preview(self):
        """Bắt đầu preview camera"""
        # Dừng preview cũ nếu có
        self.stop_camera_preview()
        
        # Mở camera
        self.preview_cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not self.preview_cap.isOpened():
            self.preview_cap = cv2.VideoCapture(self.camera_index)
        
        if self.preview_cap.isOpened():
            # Bật đầu timer (30 FPS = 33ms)
            self.preview_timer.start(33)
            print("[INFO] Preview camera đã bật đầu")
        else:
            QMessageBox.warning(self, "Lỗi", "Không thể mở camera để preview")
    
    def stop_camera_preview(self):
        """Dừng preview camera"""
        self.preview_timer.stop()
        if self.preview_cap is not None:
            self.preview_cap.release()
            self.preview_cap = None
            print("[INFO] Preview camera đã dừng")
    
    def update_preview(self):
        """Cập nhật preview camera"""
        if self.preview_cap is None or not self.preview_cap.isOpened():
            return
        
        ret, frame = self.preview_cap.read()
        if not ret:
            return
        
        # Áp dụng xoay theo góc 90°
        if self.camera_rotation == 1:  # 90° phải
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif self.camera_rotation == 2:  # 180°
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif self.camera_rotation == 3:  # 270° (90° trái)
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        
        # Áp dụng flip nếu bật
        if self.flip_horizontal:
            frame = cv2.flip(frame, 1)  # Lật trái/phải
        if self.flip_vertical:
            frame = cv2.flip(frame, 0)  # Lật trên/dưới
        
        # Convert và hiển thị
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        
        # Scale để fit
        scaled_pixmap = pixmap.scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.video_label.setPixmap(scaled_pixmap)
    
    def start_counting(self):
        """Bắt đầu đếm cá"""
        if self.video_path is None:
            QMessageBox.warning(self, "Cảnh báo", "Vui lòng chọn nguồn video trước!")
            return
        
        # Dừng preview nếu đang chạy
        self.stop_camera_preview()
        
        # Reset count
        self.count_label.setText("0")
        
        # Disable buttons
        self.start_btn.setEnabled(False)
        self.select_video_btn.setEnabled(False)
        self.webcam_btn.setEnabled(False)
        self.fish_size_combo.setEnabled(False)
        self.line_position_combo.setEnabled(False)  # Disable line position combo
        self.stop_btn.setEnabled(True)
        
        # Get fish size and line position
        fish_size = self.fish_size_combo.currentData()
        line_position = self.line_position_combo.currentData()
        
        # Create and start thread
        self.video_thread = VideoProcessThread(
            self.video_path, 
            fish_size, 
            self.rotate_camera, 
            self.camera_rotation, 
            self.flip_horizontal,
            self.flip_vertical,
            self.save_output,
            self.output_path,
            self.debug_mode,
            line_position
        )
        self.video_thread.frame_ready.connect(self.update_frame)
        self.video_thread.finished.connect(self.video_finished)
        self.video_thread.error.connect(self.video_error)
        self.video_thread.start()
        
        line_pos_text = "Dưới cùng" if line_position == "bottom" else "Bên phải"
        print(f"[INFO] Bắt đầu xử lý video - Kích thước: {fish_size} - Vạch đếm: {line_pos_text}")
    
    def stop_counting(self):
        """Dừng quá trình đếm"""
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.stop()
            self.video_thread.wait()
            
        # Re-enable buttons
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.select_video_btn.setEnabled(True)
        self.webcam_btn.setEnabled(True)
        self.fish_size_combo.setEnabled(True)
        self.line_position_combo.setEnabled(True)  # Re-enable line position combo
        
        # Reset count label
        self.count_label.setText("0")
        
        # Bật lại preview nếu đang dùng camera
        if self.is_using_camera:
            self.start_camera_preview()
            print("[INFO] Đã dừng xử lý video và bật lại preview")
        else:
            # Reset video label về placeholder cho video file
            self.video_label.setText("Đã dừng đếm\n\nChọn nguồn mới để tiếp tục")
            print("[INFO] Đã dừng xử lý video - UI đã reset")
    
    def update_frame(self, frame, total_count, fps=0.0):
        """Update frame lên video label"""
        # Convert OpenCV BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        
        # Convert to QImage
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        
        # Convert to QPixmap
        pixmap = QPixmap.fromImage(qt_image)
        
        # Scale pixmap để fit với video label (giữ tỉ lệ khung hình)
        scaled_pixmap = pixmap.scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        
        self.video_label.setPixmap(scaled_pixmap)
        
        # Update count
        self.count_label.setText(str(total_count))
    
    def video_finished(self, total_count):
        """Xử lý khi video hoàn thành"""
        # Enable lại TẤT CẢ các nút
        self.stop_btn.setEnabled(False)
        self.start_btn.setEnabled(True)
        self.select_video_btn.setEnabled(True)
        self.webcam_btn.setEnabled(True)
        self.fish_size_combo.setEnabled(True)
        self.line_position_combo.setEnabled(True)  # Re-enable line position combo
        
        # Tạo custom message box đẹp hơn
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("🎉 Hoàn Thành Đếm Cá")
        msg_box.setIcon(QMessageBox.Icon.NoIcon)  # Bỏ icon để không có khoảng trắng
        
        # Tạo nội dung với HTML để format đẹp hơn
        fish_type = self.fish_size_combo.currentText()
        source_name = f"Camera {self.video_path}" if self.is_using_camera else os.path.basename(str(self.video_path))
        content = f"""
        <div style='text-align: center; padding: 20px;'>
            <h2 style='color: #27ae60; margin-bottom: 15px;'>✅ Đã Hoàn Thành!</h2>
            <p style='font-size: 14px; color: #555; margin-bottom: 10px;'>
                Loại cá: <b>{fish_type}</b>
            </p>
            <div style='background-color: #e8f5e9; padding: 20px; border-radius: 10px; margin: 15px 0;'>
                <p style='font-size: 16px; color: #2c3e50; margin-bottom: 5px;'>
                    <b>Tổng Số Lượng Đã Đếm:</b>
                </p>
                <p style='font-size: 48px; color: #27ae60; font-weight: bold; margin: 10px 0;'>
                    {total_count}
                </p>
                <p style='font-size: 14px; color: #7f8c8d;'>con cá</p>
            </div>
            <p style='font-size: 12px; color: #95a5a6; margin-top: 15px;'>
                Nguồn: {source_name}
            </p>
            <p style='font-size: 11px; color: #3498db; margin-top: 10px;'>
                💡 Bạn có thể chọn nguồn mới để tiếp tục đếm
            </p>
        </div>
        """
        msg_box.setText(content)
        
        # Style cho message box
        msg_box.setStyleSheet("""
            QMessageBox {
                background-color: white;
            }
            QMessageBox QLabel {
                color: black;
                min-width: 400px;
            }
            QPushButton {
                background-color: #27ae60;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 8px 20px;
                font-size: 12px;
                font-weight: bold;
                min-width: 80px;
            }
            QPushButton:hover {
                background-color: #229954;
            }
            QPushButton:pressed {
                background-color: #1e8449;
            }
        """)
        
        # Đổi text nút OK
        msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)
        ok_button = msg_box.button(QMessageBox.StandardButton.Ok)
        ok_button.setText("✓ Đóng")
        
        msg_box.exec()
        
        print(f"[INFO] Video hoàn thành - Tổng đếm: {total_count} - UI đã reset")
    
    def video_error(self, error_msg):
        """Xử lý lỗi"""
        self.start_btn.setEnabled(True)
        self.select_video_btn.setEnabled(True)
        self.fish_size_combo.setEnabled(True)
        self.stop_btn.setEnabled(False)
        
        QMessageBox.critical(self, "Lỗi", error_msg)
        print(f"[ERROR] {error_msg}")
    
    def close_application(self):
        """Đóng ứng dụng"""
        # Stop video thread if running
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.stop()
            self.video_thread.wait()
        
        # Stop preview if running
        self.stop_camera_preview()
        
        self.close()


def main():
    """Main function"""
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle('Fusion')
    
    window = FishCountingApp()
    window.show()
    
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
