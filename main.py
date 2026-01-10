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
    frame_ready = pyqtSignal(np.ndarray, int)  # (frame, total_count)
    finished = pyqtSignal(int)  # total_count
    error = pyqtSignal(str)  # error message
    
    def __init__(self, video_path, fish_size, rotate_camera=False, camera_rotation=0):
        super().__init__()
        self.video_path = video_path
        self.fish_size = fish_size
        self.rotate_camera = rotate_camera
        self.camera_rotation = camera_rotation  # 0-3
        self.is_running = True
        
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
                handle_fast_lost_tracks, handle_right_edge_exit,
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
            
            # Đọc frame đầu để init
            ret, f0 = cap.read()
            if not ret:
                self.error.emit("Không thể đọc frame từ nguồn video")
                cap.release()
                return
            
            h0, w0 = f0.shape[:2]
            w = int(w0 * config.SCALE)
            h = int(h0 * config.SCALE)
            DET_LEFT_X = int(w * config.LEFT_DET_RATIO)
            EXIT_X = int(w * config.RIGHT_EXIT_RATIO)
            DET_RIGHT_X = EXIT_X
            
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
            
            # Process từng frame
            while self.is_running:
                ret, frame_raw = cap.read()
                if not ret:
                    break
                
                frame_idx += 1
                
                # Xoay frame theo cài đặt camera_rotation
                if is_camera and self.camera_rotation > 0:
                    if self.camera_rotation == 1:  # Lật dọc
                        frame_raw = cv2.flip(frame_raw, 0)
                    elif self.camera_rotation == 2:  # Lật ngang
                        frame_raw = cv2.flip(frame_raw, 1)
                    elif self.camera_rotation == 3:  # Xoay 180°
                        frame_raw = cv2.flip(frame_raw, -1)
                
                frame = cv2.resize(frame_raw, (w, h))
                gray = preprocess_gray(frame)
                
                dets = []
                
                # Detection
                if frame_idx % config.DETECT_EVERY == 0:
                    dets, _, _, _ = find_detections(
                        frame, gray, prev_gray, prev2_gray, 
                        DET_LEFT_X, DET_RIGHT_X, bg_state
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
                    counted_fast_lost, recent_exits = handle_fast_lost_tracks(
                        tracks, EXIT_X, frame_idx, recent_exits, vid_basename
                    )
                    total_count += len(counted_fast_lost)
                    
                    # Unmatched detections -> new tracks
                    for j in unmatched_d:
                        if j < 0 or j >= len(dets):
                            continue
                        det = dets[j]
                        bx, by, bw_box, bh_box = det['bbox']
                        cx, cy = det['centroid']
                        right_edge_det = bx + bw_box
                        
                        if right_edge_det >= (EXIT_X - config.EXIT_MARGIN):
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
                            right_edge_det = bx + bw_box
                            
                            if right_edge_det >= (EXIT_X - config.EXIT_MARGIN):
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
                
                # CHECK RIGHT-EDGE ENTRY
                counted_right_edge, recent_exits = handle_right_edge_exit(
                    tracks, EXIT_X, config.EXIT_MARGIN, frame_idx, recent_exits, vid_basename
                )
                total_count += len(counted_right_edge)
                
                # Remove stale tracks
                remove_stale_tracks(tracks)
                
                # Purge old recent_exits
                recent_exits = purge_old_recent_exits(recent_exits, frame_idx)
                
                # Update track state
                update_track_state(tracks)
                
                # Visualization
                vis = frame.copy()
                vis = draw_visualization(vis, tracks, dets, DET_LEFT_X, EXIT_X, h, total_count)
                
                # Emit frame để hiển thị
                self.frame_ready.emit(vis, total_count)
                
                # Shift gray buffers
                prev2_gray = prev_gray
                prev_gray = gray
                
                # ✅ BỎ DELAY để xử lý nhanh hơn (như open_cv.py)
                # self.msleep(30)  # Đã tắt - gây chậm 30ms/frame
            
            # Done
            cap.release()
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
        self.camera_rotation = 0  # 0: không xoay, 1: lật dọc, 2: lật ngang, 3: xoay 180°
        self.init_ui()
        
    def init_ui(self):
        """Khởi tạo giao diện"""
        self.setWindowTitle("Hệ Thống Đếm Cá")
        self.setGeometry(100, 100, 1200, 700)
        
        # Main widget và layout
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        
        # === LEFT SIDE: Video Display (3/4) ===
        self.video_label = QLabel()
        self.video_label.setMinimumSize(800, 600)
        self.video_label.setMaximumSize(1600, 1200)
        self.video_label.setScaledContents(True)
        self.video_label.setStyleSheet("""
            QLabel {
                background-color: #2b2b2b;
                border: 2px solid #555;
                border-radius: 5px;
            }
        """)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        # Placeholder text
        placeholder_font = QFont("Arial", 16)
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
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        control_layout.setSpacing(15)
        control_layout.setContentsMargins(10, 10, 10, 10)
        
        # Title
        title_label = QLabel("BẢNG ĐIỀU KHIỂN")
        title_label.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_label.setStyleSheet("color: #2c3e50; padding: 10px;")
        control_layout.addWidget(title_label)
        
        # Count display
        count_group = QGroupBox("Số Lượng Đã Đếm")
        count_group.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        count_layout = QVBoxLayout()
        
        self.count_label = QLabel("0")
        self.count_label.setFont(QFont("Arial", 36, QFont.Weight.Bold))
        self.count_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.count_label.setStyleSheet("""
            QLabel {
                color: #27ae60;
                background-color: #ecf0f1;
                border-radius: 10px;
                padding: 20px;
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
        self.select_video_btn.setFont(QFont("Arial", 10))
        self.select_video_btn.setMinimumHeight(45)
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
        self.webcam_btn.setFont(QFont("Arial", 10))
        self.webcam_btn.setMinimumHeight(45)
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
        self.fish_size_combo.setFont(QFont("Arial", 11))
        self.fish_size_combo.setMinimumHeight(40)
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
        
        # Camera rotation selection (chỉ hiển khi dùng camera)
        self.rotation_group = QGroupBox("🔄 Xoay Camera")
        self.rotation_group.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        self.rotation_group.setVisible(False)  # Ẩn mặc định
        rotation_layout = QVBoxLayout()
        
        self.rotation_btn = QPushButton("❌ Không xoay")
        self.rotation_btn.setFont(QFont("Arial", 10))
        self.rotation_btn.setMinimumHeight(45)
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
        
        rotation_info = QLabel("Click để thay đổi hướng camera")
        rotation_info.setWordWrap(True)
        rotation_info.setFont(QFont("Arial", 8))
        rotation_info.setStyleSheet("color: #7f8c8d; padding: 5px;")
        rotation_layout.addWidget(rotation_info)
        
        self.rotation_group.setLayout(rotation_layout)
        control_layout.addWidget(self.rotation_group)
        
        # Start button
        self.start_btn = QPushButton("▶️ Bắt Đầu Đếm")
        self.start_btn.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        self.start_btn.setMinimumHeight(60)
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
        self.stop_btn.setFont(QFont("Arial", 11))
        self.stop_btn.setMinimumHeight(50)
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
        exit_btn.setFont(QFont("Arial", 11, QFont.Weight.Bold))
        exit_btn.setMinimumHeight(50)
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
        
        # Add panels to main layout
        main_layout.addWidget(self.video_label, 3)  # 3/4
        main_layout.addWidget(control_panel, 1)     # 1/4
    
    def toggle_rotation(self):
        """Đổi trạng thái xoay camera"""
        self.camera_rotation = (self.camera_rotation + 1) % 4
        rotation_icons = ["❌", "↕️", "↔️", "🔄"]
        rotation_names = ["Không xoay", "Lật dọc", "Lật ngang", "Xoay 180°"]
        self.rotation_btn.setText(f"{rotation_icons[self.camera_rotation]} {rotation_names[self.camera_rotation]}")
        print(f"[INFO] Xoay camera: {rotation_names[self.camera_rotation]}")
        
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
            self.rotation_group.setVisible(False)  # Ẩn nút xoay cho video file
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
        self.start_btn.setEnabled(True)
        # Hiển thị đúng số camera
        self.source_label.setText(f"📷 Camera {self.camera_index}")
        self.video_label.setText(f"Camera đã chọn:\nCamera {self.camera_index}\n\nNhấn 'Bắt Đầu Đếm'")
    
    def start_counting(self):
        """Bắt đầu đếm cá"""
        if self.video_path is None:
            QMessageBox.warning(self, "Cảnh báo", "Vui lòng chọn nguồn video trước!")
            return
        
        # Reset count
        self.count_label.setText("0")
        
        # Disable buttons
        self.start_btn.setEnabled(False)
        self.select_video_btn.setEnabled(False)
        self.webcam_btn.setEnabled(False)
        self.fish_size_combo.setEnabled(False)
        self.stop_btn.setEnabled(True)
        
        # Get fish size
        fish_size = self.fish_size_combo.currentData()
        
        # Create and start thread
        self.video_thread = VideoProcessThread(self.video_path, fish_size, self.rotate_camera, self.camera_rotation)
        self.video_thread.frame_ready.connect(self.update_frame)
        self.video_thread.finished.connect(self.video_finished)
        self.video_thread.error.connect(self.video_error)
        self.video_thread.start()
        
        print(f"[INFO] Bắt đầu xử lý video với kích thước: {fish_size}")
    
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
        
        # Reset count label
        self.count_label.setText("0")
        
        # Reset video label về placeholder
        self.video_label.setText("Đã dừng đếm\n\nChọn nguồn mới để tiếp tục")
        
        print("[INFO] Đã dừng xử lý video - UI đã reset")
    
    def update_frame(self, frame, total_count):
        """Update frame lên video label"""
        # Convert OpenCV BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        
        # Convert to QImage
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        
        # Convert to QPixmap and display
        pixmap = QPixmap.fromImage(qt_image)
        self.video_label.setPixmap(pixmap)
        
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
