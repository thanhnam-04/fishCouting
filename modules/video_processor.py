"""
Video Processor module - Xử lý video chính và counting logic
"""
import cv2
import numpy as np
import time
import os
from collections import deque
from math import sqrt

from modules.config import (
    SCALE, SHOW_VIS, SAVE_OUTPUT, OUTPUT_PATH, VERBOSE,
    DETECT_EVERY, TOP_DET_RATIO, BOTTOM_EXIT_RATIO,
    EXIT_MARGIN, RECENT_EXIT_TTL, RECENT_EXIT_DIST,
    RECENT_MOTION_FRAMES, MIN_TRACK_AGE, CAMERA_FLIP
)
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
from modules.utils import draw_visualization, create_control_panel, create_info_panel

# Biến global để xử lý nút dừng và các chức năng khác
stop_counting = False
is_paused = False
reset_count = False
camera_rotation = 0  # 0: không xoay, 1: lật dọc, 2: lật ngang, 3: xoay 180°

def handle_panel_click(event, x, y, flags, param):
    """Xử lý click chuột vào các nút trên panel"""
    global stop_counting, is_paused, reset_count, camera_rotation
    
    if event == cv2.EVENT_LBUTTONDOWN:
        panel_x_start = param['panel_x_start']
        panel_width = param['panel_width']
        button_x = panel_x_start + 10
        button_width = panel_width - 20
        button_height = 40
        button_spacing = 5
        
        y_pos = 130
        
        # Kiểm tra click vào nút DỪNG ĐẾM
        if button_x <= x <= button_x + button_width and y_pos <= y <= y_pos + button_height:
            print("[INFO] Nhấn nút DỪNG ĐẾM")
            stop_counting = True
        
        y_pos += button_height + button_spacing
        
        # Kiểm tra click vào nút TẠM DỪNG
        if button_x <= x <= button_x + button_width and y_pos <= y <= y_pos + button_height:
            is_paused = not is_paused
            print(f"[INFO] {'TẠM DỪNG' if is_paused else 'TIẾP TỤC'}")
        
        y_pos += button_height + button_spacing
        
        # Kiểm tra click vào nút ĐẶT LẠI
        if button_x <= x <= button_x + button_width and y_pos <= y <= y_pos + button_height:
            reset_count = True
            print("[INFO] Nhấn nút ĐẶT LẠI ĐẾM")
        
        y_pos += button_height + button_spacing
        
        # Kiểm tra click vào nút XOAY CAMERA
        if button_x <= x <= button_x + button_width and y_pos <= y <= y_pos + button_height:
            camera_rotation = (camera_rotation + 1) % 4
            rotation_names = ["Không xoay", "Lật dọc", "Lật ngang", "Xoay 180°"]
            print(f"[INFO] Xoay camera: {rotation_names[camera_rotation]}")
        
        y_pos += button_height + button_spacing
        
        # Kiểm tra click vào nút LƯU KẾT QUẢ
        if button_x <= x <= button_x + button_width and y_pos <= y <= y_pos + button_height:
            print("[INFO] Nhấn nút LƯU KẾT QUẢ (chức năng sẽ được bổ sung)")


def process_video(vid_path):
    """
    Xử lý một video và đếm số lượng fish
    
    Args:
        vid_path: đường dẫn đến video file hoặc camera index (0, 1, 2,...)
        
    Returns:
        total_count: tổng số fish đã đếm
    """
    global stop_counting, is_paused, reset_count, camera_rotation
    stop_counting = False  # Reset trạng thái dừng
    is_paused = False      # Reset trạng thái pause
    reset_count = False    # Reset trạng thái reset count
    # Không reset camera_rotation để giữ cài đặt xoay giữa các lần chạy
    
    # Kiểm tra nếu là camera hay file
    is_camera = isinstance(vid_path, int)
    
    if not is_camera and not os.path.exists(vid_path):
        print(f"[SKIP] video not found: {vid_path}")
        return 0

    print(f"\n=== PROCESS VIDEO {vid_path} ===")
    cap = cv2.VideoCapture(vid_path)
    if not cap.isOpened():
        print(f"Cannot open {vid_path}, skipping.")
        return 0

    # Đọc frame đầu để init sizes
    ret, f0 = cap.read()
    if not ret:
        print(f"Empty video {vid_path}, skipping.")
        cap.release()
        return 0

    h0, w0 = f0.shape[:2]
    w = int(w0 * SCALE)
    h = int(h0 * SCALE)
    DET_TOP_Y = int(h * TOP_DET_RATIO)
    EXIT_Y = int(h * BOTTOM_EXIT_RATIO)
    DET_BOTTOM_Y = EXIT_Y

    last_combined_vis_bgr = np.zeros((h, w, 3), dtype=np.uint8)

    # Reset bg/prev cho video này
    bg_state = {'bg': None}
    prev_gray = None
    prev2_gray = None

    tracks = {}
    next_id = 1
    frame_idx = 0
    total_count = 0
    recent_motion = deque(maxlen=RECENT_MOTION_FRAMES)
    recent_exits = []

    # Initialize writer nếu cần
    writer = None
    if SAVE_OUTPUT:
        try:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps is None or fps <= 0 or np.isnan(fps):
                fps = 30.0
            writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, float(fps), (w, h))
            print(f"[INFO] Writing output to {OUTPUT_PATH} at {fps:.2f} FPS, frame size {(w,h)}")
        except Exception as e:
            print("[WARN] Cannot create VideoWriter:", e)
            writer = None

    start = time.time()
    # Re-seek to first frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    # Xử lý tên file cho cả camera và video file
    if isinstance(vid_path, int):
        vid_basename = f"camera_{vid_path}"
    else:
        vid_basename = os.path.basename(vid_path)

    while True:
        ret, frame_raw = cap.read()
        if not ret:
            break
        
        # Áp dụng xoay camera theo nút bấm (ưu tiên camera_rotation từ nút)
        if is_camera:
            if camera_rotation == 1:  # Lật dọc
                frame_raw = cv2.flip(frame_raw, 0)
            elif camera_rotation == 2:  # Lật ngang
                frame_raw = cv2.flip(frame_raw, 1)
            elif camera_rotation == 3:  # Xoay 180°
                frame_raw = cv2.flip(frame_raw, -1)
            # camera_rotation == 0: không xoay
        
        frame_idx += 1
        frame = cv2.resize(frame_raw, (w, h))
        gray = preprocess_gray(frame)

        dets = []
        combined_vis = None
        combined_motion_vis = None
        flow_mask_vis = None
        
        if frame_idx % DETECT_EVERY == 0:
            dets, combined_vis, combined_motion_vis, flow_mask_vis = find_detections(
                frame, gray, prev_gray, prev2_gray, DET_TOP_Y, DET_BOTTOM_Y, bg_state
            )
            
            # Cập nhật ảnh mask BGR nếu detection đã chạy
            if combined_vis is not None:
                last_combined_vis_bgr = cv2.cvtColor(combined_vis, cv2.COLOR_GRAY2BGR)

        # Build motion boxes
        mboxes = []
        cnts_m, _ = cv2.findContours(get_bg_motion(gray, bg_state), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
            pred_boxes.append([pred_cx - t['bbox'][2] / 2.0, pred_cy - t['bbox'][3] / 2.0,
                              pred_cx + t['bbox'][2] / 2.0, pred_cy + t['bbox'][3] / 2.0])
            track_ids.append(tid)
            track_preds.append((pred_cx, pred_cy, st))

        # Matching
        if len(tracks) > 0 and len(dets) > 0:
            matches, unmatched_t, unmatched_d = match_detections_to_tracks(
                tracks, track_ids, track_preds, dets
            )

            # Update matched tracks
            update_matched_tracks(tracks, track_ids, matches, dets)

            # Update unmatched tracks
            update_unmatched_tracks(tracks, track_ids, unmatched_t)

            # FAST-LOST handling
            counted_fast_lost, recent_exits = handle_fast_lost_tracks(
                tracks, EXIT_Y, frame_idx, recent_exits, vid_basename
            )
            total_count += len(counted_fast_lost)
            if len(counted_fast_lost) > 0 and VERBOSE:
                print(f"[FAST_LOST_COUNT] TOTAL={total_count}")

            # Unmatched detections -> new tracks
            for j in unmatched_d:
                if j < 0 or j >= len(dets):
                    continue
                det = dets[j]
                bx, by, bw_box, bh_box = det['bbox']
                cx, cy = det['centroid']
                bottom_edge_det = by + bh_box
                
                if bottom_edge_det >= (EXIT_Y - EXIT_MARGIN):
                    if VERBOSE:
                        print(f"[SKIP_CREATE] det at/below EXIT_Y, skip creation cy={cy} bottom_edge={bottom_edge_det:.1f}")
                    continue
                
                skip_due_recent_exit = False
                for re in recent_exits:
                    if frame_idx - re['frame'] > RECENT_EXIT_TTL:
                        continue
                    dist = sqrt((cx - re['cx']) ** 2 + (cy - re['cy']) ** 2)
                    if dist <= RECENT_EXIT_DIST:
                        skip_due_recent_exit = True
                        if VERBOSE:
                            print(f"[SKIP_CREATE_NEAR_RECENT_EXIT] dist={dist:.1f} cx={cx} cy={cy}")
                        break
                
                if skip_due_recent_exit:
                    continue
                
                tracks[next_id] = create_new_track(next_id, det)
                if VERBOSE:
                    print(f"[NEW] vid={vid_basename} id={next_id} bbox={(bx,by,bw_box,bh_box)}")
                next_id += 1

        else:
            # No existing tracks -> create from detections
            if len(dets) > 0:
                for det in dets:
                    bx, by, bw_box, bh_box = det['bbox']
                    cx, cy = det['centroid']
                    bottom_edge_det = by + bh_box
                    
                    if bottom_edge_det >= (EXIT_Y - EXIT_MARGIN):
                        if VERBOSE:
                            print(f"[SKIP_CREATE_TOPLEVEL] det at/below EXIT_Y, skip creation cy={cy} bottom_edge={bottom_edge_det:.1f}")
                        continue
                    
                    skip_due_recent_exit = False
                    for re in recent_exits:
                        if frame_idx - re['frame'] > RECENT_EXIT_TTL:
                            continue
                        dist = sqrt((cx - re['cx']) ** 2 + (cy - re['cy']) ** 2)
                        if dist <= RECENT_EXIT_DIST:
                            skip_due_recent_exit = True
                            if VERBOSE:
                                print(f"[SKIP_CREATE_NEAR_RECENT_EXIT_TOP] dist={dist:.1f} cx={cx} cy={cy}")
                            break
                    
                    if skip_due_recent_exit:
                        continue
                    
                    tracks[next_id] = create_new_track(next_id, det)
                    if VERBOSE:
                        print(f"[NEW] vid={vid_basename} id={next_id} bbox={(bx,by,bw_box,bh_box)}")
                    next_id += 1

        # CHECK RIGHT-EDGE ENTRY -> IMMEDIATE DELETE & COUNT
        counted_bottom_edge, recent_exits = handle_bottom_edge_exit(
            tracks, EXIT_Y, EXIT_MARGIN, frame_idx, recent_exits, vid_basename
        )
        total_count += len(counted_bottom_edge)

        # Remove stale tracks
        remove_stale_tracks(tracks)

        # Purge old recent_exits
        recent_exits = purge_old_recent_exits(recent_exits, frame_idx)

        # Update prev_cx and age for alive tracks
        update_track_state(tracks)

        # Visualization
        if SHOW_VIS:
            vis = frame.copy()
            vis = draw_visualization(vis, tracks, dets, DET_TOP_Y, EXIT_Y, w, h, total_count)
            
            # Tạo layout 3 cột: Info panel (trái) | Video (giữa) | Control panel (phải)
            info_panel_width = 150
            control_panel_width = 180
            
            # Tạo panel trái (thông tin)
            info_panel = create_info_panel(info_panel_width, h, 
                                           vid_basename, fps=30, frame_count=frame_idx)
            
            # Tạo panel phải (điều khiển)
            control_panel = create_control_panel(control_panel_width, h, 
                                                 total_count, is_paused=is_paused,
                                                 camera_rotation=camera_rotation)
            
            # Ghép 3 phần lại: trái | giữa | phải
            combined = np.hstack([info_panel, vis, control_panel])
            
            # Hiển thị
            cv2.imshow('Fish Counting', combined)
            
            # Setup mouse callback cho panel phải
            panel_x_start = info_panel_width + w
            cv2.setMouseCallback('Fish Counting', handle_panel_click, 
                               {'panel_x_start': panel_x_start, 
                                'panel_width': control_panel_width})

            # LƯU nếu bật (chỉ lưu phần video chính)
            if SAVE_OUTPUT and writer is not None:
                try:
                    writer.write(vis)
                except Exception as e:
                    if VERBOSE:
                        print("[WARN] writer.write failed:", e)
                    writer = None

            # Xử lý phím bấm
            key = cv2.waitKey(1) & 0xFF
            
            # Xử lý reset count
            if reset_count:
                total_count = 0
                reset_count = False
                print("[INFO] Đã đặt lại số đếm về 0")
            
            # Xử lý pause
            while is_paused:
                key = cv2.waitKey(100) & 0xFF
                if key == ord('q') or stop_counting:
                    break
                # Cập nhật lại display khi pause
                control_panel = create_control_panel(control_panel_width, h, 
                                                     total_count, is_paused=True,
                                                     camera_rotation=camera_rotation)
                combined = np.hstack([info_panel, vis, control_panel])
                cv2.imshow('Fish Counting', combined)
            
            if key == ord('q') or (is_camera and key == ord('s')):
                print("[INFO] Nhấn phím dừng")
                break
            if stop_counting:
                print("[INFO] Dừng đếm theo yêu cầu")
                break
        else:
            # Nếu không show visuals nhưng vẫn cần ghi
            if SAVE_OUTPUT and writer is not None:
                try:
                    writer.write(frame)
                except Exception as e:
                    if VERBOSE:
                        print("[WARN] writer.write failed:", e)
                    writer = None

        # Shift gray buffers
        prev2_gray = prev_gray
        prev_gray = gray

    # Done video
    end = time.time()
    cap.release()
    if writer is not None:
        writer.release()
        if VERBOSE:
            print(f"[INFO] Saved output to {OUTPUT_PATH}")
    if SHOW_VIS:
        cv2.destroyAllWindows()
    
    print(f"Finished {vid_basename}. Total counted (exit right): {total_count}. Elapsed(s): {end-start:.2f}")
    
    return total_count
