"""
Detection module - Xử lý phát hiện đối tượng
"""
import cv2
import numpy as np
from modules.config import (
    COLOR_THRESH, MIN_AREA, MAX_AREA, ALPHA_BG, 
    MOTION_THRESH, OPTICAL_FLOW_MG_THR, USE_OPTICAL_FLOW
)


def preprocess_gray(frame):
    """Chuyển đổi frame sang grayscale và làm mờ"""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0)


def get_bg_motion(gray, bg_state):
    """Phát hiện chuyển động sử dụng background subtraction"""
    if bg_state['bg'] is None:
        bg_state['bg'] = gray.copy().astype(np.float32)
        return np.zeros_like(gray, dtype=np.uint8)
    
    cv2.accumulateWeighted(gray, bg_state['bg'], ALPHA_BG)
    bg_uint = cv2.convertScaleAbs(bg_state['bg'])
    diff = cv2.absdiff(gray, bg_uint)
    _, motion = cv2.threshold(diff, MOTION_THRESH, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, kernel, iterations=1)
    motion = cv2.morphologyEx(motion, cv2.MORPH_CLOSE, kernel, iterations=1)
    return motion


def get_frame_diff_motion(gray, prev):
    """Phát hiện chuyển động bằng frame difference"""
    if prev is None:
        return np.zeros_like(gray, dtype=np.uint8)
    
    diff = cv2.absdiff(gray, prev)
    _, m = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=1)
    return m


def get_flow_motion(prev_gray_local, gray):
    """Phát hiện chuyển động bằng optical flow - ✅ ĐANG TẮT"""
    # ✅ TẮT OPTICAL FLOW để tăng tốc độ xử lý
    if not USE_OPTICAL_FLOW or prev_gray_local is None:
        return np.zeros_like(gray, dtype=np.uint8), 0.0
    
    flow = cv2.calcOpticalFlowFarneback(prev_gray_local, gray, None,
                                        0.5, 3, 15, 3, 5, 1.2, 0)
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    mg = float(np.mean(mag))
    m = (mag >= OPTICAL_FLOW_MG_THR).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=1)
    return m, mg


def get_color_mask(frame):
    """Tạo mask dựa trên ngưỡng màu (V channel trong HSV)"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    mask = (v <= COLOR_THRESH).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask


def find_detections(frame, gray, prev_gray_loc, prev2_gray_loc, DET_START, DET_END, bg_state, direction='vertical'):
    """
    Tìm các detections trong frame
    Args:
        direction: 'vertical' (DET_START=DET_TOP_Y, DET_END=DET_BOTTOM_Y) hoặc 
                   'horizontal' (DET_START=DET_LEFT_X, DET_END=DET_RIGHT_X)
    Returns: (dets, combined_vis, combined_motion_vis, flow_mask_vis)
    """
    h_f, w_f = frame.shape[:2]
    
    # Các loại motion detection
    bg_motion = get_bg_motion(gray, bg_state)
    diff1 = get_frame_diff_motion(gray, prev_gray_loc)
    diff2 = get_frame_diff_motion(gray, prev2_gray_loc)
    flow_mask, mg = get_flow_motion(prev_gray_loc, gray)
    color_mask = get_color_mask(frame)

    # Kết hợp các motion masks (✅ BỎ OPTICAL FLOW)
    combined_motion = cv2.bitwise_or(bg_motion, diff1)
    combined_motion = cv2.bitwise_or(combined_motion, diff2)
    # ✅ KHÔNG dùng optical flow nữa
    # combined_motion = cv2.bitwise_or(combined_motion, flow_mask)

    # Kết hợp với color mask
    combined = cv2.bitwise_and(combined_motion, color_mask)
    combined = cv2.medianBlur(combined, 5)

    # Tìm contours
    cnts, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dets = []
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    vchan = hsv[:, :, 2]

    for c in cnts:
        a = cv2.contourArea(c)
        if a < MIN_AREA or a > MAX_AREA:
            continue
        
        x, y, wc, hc = cv2.boundingRect(c)
        cx = int(x + wc / 2)
        cy = int(y + hc / 2)
        
        # Lọc theo hướng vạch đếm
        if direction == 'horizontal':
            # Vạch dọc bên phải - lọc theo X
            if cx < DET_START or cx > DET_END:
                continue
        else:
            # Vạch ngang dưới cùng - lọc theo Y (mặc định)
            if cy < DET_START or cy > DET_END:
                continue
        
        x1, y1, x2, y2 = max(0, x), max(0, y), min(w_f, x + wc), min(h_f, y + hc)
        patch = vchan[y1:y2, x1:x2]
        if patch.size == 0:
            continue
        
        prop_dark = float((patch <= COLOR_THRESH).sum()) / (patch.size + 1e-9)
        if prop_dark >= 0.18:
            dets.append({
                'bbox': (x, y, wc, hc),
                'centroid': (cx, cy),
                'tlbr': (x1, y1, x2, y2),
                'area': a,
                'flow_mg': mg
            })
    
    return dets, combined, combined_motion, flow_mask


def motion_near_right(recent_motion, w_frame, thresh_px=40):
    """Kiểm tra xem có chuyển động gần cạnh phải không"""
    for lm in recent_motion:
        for (bx, by, bw, bh) in lm:
            if bx + bw >= (w_frame - thresh_px):
                return True
    return False
