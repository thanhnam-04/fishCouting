import cv2
import numpy as np
import time
import os
from collections import deque
from math import sqrt

# ---------------- GLOBAL CONFIG (có thể chỉnh) ----------------
VIDEO_LIST = [r"C:\Users\ADMIN\Downloads\Video\to_52_2.mp4"] 

# VIDEO PROCESSING
SCALE = 0.4                 # Tỷ lệ resize video (0.4 = 40% kích thước gốc) - giảm để xử lý nhanh hơn
SHOW_VIS = True             # Hiển thị visualization (True/False)
VERBOSE = True              # In log chi tiết ra console (True/False)

# DETECTION CONFIG
COLOR_THRESH = 40           # Ngưỡng độ tối (V channel trong HSV). Tăng = nhạy hơn với vùng tối
MIN_AREA = 50            # Diện tích tối thiểu (px²) để coi là cá. Giảm = phát hiện cá nhỏ hơn
MAX_AREA = 50000000         # Diện tích tối đa (px²) để loại bỏ vùng quá lớn
DETECT_EVERY = 1            # Chạy detection mỗi N frames (1=mọi frame, 3=mỗi 3 frames). Tăng = nhanh hơn

# MOTION DETECTION CONFIG
ALPHA_BG = 0.01             # Tốc độ cập nhật background (0.01 = chậm, 0.1 = nhanh)
MOTION_THRESH = 12          # Ngưỡng chuyển động. Giảm = nhạy hơn với chuyển động nhỏ

# TRACKING CONFIG
MAX_AGE = 1                 # Số frame tối đa track bị mất trước khi xóa (1 = xóa ngay, 3 = giữ lâu hơn)
GATING_DISTANCE = 100.0     # Khoảng cách tối đa (px) để match detection với track
GATING_SPEED_SCALE = 3.0    # Hệ số tăng gating theo tốc độ (track nhanh = gating lớn hơn)

# EXIT/COUNTING CONFIG
EXIT_MARGIN = 50             # Margin (px) từ EXIT_X để coi như đã exit. Giảm = đếm chính xác hơn
RIGHT_EXIT_RATIO = 1      # Vị trí vạch đỏ (exit line) = 0.9 * chiều rộng frame
LEFT_DET_RATIO = 0.05       # Chỉ detect khi centroid >= 0.05 * chiều rộng (bỏ qua vùng trái)
MIN_TRACK_AGE = 1           # Track phải tồn tại >= N frames mới được đếm. Giảm = đếm sớm hơn
RECENT_EXIT_TTL = 15        # Số frames để lưu recent_exits (tránh đếm trùng)
RECENT_EXIT_DIST = 20       # Khoảng cách (px) centroid để coi là trùng với exit trước đó
RIGHTWARD_MIN_TRAVEL = 3    # (Không dùng trong code hiện tại)


# OUTPUT CONFIG
SAVE_OUTPUT = True          # Lưu video output ra file (True/False)
OUTPUT_PATH = "output.mp4"  # Đường dẫn file output
# --------------------------------------------------------------

# ADVANCED CONFIG (Không nên sửa trừ khi hiểu rõ)
FAST_LOST_MISSED = 1            # Số frame bị missed trước khi xem xét fast-lost
TRACK_SPEED_THRESHOLD = 1.0     # Tốc độ ngang (px/frame) để coi là 'fast'. Giảm = phát hiện cá chậm hơn
FAST_LOST_RIGHT_MARGIN = 1000   # Margin (px) từ EXIT_X để xem xét fast-lost
SAVE_EXITS = False              # Lưu ảnh crop của cá exit (True/False) - Không dùng trong code này
OPTICAL_FLOW_MG_THR = 1.2       # Ngưỡng magnitude cho optical flow (không dùng vì đã tắt)
RECENT_MOTION_FRAMES = 6        # Số frames lưu lịch sử motion gần đây
USE_OPTICAL_FLOW = False        # ✅ TẮT optical flow để tăng tốc độ xử lý (2x nhanh hơn)
# ----------------------------------------------------------------

# Simple Kalman with state [cx, cy, vx, vy]
class KalmanSimple:
    def __init__(self, cx, cy, dt=1.0):
        self.dt = float(dt)
        self.x = np.array([cx, cy, 0., 0.], dtype=float)
        self.P = np.eye(4) * 50.0
        self.F = np.array([[1,0,self.dt,0],
                           [0,1,0,self.dt],
                           [0,0,1,0],
                           [0,0,0,1]], dtype=float)
        self.H = np.array([[1,0,0,0],[0,1,0,0]], dtype=float)
        self.Q = np.eye(4) * 5.0
        self.R = np.eye(2) * 20.0

    def predict(self):
        self.x = self.F.dot(self.x)
        self.P = self.F.dot(self.P).dot(self.F.T) + self.Q
        return self.x.copy()

    def update(self, meas):
        z = np.array([meas[0], meas[1]], dtype=float)
        S = self.H.dot(self.P).dot(self.H.T) + self.R
        K = self.P.dot(self.H.T).dot(np.linalg.inv(S))
        y = z - self.H.dot(self.x)
        self.x = self.x + K.dot(y)
        self.P = (np.eye(4) - K.dot(self.H)).dot(self.P)

    def state(self):
        return self.x.copy()

# Assignment helpers (Hungarian if có)
def greedy_assign(cost):
    pairs = []
    N, M = cost.shape
    for i in range(N):
        for j in range(M):
            pairs.append((cost[i,j], i, j))
    pairs.sort(key=lambda x: x[0])
    matched_t = set(); matched_d = set(); matches = []
    for c,i,j in pairs:
        if i in matched_t or j in matched_d: continue
        if c > 1e5: break
        matched_t.add(i); matched_d.add(j); matches.append((i,j))
    unmatched_t = [i for i in range(N) if i not in matched_t]
    unmatched_d = [j for j in range(M) if j not in matched_d]
    return matches, unmatched_t, unmatched_d

try:
    from scipy.optimize import linear_sum_assignment
    def assign(cost):
        if cost.size == 0:
            return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
        r,c = linear_sum_assignment(cost)
        matches = []; unmatched_t = list(range(cost.shape[0])); unmatched_d = list(range(cost.shape[1]))
        for i,j in zip(r,c):
            if cost[i,j] > 1e5: continue
            matches.append((i,j))
            if i in unmatched_t: unmatched_t.remove(i)
            if j in unmatched_d: unmatched_d.remove(j)
        return matches, unmatched_t, unmatched_d
except Exception:
    def assign(cost):
        if cost.size == 0:
            return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
        return greedy_assign(cost)

# Preprocess & motion/color helpers
def preprocess_gray(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5,5), 0)

def get_bg_motion(gray, bg_state):
    if bg_state['bg'] is None:
        bg_state['bg'] = gray.copy().astype(np.float32)
        return np.zeros_like(gray, dtype=np.uint8)
    cv2.accumulateWeighted(gray, bg_state['bg'], ALPHA_BG)
    bg_uint = cv2.convertScaleAbs(bg_state['bg'])
    diff = cv2.absdiff(gray, bg_uint)
    _, motion = cv2.threshold(diff, MOTION_THRESH, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, kernel, iterations=1)
    motion = cv2.morphologyEx(motion, cv2.MORPH_CLOSE, kernel, iterations=1)
    return motion

def get_frame_diff_motion(gray, prev):
    if prev is None:
        return np.zeros_like(gray, dtype=np.uint8)
    diff = cv2.absdiff(gray, prev)
    _, m = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=1)
    return m

def get_flow_motion(prev_gray_local, gray):
    # ✅ BỎ QUA OPTICAL FLOW để tăng tốc
    if not USE_OPTICAL_FLOW or prev_gray_local is None:
        return np.zeros_like(gray, dtype=np.uint8), 0.0
    
    # Code cũ (chỉ chạy nếu USE_OPTICAL_FLOW = True)
    flow = cv2.calcOpticalFlowFarneback(prev_gray_local, gray, None,
                                        0.5, 3, 15, 3, 5, 1.2, 0)
    mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
    mg = float(np.mean(mag))
    m = (mag >= (OPTICAL_FLOW_MG_THR)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=1)
    return m, mg

def get_color_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    v = hsv[:,:,2]
    mask = (v <= COLOR_THRESH).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask

# find_detections respects detection region [DET_LEFT_X, DET_RIGHT_X]
def find_detections(frame, gray, prev_gray_loc, prev2_gray_loc, DET_LEFT_X, DET_RIGHT_X, bg_state):
    h_f, w_f = frame.shape[:2]
    bg_motion = get_bg_motion(gray, bg_state)
    diff1 = get_frame_diff_motion(gray, prev_gray_loc)
    diff2 = get_frame_diff_motion(gray, prev2_gray_loc)
    
    # ✅ CHỈ CHẠY OPTICAL FLOW NẾU BẬT
    if USE_OPTICAL_FLOW:
        flow_mask, mg = get_flow_motion(prev_gray_loc, gray)
    else:
        flow_mask = np.zeros_like(gray, dtype=np.uint8)
        mg = 0.0
    
    color_mask = get_color_mask(frame)

    combined_motion = cv2.bitwise_or(bg_motion, diff1)
    combined_motion = cv2.bitwise_or(combined_motion, diff2)
    if USE_OPTICAL_FLOW:
        combined_motion = cv2.bitwise_or(combined_motion, flow_mask)

    combined = cv2.bitwise_and(combined_motion, color_mask)
    combined = cv2.medianBlur(combined, 5)

    cnts, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dets = []
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    vchan = hsv[:,:,2]

    for c in cnts:
        a = cv2.contourArea(c)
        if a < MIN_AREA or a > MAX_AREA: continue
        x,y,wc,hc = cv2.boundingRect(c)
        cx = int(x + wc/2); cy = int(y + hc/2)
        # only keep detections whose centroid is inside [DET_LEFT_X, DET_RIGHT_X]
        if cx < DET_LEFT_X or cx > DET_RIGHT_X:
            continue
        x1,y1,x2,y2 = max(0,x), max(0,y), min(w_f, x+wc), min(h_f, y+hc)
        patch = vchan[y1:y2, x1:x2]
        if patch.size == 0: continue
        prop_dark = float((patch <= COLOR_THRESH).sum()) / (patch.size + 1e-9)
        if prop_dark >= 0.18:
            dets.append({'bbox':(x,y,wc,hc), 'centroid':(cx,cy), 'tlbr':(x1,y1,x2,y2), 'area':a, 'flow_mg': mg})
    # Trả về 4 giá trị như cũ, combined là ảnh mask 1 kênh
    return dets, combined, combined_motion, flow_mask

def motion_near_right(recent_motion, w_frame, thresh_px=40):
    for lm in recent_motion:
        for (bx,by,bw,bh) in lm:
            if bx + bw >= (w_frame - thresh_px):
                return True
    return False

def crosses_exit(prev_x, pred_x, exit_x):
    return (prev_x < exit_x) and (pred_x >= exit_x)

# ----------------- BATCH PROCESS -----------------
for vid_path in VIDEO_LIST:
    if not os.path.exists(vid_path):
        print(f"[SKIP] video not found: {vid_path}")
        continue

    print(f"\n=== PROCESS VIDEO {vid_path} ===")
    cap = cv2.VideoCapture(vid_path)
    if not cap.isOpened():
        print(f"Cannot open {vid_path}, skipping.")
        continue

    # read first frame to init sizes
    ret, f0 = cap.read()
    if not ret:
        print(f"Empty video {vid_path}, skipping.")
        cap.release()
        continue

    h0,w0 = f0.shape[:2]
    w = int(w0 * SCALE); h = int(h0 * SCALE)
    DET_LEFT_X = int(w * LEFT_DET_RATIO)
    EXIT_X = int(w * RIGHT_EXIT_RATIO)
    DET_RIGHT_X = EXIT_X

    last_combined_vis_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    # ***********************************************

    # reset bg/prev for this video
    bg_state = {'bg': None}
    prev_gray = None
    prev2_gray = None

    tracks = {}
    next_id = 1
    frame_idx = 0
    total_count = 0
    recent_motion = deque(maxlen=RECENT_MOTION_FRAMES)
    recent_exits = []

    # Initialize writer if requested (writer must use the resized size (w,h))
    writer = None
    if SAVE_OUTPUT:
        try:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps is None or fps <= 0 or np.isnan(fps):
                fps = 30.0
            # Writer vẫn lưu video gốc kích thước (w,h)
            writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, float(fps), (w, h))
            print(f"[INFO] Writing output to {OUTPUT_PATH} at {fps:.2f} FPS, frame size {(w,h)}")
        except Exception as e:
            print("[WARN] Cannot create VideoWriter:", e)
            writer = None

    start = time.time()
    # re-seek to first frame (we already read one)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while True:
        ret, frame_raw = cap.read()
        if not ret:
            break
        frame_idx += 1
        frame = cv2.resize(frame_raw, (w,h))
        gray = preprocess_gray(frame)

        dets = []
        combined_vis = None # Đây sẽ là ảnh mask 1 kênh
        combined_motion_vis = None
        flow_mask_vis = None
        if frame_idx % DETECT_EVERY == 0:
            dets, combined_vis, combined_motion_vis, flow_mask_vis = find_detections(
                frame, gray, prev_gray, prev2_gray, DET_LEFT_X, DET_RIGHT_X, bg_state)
            
            # *** THAY ĐỔI: Cập nhật ảnh mask BGR nếu detection đã chạy ***
            if combined_vis is not None:
                # Chuyển ảnh mask 1 kênh (trắng/đen) sang 3 kênh (BGR)
                last_combined_vis_bgr = cv2.cvtColor(combined_vis, cv2.COLOR_GRAY2BGR)
            # ************************************************************

        # build motion boxes
        mboxes = []
        cnts_m, _ = cv2.findContours(get_bg_motion(gray, bg_state), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts_m:
            a = cv2.contourArea(c)
            if a < 30: continue
            bx,by,bw_box,bh = cv2.boundingRect(c)
            mboxes.append((bx,by,bw_box,bh))
        recent_motion.append(list(mboxes))

        # predict
        pred_boxes = []; track_ids = []; track_preds = []
        for tid, t in list(tracks.items()):
            st = t['kf'].predict()
            pred_cx = float(st[0]); pred_cy = float(st[1])
            pred_boxes.append([pred_cx - t['bbox'][2]/2.0, pred_cy - t['bbox'][3]/2.0,
                               pred_cx + t['bbox'][2]/2.0, pred_cy + t['bbox'][3]/2.0])
            track_ids.append(tid)
            track_preds.append((pred_cx, pred_cy, st))

        # matching (centroid-distance)
        if len(tracks) > 0 and len(dets) > 0:
            N = len(track_ids); M = len(dets)
            cost = np.ones((N,M), dtype=float) * 1e6
            for ii in range(N):
                pred_cx, pred_cy, st = track_preds[ii]
                vx = float(st[2]); vy = float(st[3])
                speed = sqrt(vx*vx + vy*vy)
                gating = max(GATING_DISTANCE, GATING_DISTANCE + GATING_SPEED_SCALE * speed)
                for j in range(M):
                    dcx, dcy = dets[j]['centroid']
                    d = sqrt((pred_cx-dcx)**2 + (pred_cy-dcy)**2)
                    if d <= gating:
                        cost[ii,j] = d
            matches_raw, unmatched_t_raw, unmatched_d_raw = assign(cost)

            matches = []; matched_tids = set(); matched_dinds = set()
            for ti,dj in matches_raw:
                if ti < 0 or dj < 0: continue
                if cost[ti,dj] > 1e5: continue
                matches.append((ti,dj)); matched_tids.add(ti); matched_dinds.add(dj)

            unmatched_t = [i for i in range(N) if i not in matched_tids]
            unmatched_d = [j for j in range(M) if j not in matched_dinds]

            # update matched
            for ti, dj in matches:
                tid = track_ids[ti]
                if tid not in tracks: continue
                det = dets[dj]
                bx,by,bw_box,bh_box = det['bbox']; cx,cy = det['centroid']
                tracks[tid]['kf'].update([cx,cy])
                tracks[tid]['bbox'] = (bx,by,bw_box,bh_box)
                tracks[tid]['centroid'] = (cx,cy)
                tracks[tid]['missed'] = 0
                tracks[tid]['history'].append((cx,cy))
                if len(tracks[tid]['history']) >= 2:
                    (x1,y1) = tracks[tid]['history'][-2]; (x2,y2) = tracks[tid]['history'][-1]
                    vx = x2 - x1; vy = y2 - y1
                    tracks[tid]['kf'].x[2] = 0.6 * tracks[tid]['kf'].x[2] + 0.4 * vx
                    tracks[tid]['kf'].x[3] = 0.6 * tracks[tid]['kf'].x[3] + 0.4 * vy

            # unmatched tracks -> increase missed
            for idx in unmatched_t:
                if idx < 0 or idx >= len(track_ids): continue
                tid = track_ids[idx]
                if tid in tracks:
                    tracks[tid]['missed'] += 1

            # FAST-LOST handling (giữ y hệt bản gốc)
            to_fast_lost = []
            for tid, t in list(tracks.items()):
                missed = t.get('missed',0)
                age = t.get('age',1)
                st = t['kf'].state()
                pred_cx = float(st[0]); pred_cy = float(st[1])
                vx = float(st[2]); vy = float(st[3])
                bw_box = t['bbox'][2] if 'bbox' in t and t.get('bbox') is not None else 20
                right_edge_pred = pred_cx + bw_box/2.0
                if missed >= FAST_LOST_MISSED and age >= MIN_TRACK_AGE and vx >= TRACK_SPEED_THRESHOLD and right_edge_pred >= (EXIT_X - FAST_LOST_RIGHT_MARGIN):
                    cx_hist = t['centroid'][0] if t.get('centroid') is not None else pred_cx
                    cy_hist = t['centroid'][1] if t.get('centroid') is not None else pred_cy
                    duplicate = False
                    for re in recent_exits:
                        if frame_idx - re['frame'] > RECENT_EXIT_TTL:
                            continue
                        dist = sqrt((cx_hist - re['cx'])**2 + (cy_hist - re['cy'])**2)
                        if dist <= RECENT_EXIT_DIST:
                            duplicate = True
                            break
                    if duplicate:
                        if VERBOSE:
                            print(f"[FAST_LOST_SKIP_DUPLICATE] tid={tid} skip")
                        continue
                    to_fast_lost.append((tid, cx_hist, cy_hist, pred_cx))
            for (tid, cx_hist, cy_hist, pred_cx) in to_fast_lost:
                t = tracks.get(tid, None)
                if t is None:
                    continue
                recent_exits.append({'cx': float(cx_hist), 'cy': float(cy_hist), 'frame': frame_idx})
                bx,by,bw_box,bh_box = t['bbox']
                
                # Estimate area from bbox
                bbox_area = bw_box * bh_box
                TWO_FISH_AREA_THRESHOLD = 3700
                if bbox_area > TWO_FISH_AREA_THRESHOLD:
                    count_increment = 2
                    if VERBOSE:
                        print(f"[2_FISH_DETECTED_FAST_LOST] tid={tid} bbox_area={bbox_area:.0f} > {TWO_FISH_AREA_THRESHOLD} -> count as 2")
                else:
                    count_increment = 1
                
                x1c = int(max(0, bx)); y1c = int(max(0, by))
                x2c = int(min(w, bx + bw_box)); y2c = int(min(h, by + bh_box))
                pad = int(0.12 * max(bw_box, bh_box))
                xa = max(0, x1c-pad); xb = min(w, x2c+pad); ya = max(0, y1c-pad); yb = min(h, y2c+pad)
                # phiên bản này không lưu crop; chỉ log
                if VERBOSE:
                    print(f"[FAST_LOST_COUNT] vid={os.path.basename(vid_path)} frame={frame_idx} id={tid} pred_cx={pred_cx:.1f} TOTAL_BEFORE={total_count}")
                # log thay vì ghi CSV
                print({'frame':frame_idx, 'id':tid, 'pred_cx':pred_cx, 'prev_cx':t.get('prev_cx',''), 'bbox':str(t['bbox']), 'reason':'fast_lost', 'count': count_increment})
                total_count += count_increment
                if VERBOSE:
                    print(f"[FAST_LOST_COUNT] vid={os.path.basename(vid_path)} frame={frame_idx} id={tid} +{count_increment} TOTAL={total_count}")
                try:
                    del tracks[tid]
                except Exception:
                    pass

            # unmatched detections -> new tracks (with skip near recent exits or beyond exit)
            for j in unmatched_d:
                if j < 0 or j >= len(dets): continue
                det = dets[j]
                bx,by,bw_box,bh_box = det['bbox']; cx,cy = det['centroid']
                right_edge_det = bx + bw_box
                if right_edge_det >= (EXIT_X - EXIT_MARGIN):
                    if VERBOSE:
                        print(f"[SKIP_CREATE] det at/right of EXIT_X, skip creation cx={cx} right_edge={right_edge_det:.1f}")
                    continue
                skip_due_recent_exit = False
                for re in recent_exits:
                    if frame_idx - re['frame'] > RECENT_EXIT_TTL:
                        continue
                    dist = sqrt((cx - re['cx'])**2 + (cy - re['cy'])**2)
                    if dist <= RECENT_EXIT_DIST:
                        skip_due_recent_exit = True
                        if VERBOSE:
                            print(f"[SKIP_CREATE_NEAR_RECENT_EXIT] dist={dist:.1f} cx={cx} cy={cy}")
                        break
                if skip_due_recent_exit:
                    continue
                kf = KalmanSimple(cx, cy)
                tracks[next_id] = {'kf': kf, 'bbox':(bx,by,bw_box,bh_box), 'centroid':(cx,cy),
                                  'missed':0, 'prev_cx':cx, 'history': deque([(cx,cy)], maxlen=5), 'age':1}
                if VERBOSE:
                    print(f"[NEW] vid={os.path.basename(vid_path)} id={next_id} bbox={(bx,by,bw_box,bh_box)}")
                next_id += 1

        else:
            # no existing tracks -> create from detections (same checks)
            if len(dets) > 0:
                for det in dets:
                    bx,by,bw_box,bh_box = det['bbox']; cx,cy = det['centroid']
                    right_edge_det = bx + bw_box
                    if right_edge_det >= (EXIT_X - EXIT_MARGIN):
                        if VERBOSE:
                            print(f"[SKIP_CREATE_TOPLEVEL] det at/right of EXIT_X, skip creation cx={cx} right_edge={right_edge_det:.1f}")
                        continue
                    skip_due_recent_exit = False
                    for re in recent_exits:
                        if frame_idx - re['frame'] > RECENT_EXIT_TTL:
                            continue
                        dist = sqrt((cx - re['cx'])**2 + (cy - re['cy'])**2)
                        if dist <= RECENT_EXIT_DIST:
                            skip_due_recent_exit = True
                            if VERBOSE:
                                print(f"[SKIP_CREATE_NEAR_RECENT_EXIT_TOP] dist={dist:.1f} cx={cx} cy={cy}")
                            break
                    if skip_due_recent_exit:
                        continue
                    kf = KalmanSimple(cx, cy)
                    tracks[next_id] = {'kf': kf, 'bbox':(bx,by,bw_box,bh_box), 'centroid':(cx,cy),
                                      'missed':0, 'prev_cx':cx, 'history': deque([(cx,cy)], maxlen=5), 'age':1}
                    if VERBOSE:
                        print(f"[NEW] vid={os.path.basename(vid_path)} id={next_id} bbox={(bx,by,bw_box,bh_box)}")
                    next_id += 1

        # CHECK RIGHT-EDGE ENTRY -> IMMEDIATE DELETE & COUNT
        for tid, t in list(tracks.items()):
            bx,by,bw_box,bh_box = t['bbox']
            right_edge = float(bx + bw_box)
            if right_edge >= (EXIT_X - EXIT_MARGIN) and t.get('age',0) >= MIN_TRACK_AGE:
                cx_hist = t['centroid'][0] if t.get('centroid') is not None else (t['history'][-1][0] if len(t['history'])>0 else None)
                cy_hist = t['centroid'][1] if t.get('centroid') is not None else (t['history'][-1][1] if len(t['history'])>0 else None)
                if cx_hist is None:
                    cx_hist = (bx + bx + bw_box) / 2.0
                    cy_hist = (by + by + bh_box) / 2.0
                recent_exits.append({'cx': float(cx_hist), 'cy': float(cy_hist), 'frame': frame_idx})
                
                # Estimate area from bbox (approximation)
                bbox_area = bw_box * bh_box
                
                # If area is large (>3700), count as 2 fish
                TWO_FISH_AREA_THRESHOLD = 3700
                if bbox_area > TWO_FISH_AREA_THRESHOLD:
                    count_increment = 2
                    if VERBOSE:
                        print(f"[2_FISH_DETECTED] tid={tid} bbox_area={bbox_area:.0f} > {TWO_FISH_AREA_THRESHOLD} -> count as 2")
                else:
                    count_increment = 1
                
                # không lưu crop, chỉ log
                st = t['kf'].state()
                pred_cx = float(st[0])
                prev_cx = t.get('prev_cx', None)
                print({'frame':frame_idx, 'id':tid, 'pred_cx':pred_cx, 'prev_cx':prev_cx if prev_cx is not None else '', 'bbox':str(t['bbox']), 'reason':'right_edge', 'count': count_increment})
                total_count += count_increment
                if VERBOSE:
                    print(f"[EXIT_IMMEDIATE] vid={os.path.basename(vid_path)} frame={frame_idx} id={tid} right_edge={right_edge:.1f} EXIT_X={EXIT_X} +{count_increment} TOTAL={total_count}")
                if tid in tracks:
                    del tracks[tid]

        # remove stale tracks
        to_del = []
        for tid, t in list(tracks.items()):
            if t['missed'] > MAX_AGE:
                to_del.append(tid)
        for tid in to_del:
            if VERBOSE:
                print(f"[DEL] vid={os.path.basename(vid_path)} id={tid} missed={tracks[tid]['missed']}")
            del tracks[tid]

        # purge old recent_exits
        recent_exits = [re for re in recent_exits if frame_idx - re['frame'] <= RECENT_EXIT_TTL]

        # update prev_cx and age for alive tracks
        for tid, t in tracks.items():
            if len(t['history'])>0:
                t['prev_cx'] = t['history'][-1][0]
            t['age'] = t.get('age', 1) + 1

        # visualization (CHỈ vis)
        if SHOW_VIS:
            vis = frame.copy()
            cv2.line(vis, (DET_LEFT_X,0), (DET_LEFT_X,h), (0,200,200), 2)
            cv2.line(vis, (EXIT_X,0), (EXIT_X,h), (0,0,255), 2)
            if dets is not None:
                for d in dets:
                    bx,by,bw_box,bh_box = d['bbox']
                    cv2.rectangle(vis, (int(bx),int(by)), (int(bx+bw_box), int(by+bh_box)), (0,255,0), 1)
            
            # Draw tracks with color coding based on bbox area
            TWO_FISH_AREA_THRESHOLD = 3700
            for tid, t in tracks.items():
                bx,by,bw_box,bh_box = t['bbox']
                cx,cy = t['centroid']
                bbox_area = bw_box * bh_box
                
                # Magenta for merged fish (area > 3700), Cyan for normal
                if bbox_area > TWO_FISH_AREA_THRESHOLD:
                    color = (255, 0, 255)  # Magenta (BGR)
                else:
                    color = (0, 255, 255)  # Cyan (BGR)
                
                cv2.rectangle(vis, (int(bx),int(by)), (int(bx+bw_box), int(by+bh_box)), color, 2)
                cv2.circle(vis, (int(cx), int(cy)), 3, color, -1)
                
                # Add (x2) label for merged fish
                label = f"{tid}"
                if bbox_area > TWO_FISH_AREA_THRESHOLD:
                    label = f"{tid} (x2)"
                cv2.putText(vis, label, (int(cx)+5,int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            cv2.putText(vis, f"Count: {total_count}", (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0),2)
            
            # Resize cửa sổ để dễ xem (giảm 70% kích thước)
            display_scale = 0.7
            display_w = int(w * display_scale)
            display_h = int(h * display_scale)
            vis_display = cv2.resize(vis, (display_w, display_h))
            
            # Hiển thị cửa sổ video gốc
            cv2.imshow('vis', vis_display)
            
            # *** THAY ĐỔI: Hiển thị cửa sổ mask ***
            # Hiển thị ảnh mask (BGR) đã được cập nhật gần nhất (cũng resize nhỏ hơn)
            mask_display = cv2.resize(last_combined_vis_bgr, (display_w, display_h))
            cv2.imshow('Combined Mask', mask_display)
            # **************************************

            # LƯU nếu bật (chỉ lưu 'vis', không lưu mask)
            if SAVE_OUTPUT and writer is not None:
                try:
                    writer.write(vis)
                except Exception as e:
                    # nếu lỗi writer thì bỏ qua ghi tiếp
                    if VERBOSE:
                        print("[WARN] writer.write failed:", e)
                    writer = None

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        else:
            # Nếu không show visuals nhưng vẫn cần ghi (rare), vẫn ghi vis frame (frame itself)
            if SAVE_OUTPUT and writer is not None:
                try:
                    # Lưu frame gốc, không phải 'vis' đã vẽ
                    writer.write(frame)
                except Exception as e:
                    if VERBOSE:
                        print("[WARN] writer.write failed:", e)
                    writer = None

        # shift gray buffers
        prev2_gray = prev_gray
        prev_gray = gray

    # done video
    end = time.time()
    cap.release()
    if writer is not None:
        writer.release()
        if VERBOSE:
            print(f"[INFO] Saved output to {OUTPUT_PATH}")
    if SHOW_VIS:
        cv2.destroyAllWindows()
    print(f"Finished {os.path.basename(vid_path)}. Total counted (exit right): {total_count}. Elapsed(s): {end-start:.2f}")

print("All done. (outputs saved only if SAVE_OUTPUT=True)")