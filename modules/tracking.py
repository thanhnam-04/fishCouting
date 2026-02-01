"""
Tracking module - Xử lý tracking với Kalman filter
"""
import numpy as np
from math import sqrt
from collections import deque
from modules.config import (
    GATING_DISTANCE, GATING_SPEED_SCALE, MAX_AGE,
    MIN_TRACK_AGE, EXIT_MARGIN, RECENT_EXIT_TTL,
    RECENT_EXIT_DIST, FAST_LOST_MISSED, TRACK_SPEED_THRESHOLD,
    FAST_LOST_RIGHT_MARGIN, VERBOSE
)


class KalmanSimple:
    """Kalman filter đơn giản với state [cx, cy, vx, vy]"""
    
    def __init__(self, cx, cy, dt=1.0):
        self.dt = float(dt)
        self.x = np.array([cx, cy, 0., 0.], dtype=float)
        self.P = np.eye(4) * 50.0
        self.F = np.array([[1, 0, self.dt, 0],
                           [0, 1, 0, self.dt],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]], dtype=float)
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
        self.Q = np.eye(4) * 5.0
        self.R = np.eye(2) * 20.0

    def predict(self):
        """Predict bước tiếp theo"""
        self.x = self.F.dot(self.x)
        self.P = self.F.dot(self.P).dot(self.F.T) + self.Q
        return self.x.copy()

    def update(self, meas):
        """Update với measurement mới"""
        z = np.array([meas[0], meas[1]], dtype=float)
        S = self.H.dot(self.P).dot(self.H.T) + self.R
        K = self.P.dot(self.H.T).dot(np.linalg.inv(S))
        y = z - self.H.dot(self.x)
        self.x = self.x + K.dot(y)
        self.P = (np.eye(4) - K.dot(self.H)).dot(self.P)

    def state(self):
        """Lấy state hiện tại"""
        return self.x.copy()


def greedy_assign(cost):
    """Assignment algorithm đơn giản (greedy)"""
    pairs = []
    N, M = cost.shape
    for i in range(N):
        for j in range(M):
            pairs.append((cost[i, j], i, j))
    pairs.sort(key=lambda x: x[0])
    
    matched_t = set()
    matched_d = set()
    matches = []
    
    for c, i, j in pairs:
        if i in matched_t or j in matched_d:
            continue
        if c > 1e5:
            break
        matched_t.add(i)
        matched_d.add(j)
        matches.append((i, j))
    
    unmatched_t = [i for i in range(N) if i not in matched_t]
    unmatched_d = [j for j in range(M) if j not in matched_d]
    return matches, unmatched_t, unmatched_d


# Thử import scipy, nếu không có thì dùng greedy
try:
    from scipy.optimize import linear_sum_assignment
    
    def assign(cost):
        """Assignment algorithm (Hungarian) từ scipy"""
        if cost.size == 0:
            return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
        
        r, c = linear_sum_assignment(cost)
        matches = []
        unmatched_t = list(range(cost.shape[0]))
        unmatched_d = list(range(cost.shape[1]))
        
        for i, j in zip(r, c):
            if cost[i, j] > 1e5:
                continue
            matches.append((i, j))
            if i in unmatched_t:
                unmatched_t.remove(i)
            if j in unmatched_d:
                unmatched_d.remove(j)
        
        return matches, unmatched_t, unmatched_d
        
except Exception:
    def assign(cost):
        """Fallback về greedy nếu không có scipy"""
        if cost.size == 0:
            return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
        return greedy_assign(cost)


def crosses_exit(prev_y, pred_y, exit_y):
    """Kiểm tra xem track có cross qua exit line không (theo hướng xuống)"""
    return (prev_y < exit_y) and (pred_y >= exit_y)


def create_new_track(next_id, det):
    """Tạo track mới từ detection"""
    bx, by, bw_box, bh_box = det['bbox']
    cx, cy = det['centroid']
    kf = KalmanSimple(cx, cy)
    
    track = {
        'kf': kf,
        'bbox': (bx, by, bw_box, bh_box),
        'centroid': (cx, cy),
        'missed': 0,
        'prev_cx': cx,
        'history': deque([(cx, cy)], maxlen=5),
        'age': 1
    }
    
    return track


def match_detections_to_tracks(tracks, track_ids, track_preds, dets):
    """Match detections với tracks sử dụng centroid distance"""
    if len(tracks) == 0 or len(dets) == 0:
        return [], list(range(len(track_ids))), list(range(len(dets)))
    
    N = len(track_ids)
    M = len(dets)
    cost = np.ones((N, M), dtype=float) * 1e6
    
    for ii in range(N):
        pred_cx, pred_cy, st = track_preds[ii]
        vx = float(st[2])
        vy = float(st[3])
        speed = sqrt(vx * vx + vy * vy)
        gating = max(GATING_DISTANCE, GATING_DISTANCE + GATING_SPEED_SCALE * speed)
        
        for j in range(M):
            dcx, dcy = dets[j]['centroid']
            d = sqrt((pred_cx - dcx) ** 2 + (pred_cy - dcy) ** 2)
            if d <= gating:
                cost[ii, j] = d
    
    matches_raw, unmatched_t_raw, unmatched_d_raw = assign(cost)
    
    # Filter matches với cost threshold
    matches = []
    matched_tids = set()
    matched_dinds = set()
    
    for ti, dj in matches_raw:
        if ti < 0 or dj < 0:
            continue
        if cost[ti, dj] > 1e5:
            continue
        matches.append((ti, dj))
        matched_tids.add(ti)
        matched_dinds.add(dj)
    
    unmatched_t = [i for i in range(N) if i not in matched_tids]
    unmatched_d = [j for j in range(M) if j not in matched_dinds]
    
    return matches, unmatched_t, unmatched_d


def update_matched_tracks(tracks, track_ids, matches, dets):
    """Update các tracks đã matched với detections"""
    for ti, dj in matches:
        tid = track_ids[ti]
        if tid not in tracks:
            continue
        
        det = dets[dj]
        bx, by, bw_box, bh_box = det['bbox']
        cx, cy = det['centroid']
        
        tracks[tid]['kf'].update([cx, cy])
        tracks[tid]['bbox'] = (bx, by, bw_box, bh_box)
        tracks[tid]['centroid'] = (cx, cy)
        tracks[tid]['missed'] = 0
        tracks[tid]['history'].append((cx, cy))
        
        # Update velocity từ history
        if len(tracks[tid]['history']) >= 2:
            (x1, y1) = tracks[tid]['history'][-2]
            (x2, y2) = tracks[tid]['history'][-1]
            vx = x2 - x1
            vy = y2 - y1
            tracks[tid]['kf'].x[2] = 0.6 * tracks[tid]['kf'].x[2] + 0.4 * vx
            tracks[tid]['kf'].x[3] = 0.6 * tracks[tid]['kf'].x[3] + 0.4 * vy


def update_unmatched_tracks(tracks, track_ids, unmatched_t):
    """Tăng missed count cho các tracks không matched"""
    for idx in unmatched_t:
        if idx < 0 or idx >= len(track_ids):
            continue
        tid = track_ids[idx]
        if tid in tracks:
            tracks[tid]['missed'] += 1


def handle_fast_lost_tracks(tracks, EXIT_LINE, frame_idx, recent_exits, vid_basename, direction='vertical'):
    """
    Xử lý fast-lost tracks (tracks bị lost nhanh gần exit)
    Args:
        direction: 'vertical' (EXIT_LINE = EXIT_Y) hoặc 'horizontal' (EXIT_LINE = EXIT_X)
    Returns: (to_count, recent_exits_updated)
    """
    to_fast_lost = []
    
    for tid, t in list(tracks.items()):
        missed = t.get('missed', 0)
        age = t.get('age', 1)
        st = t['kf'].state()
        pred_cx = float(st[0])
        pred_cy = float(st[1])
        vx = float(st[2])
        vy = float(st[3])
        
        if direction == 'horizontal':
            # Vạch dọc bên phải - kiểm tra di chuyển sang phải
            bw_box = t['bbox'][2] if 'bbox' in t and t.get('bbox') is not None else 20
            right_edge_pred = pred_cx + bw_box / 2.0
            
            # Kiểm tra: missed, age, vx (di chuyển sang phải), và gần right edge
            if (missed >= FAST_LOST_MISSED and 
                age >= MIN_TRACK_AGE and 
                vx >= TRACK_SPEED_THRESHOLD and 
                right_edge_pred >= (EXIT_LINE - FAST_LOST_RIGHT_MARGIN)):
                
                cx_hist = t['centroid'][0] if t.get('centroid') is not None else pred_cx
                cy_hist = t['centroid'][1] if t.get('centroid') is not None else pred_cy
                
                # Kiểm tra duplicate
                duplicate = False
                for re in recent_exits:
                    if frame_idx - re['frame'] > RECENT_EXIT_TTL:
                        continue
                    dist = sqrt((cx_hist - re['cx']) ** 2 + (cy_hist - re['cy']) ** 2)
                    if dist <= RECENT_EXIT_DIST:
                        duplicate = True
                        break
                
                if not duplicate:
                    to_fast_lost.append((tid, cx_hist, cy_hist, pred_cx))
        else:
            # Vạch ngang dưới cùng - kiểm tra di chuyển xuống (mặc định)
            bh_box = t['bbox'][3] if 'bbox' in t and t.get('bbox') is not None else 20
            bottom_edge_pred = pred_cy + bh_box / 2.0
            
            # Kiểm tra: missed, age, v_y (di chuyển xuống), và gần bottom edge
            if (missed >= FAST_LOST_MISSED and 
                age >= MIN_TRACK_AGE and 
                vy >= TRACK_SPEED_THRESHOLD and 
                bottom_edge_pred >= (EXIT_LINE - FAST_LOST_RIGHT_MARGIN)):
                
                cx_hist = t['centroid'][0] if t.get('centroid') is not None else pred_cx
                cy_hist = t['centroid'][1] if t.get('centroid') is not None else pred_cy
                
                # Kiểm tra duplicate
                duplicate = False
                for re in recent_exits:
                    if frame_idx - re['frame'] > RECENT_EXIT_TTL:
                        continue
                    dist = sqrt((cx_hist - re['cx']) ** 2 + (cy_hist - re['cy']) ** 2)
                    if dist <= RECENT_EXIT_DIST:
                        duplicate = True
                        break
                
                if not duplicate:
                    to_fast_lost.append((tid, cx_hist, cy_hist, pred_cx))
    
    # Process fast-lost tracks
    counted_tracks = []
    for (tid, cx_hist, cy_hist, pred_cx) in to_fast_lost:
        t = tracks.get(tid, None)
        if t is None:
            continue
        
        recent_exits.append({'cx': float(cx_hist), 'cy': float(cy_hist), 'frame': frame_idx})
        
        if VERBOSE:
            direction_text = "right" if direction == 'horizontal' else "bottom"
            print(f"[FAST_LOST_COUNT_{direction_text.upper()}] vid={vid_basename} frame={frame_idx} id={tid}")
        
        print({
            'frame': frame_idx,
            'id': tid,
            'bbox': str(t['bbox']),
            'reason': f'fast_lost_{direction}'
        })
        
        counted_tracks.append(tid)
        
        try:
            del tracks[tid]
        except Exception:
            pass
    
    return counted_tracks, recent_exits


def handle_bottom_edge_exit(tracks, EXIT_LINE, EXIT_MARGIN, frame_idx, recent_exits, vid_basename, direction='vertical'):
    """
    Xử lý tracks đã đến bottom/right edge (immediate count & delete)
    Args:
        direction: 'vertical' (EXIT_LINE = EXIT_Y) hoặc 'horizontal' (EXIT_LINE = EXIT_X)
    Returns: (counted_tracks, recent_exits_updated)
    """
    counted_tracks = []
    
    for tid, t in list(tracks.items()):
        bx, by, bw_box, bh_box = t['bbox']
        
        # Kiểm tra cạnh gần vạch đếm
        if direction == 'horizontal':
            # Vạch dọc bên phải - kiểm tra cạnh phải
            right_edge = float(bx + bw_box)
            near_exit = right_edge >= (EXIT_LINE - EXIT_MARGIN) and t.get('age', 0) >= MIN_TRACK_AGE
        else:
            # Vạch ngang dưới cùng - kiểm tra cạnh dưới (mặc định)
            bottom_edge = float(by + bh_box)
            near_exit = bottom_edge >= (EXIT_LINE - EXIT_MARGIN) and t.get('age', 0) >= MIN_TRACK_AGE
        
        if near_exit:
            cx_hist = t['centroid'][0] if t.get('centroid') is not None else (
                t['history'][-1][0] if len(t['history']) > 0 else None
            )
            cy_hist = t['centroid'][1] if t.get('centroid') is not None else (
                t['history'][-1][1] if len(t['history']) > 0 else None
            )
            
            if cx_hist is None:
                cx_hist = (bx + bx + bw_box) / 2.0
                cy_hist = (by + by + bh_box) / 2.0
            
            recent_exits.append({'cx': float(cx_hist), 'cy': float(cy_hist), 'frame': frame_idx})
            
            st = t['kf'].state()
            pred_cy = float(st[1])
            prev_cy = t.get('prev_cy', None)
            
            direction_text = "right_edge" if direction == 'horizontal' else "bottom_edge"
            
            print({
                'frame': frame_idx,
                'id': tid,
                'pred_cy': pred_cy,
                'prev_cy': prev_cy if prev_cy is not None else '',
                'bbox': str(t['bbox']),
                'reason': direction_text
            })
            
            counted_tracks.append(tid)
            
            if VERBOSE:
                if direction == 'horizontal':
                    right_edge = float(bx + bw_box)
                    print(f"[EXIT_IMMEDIATE] vid={vid_basename} frame={frame_idx} id={tid} right_edge={right_edge:.1f} EXIT_X={EXIT_LINE}")
                else:
                    bottom_edge = float(by + bh_box)
                    print(f"[EXIT_IMMEDIATE] vid={vid_basename} frame={frame_idx} id={tid} bottom_edge={bottom_edge:.1f} EXIT_Y={EXIT_LINE}")
            
            if tid in tracks:
                del tracks[tid]
    
    return counted_tracks, recent_exits


def remove_stale_tracks(tracks):
    """Xóa các tracks quá cũ (missed > MAX_AGE)"""
    to_del = []
    for tid, t in list(tracks.items()):
        if t['missed'] > MAX_AGE:
            to_del.append(tid)
    
    for tid in to_del:
        if VERBOSE:
            print(f"[DEL] id={tid} missed={tracks[tid]['missed']}")
        del tracks[tid]


def purge_old_recent_exits(recent_exits, frame_idx):
    """Xóa các recent exits quá cũ"""
    return [re for re in recent_exits if frame_idx - re['frame'] <= RECENT_EXIT_TTL]


def update_track_state(tracks):
    """Update prev_cx và age cho tất cả tracks còn sống"""
    for tid, t in tracks.items():
        if len(t['history']) > 0:
            t['prev_cx'] = t['history'][-1][0]
        t['age'] = t.get('age', 1) + 1
