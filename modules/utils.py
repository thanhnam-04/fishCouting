"""
Utils module - Các hàm tiện ích
"""
import cv2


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
    # Vẽ detection line (cyan)
    cv2.line(vis, (DET_LEFT_X, 0), (DET_LEFT_X, h), (0, 200, 200), 2)
    
    # Vẽ exit line (đỏ)
    cv2.line(vis, (EXIT_X, 0), (EXIT_X, h), (0, 0, 255), 2)
    
    # Vẽ detections (xanh lá)
    if dets is not None:
        for d in dets:
            bx, by, bw_box, bh_box = d['bbox']
            cv2.rectangle(vis, (int(bx), int(by)), 
                         (int(bx + bw_box), int(by + bh_box)), 
                         (0, 255, 0), 1)
    
    # Vẽ tracks (vàng)
    for tid, t in tracks.items():
        bx, by, bw_box, bh_box = t['bbox']
        cx, cy = t['centroid']
        color = (0, 255, 255)
        
        cv2.rectangle(vis, (int(bx), int(by)), 
                     (int(bx + bw_box), int(by + bh_box)), 
                     color, 2)
        cv2.circle(vis, (int(cx), int(cy)), 3, color, -1)
        cv2.putText(vis, f"{tid}", (int(cx) + 5, int(cy)), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    # Vẽ count
    cv2.putText(vis, f"Count(exit right): {total_count}", 
               (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    
    return vis
