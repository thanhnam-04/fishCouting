"""
Configuration module - Chứa tất cả các tham số cấu hình
"""

# ---------------- VIDEO CONFIG ----------------
SCALE = 0.4
SHOW_VIS = True
SAVE_OUTPUT = False  # ĐÃ XÓA chức năng lưu video
OUTPUT_PATH = "output.mp4"
VERBOSE = True

# ---------------- FRAME SAVING CONFIG ----------------
SAVE_FRAMES = False  # ĐÃ XÓA chức năng lưu frames
FRAMES_DIR = "saved_frames"  # Thư mục lưu frames
SAVE_FRAME_INTERVAL = 1  # Lưu TẤT CẢ frames (mỗi frame đều được lưu)
SAVE_ORIGINAL_FRAME = False  # False: FULL SIZE + CÓ visualization (bbox, count) ✅ 
                             # True: FULL SIZE + KHÔNG visualization (frame gốc sạch)

# Camera flip options (cho camera bị ngược)
# 0: lật theo trục dọc (vertical flip - lật trên/dưới)
# 1: lật theo trục ngang (horizontal flip - lật trái/phải) 
# -1: lật cả hai trục (180 độ)
# None: không lật
CAMERA_FLIP = 0  # Đổi thành 1 hoặc -1 nếu cần

# ---------------- DETECTION CONFIG ----------------
COLOR_THRESH = 110
MIN_AREA = 50
MAX_AREA = 50000000
DETECT_EVERY = 1

# ---------------- MOTION DETECTION CONFIG ----------------
ALPHA_BG = 0.01
MOTION_THRESH = 12
OPTICAL_FLOW_MG_THR = 1.2
USE_OPTICAL_FLOW = False  # ✅ TẮT optical flow để tăng tốc
RECENT_MOTION_FRAMES = 6

# ---------------- TRACKING CONFIG ----------------
MAX_AGE = 3
GATING_DISTANCE = 100.0
GATING_SPEED_SCALE = 3.0
MIN_TRACK_AGE = 2

# ---------------- EXIT/COUNTING CONFIG ----------------
EXIT_MARGIN = 50
BOTTOM_EXIT_RATIO = 0.85  # Vạch đếm ở 85% chiều cao (gần đáy)
RIGHT_EXIT_RATIO = 0.85   # Vạch đếm ở 85% chiều rộng (gần bên phải)
TOP_DET_RATIO = 0.05      # Vùng phát hiện từ 5% từ trên
LEFT_DET_RATIO = 0.05     # Vùng phát hiện từ 5% từ bên trái (cho vạch bên phải)
DOWNWARD_MIN_TRAVEL = 3   # Cá phải di chuyển xuống ít nhất 3 pixel
RECENT_EXIT_TTL = 15
RECENT_EXIT_DIST = 20
LINE_POSITION = 'bottom'  # 'bottom': vạch ngang ở dưới, 'right': vạch dọc bên phải

# ---------------- FAST LOST CONFIG ----------------
FAST_LOST_MISSED = 1
TRACK_SPEED_THRESHOLD = 1.0
FAST_LOST_RIGHT_MARGIN = 1000
SAVE_EXITS = False


# ---------------- FISH SIZE PRESETS ----------------
FISH_PRESETS = {
    'small': {
        'MIN_AREA': 500,
        'MAX_AREA': 5000,
        'GATING_DISTANCE': 100.0,
        'EXIT_MARGIN': 50,
        'RECENT_EXIT_DIST': 20,
        'COLOR_THRESH': 160,
        'MOTION_THRESH': 12,
        'DOWNWARD_MIN_TRAVEL': 3,
    },
    'large': {
        'MIN_AREA': 2000,
        'MAX_AREA': 50000000,
        'GATING_DISTANCE': 150.0,
        'EXIT_MARGIN': 80,
        'RECENT_EXIT_DIST': 40,
        'COLOR_THRESH': 85,
        'MOTION_THRESH': 15,
        'DOWNWARD_MIN_TRAVEL': 3,
    }
}


def apply_preset(preset_name):
    """Áp dụng preset cho kích thước cá"""
    global COLOR_THRESH, MIN_AREA, MAX_AREA, GATING_DISTANCE
    global EXIT_MARGIN, RECENT_EXIT_DIST, MOTION_THRESH
    
    if preset_name not in FISH_PRESETS:
        print(f"[WARN] Preset '{preset_name}' not found, using default")
        return
    
    preset = FISH_PRESETS[preset_name]
    MIN_AREA = preset['MIN_AREA']
    MAX_AREA = preset['MAX_AREA']
    GATING_DISTANCE = preset['GATING_DISTANCE']
    EXIT_MARGIN = preset['EXIT_MARGIN']
    RECENT_EXIT_DIST = preset['RECENT_EXIT_DIST']
    COLOR_THRESH = preset['COLOR_THRESH']
    MOTION_THRESH = preset['MOTION_THRESH']
    
    print(f"[INFO] Applied preset: {preset_name.upper()}")
    print(f"       MIN_AREA={MIN_AREA}, EXIT_MARGIN={EXIT_MARGIN}")
