"""
Configuration module - Chứa tất cả các tham số cấu hình
"""

# ---------------- VIDEO CONFIG ----------------
SCALE = 0.4
SHOW_VIS = True
SAVE_OUTPUT = True
OUTPUT_PATH = "output.mp4"
VERBOSE = True

# ---------------- DETECTION CONFIG ----------------
COLOR_THRESH = 80
MIN_AREA = 500
MAX_AREA = 50000000
DETECT_EVERY = 1

# ---------------- MOTION DETECTION CONFIG ----------------
ALPHA_BG = 0.01
MOTION_THRESH = 12
OPTICAL_FLOW_MG_THR = 1.2
RECENT_MOTION_FRAMES = 6

# ---------------- TRACKING CONFIG ----------------
MAX_AGE = 1
GATING_DISTANCE = 100.0
GATING_SPEED_SCALE = 3.0
MIN_TRACK_AGE = 2

# ---------------- EXIT/COUNTING CONFIG ----------------
EXIT_MARGIN = 50
RIGHT_EXIT_RATIO = 0.9
LEFT_DET_RATIO = 0.05
RIGHTWARD_MIN_TRAVEL = 3
RECENT_EXIT_TTL = 15
RECENT_EXIT_DIST = 20

# ---------------- FAST LOST CONFIG ----------------
FAST_LOST_MISSED = 1
TRACK_SPEED_THRESHOLD = 1.0
FAST_LOST_RIGHT_MARGIN = 1000
SAVE_EXITS = False
