"""
Test webcam nhanh
"""
import cv2

# Thử mở webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Không thể mở webcam!")
    print("Thử đổi index: 0 → 1, 2, ...")
else:
    print("✅ Webcam đang hoạt động!")
    print("Nhấn 'q' để thoát")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        cv2.imshow('Test Webcam', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam hoạt động tốt!")
