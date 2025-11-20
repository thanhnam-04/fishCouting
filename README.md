# Fish Counting

Dự án đếm cá sử dụng OpenCV và computer vision.

## Cài đặt

### Yêu cầu hệ thống
- Python 3.8 trở lên
- uv (trình quản lý package nhanh cho Python)

### Cài đặt uv

Nếu chưa có uv, cài đặt bằng một trong các cách sau:

**Windows (PowerShell):**
```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS/Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Cài đặt thư viện

1. Clone repository:
```bash
git clone <repository-url>
cd fishCouting
```

2. Cài đặt các thư viện cần thiết:
```bash
uv sync
```

**Cách cũ (sử dụng pip):**
```bash
pip install -r requirements.txt
```

## Chạy ứng dụng

### Chạy file main.py

```bash
python main.py
```

### Build file exe (tùy chọn)

Nếu muốn tạo file executable:
```bash
pyinstaller main.spec
```

File exe sẽ được tạo trong thư mục `dist/`.

## Cấu trúc dự án

```
fishCouting/
├── main.py              # File chính để chạy ứng dụng
├── open_cv.py           # Module xử lý OpenCV
├── requirements.txt     # Danh sách thư viện cần thiết
├── main.spec           # Cấu hình PyInstaller
└── modules/            # Thư mục chứa các module
    ├── config.py       # Cấu hình
    ├── detection.py    # Phát hiện đối tượng
    ├── tracking.py     # Theo dõi đối tượng
    ├── utils.py        # Tiện ích
    └── video_processor.py  # Xử lý video
```

## Ghi chú

- Đảm bảo đã cài đặt Python và pip trước khi thực hiện các bước trên
- Nếu gặp lỗi khi cài đặt opencv-python, hãy thử cài đặt opencv-python-headless
