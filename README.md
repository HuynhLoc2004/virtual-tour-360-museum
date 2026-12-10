# Hệ thống Tham quan Thực tế ảo 360° và Số hóa Không gian Di sản Bảo tàng Lịch sử TP. Hồ Chí Minh

*(Development of an Integrated 360° Virtual Tour and 3D Digital Heritage System for the Ho Chi Minh City Museum of History)*

---

## 1. Giới thiệu đề tài
Hệ thống web hỗ trợ số hóa không gian trưng bày 360°, tái tạo mô hình cổ vật 3D, số hóa sơ đồ mặt bằng & tìm đường đi ngắn nhất, thuyết minh đa ngôn ngữ (Tiếng Việt / Tiếng Anh / Tiếng Pháp) và đặt vé tham quan trực tuyến tích hợp mã QR.

- **Sinh viên thực hiện:** Huỳnh Tấn Lộc (22686171) & Trịnh Vĩ Thành (22689411)
- **Giảng viên hướng dẫn:** TS. Trần Thị Minh Khoa
- **Đơn vị:** Khoa Công nghệ Thông tin — Trường Đại học Công nghiệp TP. Hồ Chí Minh (IUH)

---

## 2. Cấu trúc thư mục mã nguồn

```text
.
├── backend/                 # API Server (Node.js + Express + TypeScript)
├── frontend/                # Giao diện Web Client & Admin CMS (React + Vite + TypeScript)
├── stitching_worker/        # Lõi xử lý thị giác máy tính & AI ngoại tuyến (Python)
│   ├── stitcher.py          # Ghép ảnh toàn cảnh 360° (Cylindrical Warping, RootSIFT, RANSAC, Blending)
│   ├── verify_frame.py      # Kiểm tra độ nét, ánh sáng & độ khớp chồng lấn từng góc chụp
│   ├── clip_floorplan_gate.py # Kiểm duyệt ảnh sơ đồ mặt bằng ngoại tuyến bằng CLIP (ONNX)
│   ├── floorplan_analyzer.py  # Tách phòng, đọc tên (RapidOCR/Tesseract) & dựng đồ thị lối đi
│   └── ...
├── prometheus/              # Cấu hình thu thập chỉ số giám sát hệ thống
├── grafana/                 # Dashboard theo dõi hiệu năng & lưu lượng
├── maintenance_flag/        # Cờ điều khiển chế độ bảo trì hệ thống
├── .github/workflows/       # Đường ống CI/CD tự động kiểm tra & triển khai
├── docker-compose.yml       # Khởi chạy toàn bộ cụm dịch vụ (Production)
├── deploy_vps.sh            # Script triển khai ban đầu lên VPS
├── update_vps.sh            # Script cập nhật phiên bản mới trên VPS
├── maintenance.sh           # Script bật/tắt chế độ bảo trì
├── backup.sh                # Script sao lưu dữ liệu MongoDB & PostgreSQL
└── restore.sh               # Script khôi phục dữ liệu sao lưu
```

---

## 3. Công nghệ sử dụng

- **Frontend:** React, TypeScript, Vite, Pannellum (xem không gian 360°), Three.js (xem cổ vật 3D `.GLB`), EventSource (SSE realtime).
- **Backend:** Node.js, Express, TypeScript, JWT + RBAC, RabbitMQ (`amqplib`), Google TTS (3 nguồn dự phòng), PayOS (VietQR).
- **Xử lý ảnh & AI (Python):** OpenCV (CLAHE, ORB, RootSIFT, RANSAC, Laplacian Pyramid Blending), CLIP INT8 ONNX, RapidOCR / Tesseract, Dijkstra (tìm đường ngắn nhất trên mặt bằng).
- **Cơ sở dữ liệu & Hạ tầng:** MongoDB 7.0, PostgreSQL 16, Redis 7, RabbitMQ 3, Cloudflare R2 / Cloudinary, Nginx Reverse Proxy, Docker Compose, Prometheus & Grafana.

---

## 4. Hướng dẫn cài đặt & chạy cục bộ (Local Development)

### Yêu cầu môi trường
- Node.js `>= 20`
- Python `>= 3.10` (cài đặt thư viện trong `stitching_worker/requirements.txt`)
- MongoDB, PostgreSQL, Redis, RabbitMQ (hoặc chạy qua Docker)

### Bước 1: Tạo tệp cấu hình môi trường `.env`
Tạo tệp `.env` trong thư mục `backend/` với các biến kết nối phù hợp môi trường máy của bạn (MongoDB URI, PostgreSQL URL, Redis, RabbitMQ, JWT Secret, thông tin Object Storage / PayOS nếu dùng). *(Lưu ý: tệp `.env` được loại trừ khỏi Git để bảo mật thông tin cấu hình.)*

### Bước 2: Chạy Backend
```bash
cd backend
npm install
npm run dev
```

### Bước 3: Chạy Frontend
```bash
cd frontend
npm install
npm run dev
```

---

## 5. Triển khai bằng Docker Compose (Production)

```bash
docker compose up -d --build
```

Các dịch vụ chính gồm: `mongodb` (27017), `postgres` (5432), `redis` (6379), `rabbitmq` (5672/15672), `backend` (3000), `frontend` (Nginx), `prometheus` và `grafana`.
