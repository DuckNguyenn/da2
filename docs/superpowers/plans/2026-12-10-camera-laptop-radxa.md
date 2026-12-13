# Camera laptop → Radxa Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement task-by-task in this session.

**Goal:** Phát camera laptop trực tiếp cho model NPU trên Radxa và xem web hiện có.
**Architecture:** HTTP JPEG localhost qua SSH reverse forwarding; Capture nguồn camera+http có queue một frame và kiểm độ mới trước khi Monitor xử lý.
**Tech Stack:** Python stdlib HTTP/http.client/threading, OpenCV, NumPy, SSH/Tailscale hiện có.
**Spec:** docs/superpowers/specs/2026-12-10-camera-laptop-radxa-design.md

## Global Constraints

Giữ nguyên model và ngưỡng; không lưu ảnh/video hoặc thêm dependency. Loopback-only, JPEG≤2MiB, ≤1920×1080; tuổi ảnh bảo thủ≤0.25s. Không nhận lại frame ID cũ hoặc nối phiên camera mới vào phiên Monitor cũ.

## Review Focus

Ảnh cũ khi stream đứng; timeout/mất mạng; header/JPEG hỏng; timestamp và frame_age; camera/HTTP worker được dừng sạch.

### Task 1: HTTP publisher và client

Files: driver_monitor/camera_bridge.py; driver_monitor/network_capture.py; tests/test_network_camera.py.
Interfaces: FrameStore.publish(jpeg, captured_at); make_server(store, port=8766); HTTPFrameReader.fetch() trả Frame hoặc None; NetworkCapture.read(timeout), close(), live/error/eof.

- [x] Viết failing tests: publisher giữ ảnh mới nhất; HTTP frame headers; client đọc ảnh hợp lệ; chặn duplicate/stale/redirect/oversize/session đổi.
- [x] Chạy tests để xác nhận fail rồi triển khai hai module.
- [x] Kiểm HTTP tích hợp trên localhost bằng ảnh tổng hợp.

### Task 2: Kết nối Capture và công cụ laptop

Files: driver_monitor/capture.py; tools/stream_camera.py; tests/test_network_camera.py.

- [x] Test Capture nhận camera+http là live và không mở VideoCapture; không thay nhánh camera USB/video.
- [x] Thêm dispatch NetworkCapture; tool phát camera20FPS, preview và shutdown.
- [x] Test queue mới nhất, frame_age gồm transit/decode và shutdown khi đang chờ mạng.

### Task 3: Tài liệu và gói cập nhật

Files: docs/features/runtime.md; docs/guides/CAMERA_LAPTOP_RADXA.md; tools/build_radxa_bundle.py; CHECKPOINT.md.

- [x] Viết hướng dẫn hai cửa sổ CMD (SSH giữ tunnel), chọn camera và serve NPU.
- [x] Đóng gói hot update; đảm bảo full bundle có tool/guide mới.
- [x] Chạy tests liên quan, docs guard và kiểm checksum ZIP. Rà code theo requesting-code-review, xử lý findings.
- [x] Ghi bằng chứng phần mềm; không nhận là kiểm thử camera/SSH/NPU end-to-end nếu chưa chạy trên thiết bị.

## Kết quả kiểm tra

255 test Python đạt. Rà độc lập đã chấp thuận sau khi thêm hồi quy session ở HTTP503, URL viết hoa chứa credential và deadline khi header truyền chậm. Camera laptop thật truyền 20 frame640×480 qua receiver localhost, tuổi bảo thủ lớn nhất0.125s; không ghi ảnh. SSH và inference NPU với nguồn camera laptop đang chờ người dùng chạy. Bằng chứng: reports/laptop_camera_20261210/verification.json.
