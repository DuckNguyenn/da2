# Camera laptop gửi ảnh realtime cho Radxa

Người dùng đã chọn luồng camera laptop → SSH/Tailscale → Radxa xử lý NPU → web và yêu cầu triển khai.

## Phương án

- Chọn HTTP snapshot JPEG trên localhost qua SSH reverse forwarding. Dùng OpenCV và Python chuẩn đang có, giữ camera và nguồn nhận ngoài Internet công khai.
- MJPEG/RTSP thông thường thiếu metadata độ mới ảnh trong pipeline hiện tại và cần thêm cấu hình stream.
- USB over IP cần driver riêng trên Windows/Radxa; không phù hợp cho bước thử hiện tại.

## Thiết kế

- Laptop chạy tools/stream_camera.py, mặc định camera0, yêu cầu640×480, phát tối đa20FPS, JPEG85, preview trong cửa sổ camera.
- FrameStore giữ một JPEG mới nhất trong RAM cùng sequence, session và thời điểm lấy ảnh monotonic; không ghi hình.
- HTTP chỉ bind127.0.0.1. GET /frame?after=N chờ tối đa0.2s cho ảnh mới; trả JPEG với header sequence/session/age và Content-Length. Không có ảnh mới trả503; cả200/503 đều kèm session để phát hiện publisher khởi động lại.
- Laptop mở ssh -R 127.0.0.1:8766:127.0.0.1:8766 root@100.68.219.111.
- Radxa chọn source camera+http://127.0.0.1:8766. Chỉ scheme này là network camera realtime; HTTP/video khác giữ hành vi cũ.
- Client dùng HTTPConnection trực tiếp, bỏ proxy hệ thống và chặn redirect. Deadline bao trùm cả header/body; close hủy socket đang chờ. Giới hạn JPEG2MiB, kích thước1920×1080; kiểm metadata hữu hạn, sequence tăng, session cố định.
- Giữ queue một frame, timestamp theo monotonic phía nhận, acquired_at trừ tuổi ảnh bảo thủ: age do server báo cộng toàn bộ request RTT, gồm decode. Giữ max tuổi ảnh0.25s và để Monitor tiếp tục kiểm frame_age cùng processing.
- Timeout/network lỗi/ảnh trùng/quá cũ không phát lại ảnh cũ; runtime nhận thiếu dữ liệu, giữ UNKNOWN và tắt cảnh báo theo cơ chế hiện có.
- Laptop khởi động lại phiên phát làm session đổi; dừng phiên nhận và yêu cầu chạy lại serve để tránh nối hai chuỗi quan sát.
- Không đổi model, crop, quality/monitor thresholds, serial hay dashboard. Chỉ một process laptop sở hữu camera.

## Kiểm chứng và bàn giao

Unit tests cho header/JPEG/duplicate/stale/session/retry, queue mới nhất và Capture dispatch; HTTP integration bằng ảnh tổng hợp; kiểm hồi quy runtime/monitor/video.
Đóng gói hot update nguồn Python và hướng dẫn CMD/SSH vào dist/DA2-camera-laptop-20261210.zip.
Đánh dấu rõ phần mềm đã kiểm tra so với camera laptop, đường hầm SSH và suy luận Radxa chưa được kiểm chứng đến khi có log thực tế.
