# Runtime camera và video

## Hợp đồng

Runtime điều phối lấy frame, Vision, classifier, Monitor, cảnh báo và nhật ký.
Chọn source bằng camera index hoặc `/dev/videoX`; video dùng timestamp nguồn, camera dùng monotonic.
Camera giữ frame mới nhất; video xử lý tuần tự. Frame cũ/gap/chất lượng thấp không được cộng thành
chuỗi mắt nhắm hợp lệ. Cleanup phải đóng capture/model/serial và yêu cầu tắt còi.

## Ranh giới thay đổi

- `run` hoạt động độc lập; `serve` thêm observer/preview mà không tự tính lại quyết định.
- API/network chậm không được chặn xác nhận theo thời gian hoặc heartbeat ESP32.
- YAML chọn manifest; đường dẫn YAML tương đối theo file, CLI tương đối theo working directory.
- Một camera/serial chỉ có một runtime sở hữu. Client web/iPhone là bên theo dõi.

## Camera laptop qua SSH

Nguồn camera+http://127.0.0.1:8766 là live, dùng HTTP JPEG localhost qua SSH -R.
tools/stream_camera.py phát ảnh laptop; network_capture.py nhận queue một frame, kiểm sequence/session và tuổi≤0.25s.
Frame.acquired_at trừ tuổi bảo thủ gồm age server+request RTT/decode; Monitor cộng processing như camera local.
Mất mạng/ảnh cũ không phát lại frame; runtime giữ UNKNOWN/tắt cảnh báo. Phiên phát đổi session yêu cầu chạy lại serve.
Không thay model/threshold. Chỉ mở localhost; chặn proxy/redirect và không chấp nhận URL có credential.
[Lệnh chạy hai cửa sổ CMD](../guides/CAMERA_LAPTOP_RADXA.md). CLI/tool và test_stream_camera.py đọc riêng khi sửa công cụ phát để giữ pack≤12 file.

## Đọc thêm khi cần

- [Tổng hợp các cách chạy](../../HUONG_DAN_CHAY_CHUONG_TRINH.md): PC/video, profile pose/sáu clip, web/app, ESP-IDF/serial và Radxa; cập nhật 07/11/2026.
- [Hướng dẫn chạy đầy đủ](../guides/README_DRIVER_MONITOR.md).
- [Vision](vision.md), [quyết định](monitoring.md), [cảnh báo ESP32](esp32-alerts.md).
- [Profile/model](models.md): mặc định serve và profile người dùng chọn có thể khác nhau.

## Kiểm tra

```bash
python -m unittest tests.test_runtime tests.test_evidence tests.test_network_camera tests.test_stream_camera -v
```

Nếu sửa capture, kiểm thêm timestamp video, camera timeout và dừng worker.
Nếu sửa observer, so sánh cùng observation/video giữa run và serve; không báo parity bằng mắt nhìn.
