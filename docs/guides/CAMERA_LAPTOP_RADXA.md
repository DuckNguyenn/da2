# Camera laptop → Radxa chạy NPU

Laptop lấy ảnh và nén JPEG trong RAM. Ảnh đi qua đường hầm SSH/Tailscale tới Radxa.
YuNet vẫn chạy CPU trên Radxa; hai model mắt/ngáp chạy NPU. Web lấy kết quả từ Radxa.
Không ghi ảnh/video. Công cụ mặc định chỉ lắng nghe trên localhost.

## Điều kiện

- Laptop và Radxa đã kết nối Tailscale, SSH tới root@100.68.219.111 đang dùng được.
- Radxa đã qua Inference smoke passed với backend rknn, như log ngày 10/12.
- Dừng phiên serve cũ bằng Ctrl+C trước khi cập nhật mã hoặc chạy phiên mới.
- Đóng app khác đang dùng cùng camera laptop. Camera 0 đã đọc được 640×480 trong kiểm tra laptop ngày 10/12.

## 1. CMD laptop, cửa sổ A: phát camera

~~~cmd
cd /d "C:\Users\P1 Gen 5\Downloads\DA2"
.\.venv\Scripts\python.exe tools\stream_camera.py --source 0
~~~

Cửa sổ camera laptop hiện ảnh gốc; phần nhận diện xem trên web Radxa.
Giữ cửa sổ này chạy. Q/Esc trong cửa sổ camera hoặc Ctrl+C trong CMD sẽ dừng phát.

Nếu chọn sai camera, dừng tool rồi kiểm tra:

~~~cmd
.\.venv\Scripts\python.exe tools\probe_camera.py --indexes 0 1 2 3
~~~

Chạy lại stream_camera.py với index có opened=true và frame không null.

## 2. CMD laptop, cửa sổ B: chép hot update và mở đường hầm

~~~cmd
scp "C:\Users\P1 Gen 5\Downloads\DA2\dist\DA2-camera-laptop-20261210.zip" root@100.68.219.111:/root/DA2/
ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -R 127.0.0.1:8766:127.0.0.1:8766 root@100.68.219.111
~~~

Sau khi nhập mật khẩu, cửa sổ B chuyển sang terminal Radxa và đồng thời giữ đường hầm camera.
Không dùng dòng lệnh Windows bên trong terminal Radxa.

## 3. Trong SSH Radxa của cửa sổ B: cập nhật và kiểm tra hình

~~~bash
cd /root/DA2
unzip -oq DA2-camera-laptop-20261210.zip
sha256sum -c CAMERA_BRIDGE_SHA256SUMS
curl -fsS http://127.0.0.1:8766/health
~~~

Gói chỉ cập nhật mã camera/runtime và hướng dẫn, không chứa model, YAML hay firmware.
Mọi checksum phải OK; health cần có ready=true khi laptop đang đọc ảnh.

## 4. Cũng trong SSH Radxa: chạy NPU và web

~~~bash
.venv/bin/python -m driver_monitor serve --config configs/driver_monitor.yaml --source camera+http://127.0.0.1:8766 --backend rknn --host 100.68.219.111 --port 8765
~~~

Trên thiết bị có Tailscale, mở http://100.68.219.111:8765 và nhập mã kết nối in trong terminal.
Giữ cả hai cửa sổ CMD laptop chạy. ESP32 vẫn cần nối Radxa và chọn đúng serial nếu muốn bật còi.

## Hành vi khi mạng chậm hoặc mất hình

- Mặc định yêu cầu 640×480, phát tối đa 20 FPS, chất lượng JPEG 85; thực tế phụ thuộc camera và mạng.
- Ảnh trùng hoặc tuổi bảo thủ vượt 0,25 giây bị bỏ. Tuổi tính từ lúc OpenCV lấy ảnh và bao gồm nén, chờ request, truyền, decode; Monitor cộng thêm thời gian xử lý.
- Queue chỉ giữ ảnh mới nhất. Mất hình tạo quan sát UNKNOWN và không kéo dài chuỗi mắt nhắm/ngáp.
- Nếu khởi động lại công cụ phát trên laptop, dừng rồi chạy lại serve trên Radxa để bắt đầu phiên mới.
- Không tăng ngưỡng tuổi ảnh chỉ để biến dữ liệu trễ thành quan sát hợp lệ; cần đo mạng/FPS trước.
- JPEG và đường truyền có thể ảnh hưởng chi tiết mắt và số chớp mắt quan sát được; cần đánh giá riêng trên phiên Radxa.

Nếu health không truy cập được: kiểm tra cửa sổ A còn chạy và SSH được mở với -R như trên.
Nếu báo remote port forwarding failed: đóng phiên SSH cũ đang giữ cổng 8766 rồi mở lại; không tắt ngẫu nhiên process khác.
Nếu chỉ cần chạy trực tiếp camera USB trên Radxa, dùng lại source /dev/videoX từ v4l2-ctl.

## Bằng chứng và giới hạn

255 bài kiểm thử Python đạt, gồm HTTP tổng hợp, metadata/ảnh cũ và Monitor khi mất luồng. Camera laptop 0 đã truyền được 20 frame 640×480 qua bộ nhận localhost, không lưu ảnh.
Kết quả này chưa chứng minh đường hầm SSH, camera từ laptop tới NPU Radxa hoặc độ chính xác/FPS trên bo.
Sau khi người dùng chạy cần giữ summary/CSV phiên Radxa để đánh giá riêng.

Nguồn SSH reverse forwarding: https://man.openbsd.org/ssh#R
