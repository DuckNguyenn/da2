# Chạy NPU trên Radxa ROCK 4D · RK3576 (AB-V2)

Gói `DA2-npu-ab-v2.zip` dùng hai classifier RKNN FP16 (`Toolkit2/Lite2 2.3.2`) kết hợp ROI ổn định Direction B:
- `eye_roi_mode: stable_aligned` (sàn tỉ lệ theo chiều cao mặt và xoay phẳng theo trục hai mắt)
- `yawn_roi_mode: mouth_square` (ROI miệng vuông dịch nhẹ xuống cằm, giữ toàn vẹn miệng khi `CenterCrop 224×224`)
- Ngưỡng ngáp mạnh hiệu chỉnh cho đầu ra `label_smoothing=0.05`: `yawn_strong_probability: 0.80`, `yawn_strong_seconds: 1.1`.

YuNet phát hiện mặt trên CPU; mắt và ngáp chạy trên NPU RK3576 qua RKNN Lite2.

## Đối chiếu simulator trước khi chuyển bo

| Kiểm tra | Mắt | Ngáp |
|---|---:|---:|
| Số mẫu simulator/ONNX có nhãn dự đoán khớp | 20/20 | 30/30 |
| Sai lệch xác suất lớn nhất | 0,002154 | 0,011625 |

Simulator chỉ kiểm tra tương đương đồ thị giữa ONNX và RKNN trên 50 probe test; chưa chạy blob mới trên NPU phần cứng thật.

## Cài đặt và kiểm tra trên Radxa

```bash
cd /root/DA2
unzip -tq DA2-npu-ab-v2.zip && unzip -oq DA2-npu-ab-v2.zip
bash scripts/setup_radxa.sh rknn
.venv/bin/python tools/check_rknn_board.py --config configs/driver_monitor.yaml
```

## Chạy camera trực tiếp hoặc cầu nối camera laptop

```bash
v4l2-ctl --list-devices
.venv/bin/python -m driver_monitor serve --config configs/driver_monitor.yaml --source /dev/video0 --backend rknn --host <IP_RADXA> --port 8765
```
