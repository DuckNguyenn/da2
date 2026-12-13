# Chuyển đổi RKNN FP16 (`rk3576`) cho `eye_yawn_ab_v2_glasses`

- Ngày tạo: **13/12/2026**
- Công cụ: `rknn-toolkit2==2.3.2` (`Python 3.11.14`, Linux `x86_64`, `float16`, `quantization=false`, target `rk3576`).
- Kiểm tra simulator trên 60 mẫu ROI thật (`models/eye_yawn_ab_v2_glasses/npu_probes.npz`):
  - **Mắt (`best_eye.rknn`)**: `30/30` khớp nhãn (gồm `10` mẫu đeo kính `fl3d_glasses`, `10` `static`, `5` `upward_session`, `5` `roi`), sai lệch xác suất lớn nhất `0.004458` (`<= 0.02`).
  - **Ngáp (`best_yawn.rknn`)**: `30/30` khớp nhãn, sai lệch xác suất lớn nhất `0.011625` (`<= 0.02`).
- Trạng thái nghiệm thu: **Đã qua parity simulator**, chưa kiểm thử phần cứng thực tế trên Radxa ROCK 4D + camera USB + ESP32.
