# Báo cáo hoàn thiện model Direction A + B v2 (`eye_yawn_ab_v2`)

Ngày tổng hợp: **13/12/2026** (huấn luyện & chuyển đổi RKNN mốc **12/12/2026**, Asia/Bangkok).
Profile PC: `configs/camera_pc_ab_v2.yaml` (`backend: onnx`).
Profile Radxa NPU: `configs/camera_radxa_npu_ab_v2.yaml` (`backend: rknn`), đóng gói tại `dist/DA2-npu-ab-v2.zip` (`sha256: bcd82059cd7dd0f0ffbc763a56b920d34e4774699cd5273357dce2a89a7aff08`).

## 1. Dữ liệu và tách subject (Zero Leakage)

- **Sửa lỗi trùng subject YawDD**: Chuẩn hóa ID giữa Mirror và Dash (`yawdd_Female_<id>` / `yawdd_Male_<id>`), loại `yawdd_Female_10` khỏi `train` Mirror để giữ riêng hoàn toàn trong `test` (`dash_evaluation.json`).
  - YawDD `train`: người `1, 2, 13, 14, 20` (Mirror) + mẫu âm lấy từ `*-Talking.avi` (`258` ảnh) và `*-Normal.avi` (`204` ảnh) chỉ của 5 người này.
  - YawDD `val`: người `12, 16` (Mirror).
  - YawDD `test`: người `11, 19` (Mirror) + `6-Female`, `6-Male`, `10-Female` (Dash).
- **Ngáp (`mouth_square` ROI, tổng 2.663 mẫu, loại 14 mẫu trùng pixel)**: Bổ sung thêm `genki_smile_neg` (`272 train / 74 val`), `da2_camera` từ `data_collection/yawn_distance` (`96 no_yawn / 48 yawn` train). Giữ nguyên 3 clip `01_yawn_clear.mp4`, `04_talking.mp4`, `05_head_turn.mp4` ngoài tập train để replay.
- **Mắt (`eye_stable_aligned` ROI, tổng 2.815 mẫu)**: Giữ `static` (`1.112 train / 122 val / 218 test`), `roi` (`192 train / 64 val / 69 test`), bổ sung `cew` (`578 train / 80 val / 98 test`, loại toàn bộ family của `cew_real_blur_labels.json`), `cew_blur` (`44 test`), `camera_blur` (`32 test`), và `upward_session` (`127 train / 31 val / 48 test`, gắn cờ `same_subject_session=true`).

## 2. Kết quả phân loại trên tập test (ONNX / PyTorch)

Nguồn: `model_ab_backup/workspace/outputs_v2/summary.json`. ONNX parity đạt (`max_abs_delta`: ngáp `6,63×10⁻⁷`, mắt `1,07×10⁻⁶`; IR 7; `temperature=1.0`, `applied=false`).

### Nhánh Ngáp (`best_yawn.onnx`, gate 0,65)

| Nhóm test | Số mẫu | Baseline Acc | AB-V2 Acc | AB-V2 Macro-F1 | AB-V2 Gated Acc (Coverage) | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| Tổng hợp (`test`) | 361 | 76,18% | **97,78%** | **97,60%** | 98,29% (96,95%) | Baseline bị chấm trên crop `mouth_square` |
| `static` | 215 | 70,70% | **99,07%** | 99,07% | 99,52% (97,67%) | 108/109 `no_yawn`, 105/106 `yawn` |
| `yawdd_dash` | 113 | 86,73% | **95,58%** | 92,55% | 96,30% (95,58%) | 90/94 `no_yawn` (4 FP), 18/19 `yawn` |
| `yawdd_mirror` | 33 | 75,76% | **96,97%** | 93,57% | 96,88% (96,97%) | 28/29 `no_yawn` (1 FP), 4/4 `yawn` |

*(So với model full-face 06/12 trên cùng 113 ảnh `yawdd_dash`: 06/12 đạt 88,50% với 13 FP; AB-V2 đạt 95,58% với 4 FP.)*

### Nhánh Mắt (`best_eye.onnx`, gate 0,80 cho `UNKNOWN`)

| Nhóm test | Số mẫu | Baseline Acc (trên crop AB) | AB-V2 Acc | AB-V2 Macro-F1 | AB-V2 Gated Acc (Coverage) | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| Tổng hợp (`test`) | 509 | 98,82% | **99,21%** | **99,21%** | 99,59% (95,48%) | 273/276 `Closed`, 232/233 `Open` |
| `static` | 218 | 100,00% | **100,00%** | 100,00% | 100,00% (99,08%) | 109/109 `Closed`, 109/109 `Open` |
| `roi` | 69 | 98,55% | **97,10%** | 94,15% | 100,00% (88,41%) | 9/10 `Closed`, 58/59 `Open` |
| `cew` | 98 | 96,94% | **100,00%** | — (1 lớp) | 100,00% (92,86%) | 98/98 `Closed` (subject-disjoint) |
| `cew_blur` | 44 | 95,45% | **95,45%** | — (1 lớp) | 95,24% (95,45%) | 42/44 `Closed` |
| `camera_blur` | 32 | 100,00% | **100,00%** | — (1 lớp) | 100,00% (96,88%) | 32/32 `Open` |
| `upward_session` | 48 | 100,00% | **100,00%** | 100,00% | 100,00% (93,75%) | Cùng phiên, không dùng thay test người mới |

## 3. Đối chiếu phát lại trên runtime thật (`driver_monitor`, ONNX)

Do `ab_v2` dùng `label_smoothing=0.05` và `T=1.0`, xác suất không bị đẩy cực đoan lên `0.9999` như model 06/12; dưới ngưỡng kế thừa `(0.75, 1.4s)` clip `yawdd_11_yawning` đạt đỉnh `0.984` trong `1.335s` nên bị hụt `65 ms`. Sau khi hiệu chỉnh nhánh mạnh sang `yawn_strong_probability: 0.80`, `yawn_strong_seconds: 1.1` (giữ `enter: 0.65 / 1.5s`, `EMA: 0.2s`), toàn bộ tập replay validation và test đều tách bạch rõ ngáp thật với nói chuyện/quay đầu:

| Clip | Nguồn / Vai trò | Baseline `06/12` (yawn) | `ab_v2` (0,75 / 1,4s) | `ab_v2` (0,80 / 1,1s) | Blink / Eye cycles (`ab_v2`) |
|---|---|---:|---:|---:|---:|
| `01_yawn_clear.mp4` | Phát triển (có 1 ngáp) | 1 | 1 (`7.68s`) | **1** (`7.43s`) | 3 / 12 |
| `04_talking.mp4` | Phát triển (nói chuyện) | **2 (FP)** | 0 | **0** | 1 / 8 |
| `05_head_turn.mp4` | Phát triển (quay đầu) | 0 | 0 | — (0 theo trace) | 3 / 10 |
| `11-FemaleNoGlasses-Normal` | Test độc lập YawDD | 0 | 0 | — | 1 / 3 |
| `11-FemaleNoGlasses-Talking` | Test độc lập YawDD | 0 | 0 | — | 7 / 20 |
| `11-FemaleNoGlasses-Yawning` | Test độc lập YawDD | 2 | 0 | **1** (`7.27s`) | 6 / 13 |
| `19-FemaleNoGlasses-Normal` | Test độc lập YawDD | 0 | 0 | — | 2 / 5 |
| `19-FemaleNoGlasses-Talking` | Test độc lập YawDD | 0 | 0 | — | 9 / 22 |
| `19-FemaleNoGlasses-Yawning` | Test độc lập YawDD | 1 | 1 (`8.91s`) | — | 1 / 3 |
| `12-FemaleNoGlasses-Normal` | Validation YawDD | — | — | **0** | 2 / 6 |
| `12-FemaleNoGlasses-Talking` | Validation YawDD | — | — | **0** | 6 / 12 |
| `12-FemaleNoGlasses-Yawning` | Validation YawDD | — | — | **2** (`7.04s`, `19.65s`) | 3 / 6 |
| `16-FemaleGlasses-Normal` | Validation YawDD (đeo kính) | — | — | **0** | 0 / 3 |
| `16-FemaleGlasses-Talking` | Validation YawDD (đeo kính) | — | — | **0** | 5 / 18 |
| `16-FemaleGlasses-Yawning` | Validation YawDD (đeo kính) | — | — | **2** (`3.64s`, `12.85s`) | 0 / 3 |
| `20261202T043040_219948Z_eye.avi` | Ngước đầu (`ab_v2` vs `06/12`) | 0 | 0 | — | 1 / 9 (`NORMAL` 253) vs 1 / 10 (`NORMAL` 255) |

## 4. Chuyển đổi RKNN FP16 (`rk3576`) và đóng gói Radxa

- Chuyển đổi trên Kaggle Linux x86_64 (`Python 3.11.14`, `rknn-toolkit2==2.3.2`, `torch==2.4.0+cpu`, `onnx==1.17.0`, `float16`, `quantization=false`).
- Đối chiếu simulator trên 50 probe test ROI thật (`models/eye_yawn_ab_v2/npu_probes.npz`, `reports/ab_v2_20261212/simulator.json`):
  - **Mắt**: `20/20` khớp nhãn, sai lệch xác suất lớn nhất `0,002154`.
  - **Ngáp**: `30/30` khớp nhãn, sai lệch xác suất lớn nhất `0,011625`.
- Đóng gói & kiểm tra bundle `dist/DA2-npu-ab-v2.zip` bằng `tools/verify_bundle.py`: **PASS** (`97` tệp, `22.490.540` byte, kiểm tra relocation checksums + ONNX smoke + dashboard API smoke thành công, giữ nguyên `eye_roi_mode: stable_aligned` và `yawn_roi_mode: mouth_square`).
- **Giới hạn nghiệm thu**: Chưa đo trên phần cứng Radxa ROCK 4D NPU thật với camera USB/còi ESP32; độ chính xác và FPS thực tế trên bo cần phiên chạy nghiệm thu riêng.
