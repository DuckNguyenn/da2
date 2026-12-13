# Thư mục dự phòng Hướng A + B (`model_ab_backup/`)

Thư mục này chạy **hoàn toàn độc lập** với `driver_monitor/`, `configs/`, `models/` và không sửa code gốc của đồ án.

## Thay đổi kỹ thuật chính
- **Hướng B (`roi.py`)**:
  - Ngáp mặc định dùng `mouth_square_crop`: neo theo khóe miệng và chiều cao mặt YuNet, dịch nhẹ xuống cằm để `CenterCrop 224×224` không xén hàm dưới và tăng độ phân giải vùng miệng khi ngồi xa. (Tùy chọn `face_square_crop` nếu muốn giữ toàn mặt vuông).
  - Mắt dùng `eye_stable_crops`: sàn tỉ lệ `scale = max(inter_ocular, 0.40 * face_h)` chống co hộp khi quay đầu nghiêng + xoay phẳng theo trục hai mắt (`align_roll=True`).
- **Hướng A (`augment.py`, `train_gpu.py`)**:
  - Mở khóa từ tầng `unfreeze_from=6` (`C2f[6]`, `Conv[7]`, `C2f[8]`, `Classify[9]`), giữ BatchNorm của các tầng bị khóa ở chế độ `eval`.
  - Differential LR (`backbone_lr=5e-5`, `head_lr=5e-4`), Cosine LR + warmup, `label_smoothing=0.05`, sampler cân bằng lớp/domain.
  - Augmentation chuyên trị lỗi thực tế: co ngang giả lập quay đầu (`eye`), dịch tâm/xoay/blur/downsample khoảng cách xa.
  - Hiệu chuẩn nhiệt độ (`Temperature Scaling`) trên validation và gộp trực tiếp vào lớp `Linear` cuối trước khi xuất ONNX.
- **Bảo vệ dữ liệu (`prepare_data.py`)**:
  - Map nhãn theo **tên lớp** (`Closed`/`Open`, `no_yawn`/`yawn`), tránh lỗi lệch chỉ số `[Open, Closed]` ở `eye_dataset`.
  - Kiểm tra **tách theo người (`subject_id`)** và loại bỏ trùng pixel xuyên `train`/`val`/`test` (`test > val > train`).

## 1. Chuẩn bị dữ liệu & đóng gói Kaggle trên laptop Windows

```powershell
# Chuẩn bị dataset Ngáp (ROI mouth_square) + tạo zip upload Kaggle
.\.venv\Scripts\python.exe -X utf8 model_ab_backup/prepare_data.py --task yawn --roi-mode mouth_square --output model_ab_backup/workspace/datasets/yawn --build-kaggle-bundle model_ab_backup/workspace/bundles/da2_ab_yawn_kaggle.zip

# Chuẩn bị dataset Mắt (ROI ổn định góc nghiêng) + tạo zip upload Kaggle
.\.venv\Scripts\python.exe -X utf8 model_ab_backup/prepare_data.py --task eye --output model_ab_backup/workspace/datasets/eye --build-kaggle-bundle model_ab_backup/workspace/bundles/da2_ab_eye_kaggle.zip
```

*(Tùy chọn: thêm `--extra-talking-clip .cache/video-review-20261106/clips/04_talking.mp4` nếu muốn đưa clip nói chuyện vào `train`, nhưng nên giữ tách ngoài nếu dùng làm clip đối chiếu).*

## 2. Huấn luyện trên Kaggle/Colab GPU

Giải nén file `.zip` trên Kaggle (bật GPU T4/P100) rồi chạy:

```bash
# Ngáp (mở khóa tầng 6..9)
python model_ab_backup/train_gpu.py --dataset dataset --checkpoint checkpoints/best_yawn.pt --output output_yawn --task yawn --unfreeze-from 6 --epochs 35

# Mắt (mở khóa tầng 6..9)
python model_ab_backup/train_gpu.py --dataset dataset --checkpoint checkpoints/eye.pt --output output_eye --task eye --unfreeze-from 6 --epochs 35
```

Tải về `best_yawn.onnx`, `best_eye.onnx`, `training_report.json` và `manifest.json`.

## 3. Chạy thử & đối chiếu trên video thực tế (laptop)

```powershell
.\.venv\Scripts\python.exe -X utf8 model_ab_backup/infer_demo.py --source .cache/video-review-20261106/clips/04_talking.mp4 --yawn-onnx <duong_dan_best_yawn.onnx> --eye-onnx <duong_dan_best_eye.onnx> --yawn-roi-mode mouth_square
```

## 4. Chuyển RKNN FP16 cho Radxa ROCK 4D / RK3576 (trên Linux x86_64 / Kaggle)

```bash
python model_ab_backup/convert_rknn.py --onnx output_yawn/best_yawn.onnx --output output_yawn/best_yawn.rknn --probe-dir dataset/crops/val
python model_ab_backup/convert_rknn.py --onnx output_eye/best_eye.onnx --output output_eye/best_eye.rknn --probe-dir dataset/crops/val
```

## 5. Kiểm tra unit test & CPU smoke (không phải đo accuracy)

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s model_ab_backup/tests -v
```
