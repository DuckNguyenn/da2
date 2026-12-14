# Checkpoint bàn giao — 2026-12-13, Asia/Bangkok

## Hiện tại

- **RKNN FP16 cho NPU & đóng gói Radxa (14/12)**: Đã convert `models/eye_yawn_ab_v2_night/` sang RK3576 RKNN `FP16` (`rknn-toolkit2==2.3.2`, `float16`, `quantization=none`; simulator parity `30/30` mắt `max_err=0,002504` và `30/30` ngáp `max_err=0,009345` ở `reports/ab_v2_night_20261214/`). Thêm profile `configs/camera_radxa_npu_ab_v2_full.yaml`, hỗ trợ `auto_night` trong `tools/build_radxa_bundle.py` và `tools/verify_bundle.py`. Đóng gói & kiểm tra `dist/DA2-npu-ab-v2-glasses.zip` (23,06 MB) và `dist/DA2-npu-ab-v2-full-20261214.zip` (43,21 MB; `relocation_checksums_passed: true`, `source_configuration_preserved: true`). Chưa thử phần cứng Radxa ROCK 4D + camera + ESP32 thật.
- **Khử nghiêng đầu YuNet & ROI miệng (14/12)**: Bổ sung dò xoay YuNet thích nghi `(-45, -30, 0, +30, +45)` trong `driver_monitor/vision.py` và xoay khử roll `±55°` cho cả `eye_stable_crops` và `mouth_square_crop` trong `driver_monitor/roi_ab.py` (kèm 3 unit test mới ở `tests/test_roi_ab.py`). Toàn bộ `278` unit test đạt; replay `WIN_20261214_15_09_24_Pro.mp4` (`3.082` frame, `configs/camera_pc_ab_v2_behavior.yaml`): `no_face` `197→0`, `usable` `3.082/3.082`, `UNKNOWN` `60,6%→34,5%`, `NORMAL` `14,8%→29,0%`, `blink_total` `0→17`, ngáp đúng `4/4` (`14,66s`, `40,59s`, `54,06s`, `69,49s`) với `0` ngáp giả (`11,61 FPS`, `18` lần chuyển góc). Clip chuẩn `01_yawn_clear` (`1` ngáp, `3` blink), `04_talking` (`0` ngáp), `05_head_turn` (`0` ngáp) giữ ổn định. Chưa đo trên Radxa/webcam/ESP32 thật.
- **Tích hợp hành vi nâng cao (14/12)**: Đã tích hợp opt-in Phương án A (`behavior_analysis` ở `driver_monitor/{head_pose.py,gaze_fixation.py,behavior_state.py}`, chia sẻ YuNet + `EyeEvents` không nạp trùng model; hỗ trợ `sequence_model` GRU ONNX), profile `configs/camera_pc_ab_v2_behavior.yaml`, hiển thị `Fixation Risk` & nhãn 4 trạng thái trên overlay và `frontend/web/src/BehaviorPanel.tsx` (ẩn Yaw/Pitch/Roll theo yêu cầu). Chưa test webcam/ESP32 thật.
- **Báo cáo DOCX hoàn chỉnh (14/12)**: `BaocaoDA/DA2_Bao_cao_hoan_chinh_20261214.docx` (`52` trang, `23` hình gồm schematic/PCB V4 `55,5×65,8 mm` từ KiCad 10 + 2 hình ma trận nhầm lẫn Ch.5, `qa_docx.py` `20/20 PASS`), ảnh `report_assets/report_v2_20261213/`. Không xuất PDF.
- **Auto-Night PC (13/12)**: Chuyển ngày/đêm cho PC (`auto_night` opt-in ở `driver_monitor/lighting.py` + 3 nút `Tự động/Sáng/Tối` trên web dashboard, nhánh sáng `eye_yawn_ab_v2_glasses/`, nhánh phụ tối+mờ đục `eye_yawn_ab_v2_night/` benchmark `haze_veil` mắt `87,29%`/ngáp `95,88%`, `dark_iso` `85,20%`/`88,75%`). Profile `configs/camera_pc_ab_v2_auto_night.yaml`. Chưa test webcam/ESP32 thật; chưa convert RKNN.
- **AB-V2 Glasses (13/12)**: Mắt fine-tune kính FL3D (`eye_yawn_ab_v2_glasses/`, `fl3d_glasses` test `79,06%→91,56%`), RK3576 RKNN FP16 (`30/30` mắt + `30/30` ngáp PASS, `reports/ab_v2_glasses_20261213/simulator.json`), `dist/DA2-npu-ab-v2-glasses.zip` (`verify_bundle` PASS). Chưa test bo/camera/ESP32 thật.
- **AB-V2 (12/12)**: `models/eye_yawn_ab_v2/` (`stable_aligned`, `mouth_square`), `reports/ab_v2_20261212/REPORT.md`, `dist/DA2-npu-ab-v2.zip` (`verify_bundle` PASS).

- NPU cũ: reports/npu_20261207/SCMI_FIX_20261210.md (NPU OK; camera lỗi). KiCad: esp32_buzzer_idf/kicad/devkitc_v4/.

- Chưa chạy: docs/superpowers/plans/2026-12-02-kiem-thu-da2.md.

- Bàn giao 10/12: reports/HANDOFF_RADXA_WEB_ACCURACY_20261210.md; video: reports/evaluation_20261210_211915/REVIEW.md.

- 25/11 [bố cục](docs/REPOSITORY_STRUCTURE.md), [kho cũ](Luu_tru/README.md). 29/11 [README](README.md) trên `main` tại `0764e0e`.
- 30/11: `BaocaoDA/DA2_demo_hinh_4-1_moi.docx` sửa Chương 1–4, giữ Chương 5.
- 13/11: ACK COM5 PASS theo log người dùng; còi/watchdog chưa xác nhận ([esp32-alerts](docs/features/esp32-alerts.md)).
- 07/11: [profile pose](configs/camera_video_pose_candidate.yaml) clip 01: 0→3 blink ([chi tiết](docs/evidence/2026-11-07-eye-motion-candidate.json)).
- Cam laptop: docs/guides/CAMERA_LAPTOP_RADXA.md (chưa thử SSH thật).

## Xuất bản GitHub và ESP-IDF ngày 28/10

- Chỉ loại file chứa `prompt`; giữ báo cáo có ảnh mặt, dataset/cache/token tại máy. [Bằng chứng](docs/evidence/2026-10-28-github-publish.json).
- Chốt nạp ESP32 bằng **ESP-IDF 5.5.4** ([esp32_buzzer_idf](esp32_buzzer_idf/README.md)); GPIO25 → R1 820 Ω → BC337, UART0 TX1/RX3; 7 test lõi C/host PASS, chưa flash/đo còi ([bằng chứng IDF](docs/evidence/2026-10-28-esp-idf.json)).

## Quyết định viết báo cáo phải giữ

- Tên đề tài: **HỆ THỐNG GIÁM SÁT VÀ PHÁT HIỆN SỰ MẤT TẬP TRUNG CỦA TÀI XẾ**.
- Văn phong tự nhiên, ngắn gọn, giọng báo cáo kỹ thuật; dùng skill humanize và documents khi sửa Word.
- Không đưa app mobile vào báo cáo, dù project có app. Không thêm GPS, giọng nói, danh tính hoặc kết quả chưa đo.
- Đề mục đang trống phải giữ trống. Trong bản Chương 2 hiện hành, `2.5.2 Thông số kỹ thuật camera rời` vẫn trống.
- Chương 2 trình bày khái niệm, nguyên lý, cấu trúc, công thức. Lựa chọn thành phần, cấu hình, phân công và luật riêng thuộc Chương 3; thi công ở Chương 4; kết quả ở Chương 5.
- Người dùng đã phản đối đoạn BGR/OpenCV/đầu vào classifier trong cơ sở lý thuyết. Không đưa hướng dẫn lập trình hoặc quy trình triển khai trở lại chương này.
- Dẫn dắt thành chuỗi: điểm ảnh và biểu diễn ảnh → các công đoạn xử lý ảnh → tiền xử lý/nội suy → ROI/chất lượng → khuôn mặt/điểm mốc → CNN/phân loại → thông tin theo thời gian.
- Phân biệt phân đoạn, phân loại và phát hiện. Nội suy là ước lượng giá trị điểm ảnh, không đồng nhất với diễn giải ngữ nghĩa.
- Báo cáo mẫu chỉ để tham khảo cách dẫn dắt, bố cục và hình. Không sao chép thuật toán khác hoặc các lỗi kiến thức của mẫu.
- Giữ lý thuyết, hình và chỉnh sửa thủ công của người dùng trong bản hiện hành; sửa trực tiếp file đó, có backup trước khi sửa.

## File hiện hành và trạng thái đã kiểm tra

| Artifact | Trạng thái |
| --- | --- |
| `BaocaoDA/Chuong2_test.docx` | Dùng bản này làm gốc cho mọi sửa tiếp; đã cập nhật trực tiếp |
| [Chương 1 ngắn gọn](BaocaoDA/CHUONG_1_TONG_QUAN_NGAN_GON.docx) | 3 trang, đủ 1.1–1.7, 3 chú thích nguồn; đã review |
| [Đề mục Chương 2](BaocaoDA/De_cuong/DE_MUC_CHUONG_2_DA_THONG_NHAT.md) | Bố cục theo bản người dùng, gồm chuỗi công đoạn xử lý ảnh |
| [Ranh giới lý thuyết và thiết kế](BaocaoDA/De_cuong/RANH_GIOI_CO_SO_LY_THUYET_VA_THIET_KE.md) | Ghi nội dung dành cho Chương 3–5; chưa chèn vào các chương đó |
| [Báo cáo đầy đủ](reports/BAO_CAO_GIAM_SAT_BUON_NGU_CHINH_SUA.docx) | Bản 77 trang kèm PDF/Markdown; chưa ghép Chương 1–2 review mới |

- Nháp Chương 2–3 cũ ngày 25/10/2026 và ảnh mặt minh họa `Hình 2-2` (`report_assets/chapter2_user_face_20261025/figure_2_2_face_gaussian.jpg`): đã ghép và chuẩn hóa thành `DA2_Bao_cao_hoan_chinh_20261214.docx`; không chạy lại builder cũ; bằng chứng lưu tại [chapter2-test-flow](docs/evidence/2026-10-25-chapter2-test-flow.json), [chapter2-face-illustration](docs/evidence/2026-10-25-chapter2-face-illustration.json), [chapter3-design](docs/evidence/2026-10-25-chapter3-design.json), [chapter3-radxa-diagram](docs/evidence/2026-10-25-chapter3-radxa-diagram.json) và [Đề mục C4](BaocaoDA/De_cuong/DE_MUC_CHUONG_4_DE_XUAT.md).

## Phân biệt thuật toán và những điểm còn cần review

- Runtime chính dùng YuNet tìm mặt và 5 điểm mốc, rồi hai YOLOv8n classification cho mắt/ngáp. Không mô tả YuNet như bộ đưa ra kết luận mất tập trung cuối cùng.
- Đã xác minh code ngày 25/10: [Vision](driver_monitor/vision.py) gọi FaceDetectorYN; Haar cascade chỉ nằm ở bản đối chiếu cũ [camera_classical](camera_classical/camera_classical.py).
- Không đưa Haar-like/AdaBoost vào báo cáo như thuật toán đang vận hành của hệ thống hiện tại.
- Hình ROI 2-3 là ví dụ RoI pooling của Fast R-CNN để giải thích lý thuyết, không phải kiến trúc DA2 đang dùng.
- Hình IoU con bướm được giữ từ bản người dùng; chưa xác định nhà xuất bản gốc. Không gán nguồn giả; nếu hoàn thiện xuất bản cần bổ sung nguồn hoặc thay hình phù hợp.
- Chưa ghép bản review vào báo cáo đầy đủ; chưa sửa Chương 3–5 theo cấu trúc review. Chỉ làm khi người dùng yêu cầu.
- Word có thể đang mở file: lưu/backup và bảo toàn chỉnh sửa mới trước thao tác. Không Quit toàn bộ Word hoặc đóng các tài liệu khác.
- Sửa ảnh bằng Word COM phải bảo đảm thay ảnh cũ, không chèn thêm: Chương 2 có 15 inline images, trong đó 4 là công thức dạng ảnh. Không giả định Undo một lần luôn phục hồi toàn bộ thao tác nhóm.
- PowerShell 5: đọc tiếng Việt bằng `Get-Content -Encoding UTF8`.

## Việc khác đang hoãn hoặc chỉ có bằng chứng lịch sử

- Tailscale Radxa/iPhone đã được người dùng yêu cầu để sau; không tự tiếp tục. Các IP, SSH, process, camera phải kiểm tra lại khi có yêu cầu phần cứng/kết nối.
- Radxa ROCK 4D dùng RK3576; log người dùng gửi trước có ONNX smoke và camera USB enumeration, chưa chứng minh FPS/độ chính xác, NPU hoặc còi ESP32 thực tế. Xem [radxa](docs/features/radxa.md).
- Profile người dùng chọn: `models/yawn_kaggle_near_medium/runtime.yaml`; cấu hình mặc định serve PC là `configs/camera_pc.yaml`, không tự hoán đổi.
- Bộ bo trước đó: `dist/DA2-radxa-onnx.zip`, `/home/radxa/DA2`; model RKNN nền cũ không đại diện cho model PC đã fine-tune hiện chọn.
- Android/iPhone dùng chung Expo app; UI 1.1.0 và APK `dist/android/DriverMonitor.apk` đã có bằng chứng thử tổng hợp trên LDPlayer 9 ngày 15/10. Chưa nghiệm thu điện thoại Android thật hoặc Radxa LAN trong lượt báo cáo. Xem [mobile-ui](docs/features/mobile-ui.md), [android](docs/features/android.md).
- Cảnh báo iPhone hiện có trong foreground; push nền/khóa màn hình và PWA/Web Push mới là hướng đề xuất. Xem [remote-access](docs/features/remote-access.md).
- Auto-glasses mặc định tắt; còn thiếu bằng chứng RGB kính/nhãn được review và nghiệm thu phần cứng. Không bật trên bộ ZIP bo đang dùng. Xem [glasses](docs/features/glasses.md).
- MCP context7/filesystem/playwright đã cài và kiểm tra ngày 20/10; cấu hình global và skill humanize không thuộc code runtime. Xem [codex-mcp](docs/evidence/2026-10-20-codex-mcp.json).

## Lệnh tiếp tục và kiểm tra

```powershell
.\.venv\Scripts\python.exe -X utf8 tools/context_pack.py --feature reporting
git status --short --untracked-files=no
.\.venv\Scripts\python.exe -X utf8 tools/check_repo_docs.py
```

- Lượt xuất bản sửa ignore, liên kết file cục bộ và fixture test; giữ nguyên báo cáo/model/firmware, không mở camera/serial.
- Bàn giao 25/10: guard và 16 test docs/context đạt. [Bằng chứng checkpoint](docs/evidence/2026-10-25-reporting-handoff.json).
- Sau sửa Word: render và kiểm bố cục từng trang.
- Cần sửa công cụ context/docs: chạy thêm `.\.venv\Scripts\python.exe -X utf8 -m unittest tests.test_context_docs -v` theo workflow.
- Khi chạy, kiểm camera/COM/IP hiện tại; firmware IDF mới cần nạp và thử bo. Báo cáo chờ feedback, không tự ghép chương hoặc khôi phục Tailscale.

## Prompt dán vào chat mới

```text
Workspace: C:\Users\P1 Gen 5\Downloads\DA2.
Đọc AGENTS.md, CHECKPOINT.md, CONTEXT-MAP.md rồi đúng feature; giữ context dưới 100k.
Lệnh chạy ở HUONG_DAN_CHAY_CHUONG_TRINH.md; firmware mới ở esp32_buzzer_idf/, đã build, chưa nạp bo.
Báo cáo hiện hành cục bộ: BaocaoDA/Chuong2_test.docx và Chuong3_test.docx; giữ chỉnh sửa/hình người dùng, không ghép chương, không mobile, mục trống giữ trống.
Tailscale vẫn hoãn. Kiểm tra Git trước khi sửa.
```
