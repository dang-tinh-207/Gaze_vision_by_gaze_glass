# Đo gaze JEO bằng GlassesValidator

Chạy từ root repo với Python 3.12 64-bit. CPU, không cần CUDA. Dùng môi trường riêng vì [GlassesValidator](https://github.com/dcnieho/glassesValidator) và [glassesTools](https://github.com/dcnieho/glassesTools) dùng OpenCV headless. Đã thử trên Linux.

**Linux**

```bash
python3.12 -m venv gaze_validation/.venv-cpu
source gaze_validation/.venv-cpu/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv gaze_validation/.venv-cpu
.\gaze_validation\.venv-cpu\Scripts\Activate.ps1
```

**Cả hai hệ điều hành**

```bash
python -m pip install -r gaze_validation/requirements.txt
python -m gaze_validation poster
```

## Chuẩn bị

1. Dùng calibration JEO đang có. Kiểm tra index, backend, flip mắt và độ phân giải trong `config.yaml`. Trên Linux dùng bản cấu hình riêng với backend `any` và index V4L2 tương ứng. Truyền `--pipeline đường_dẫn_yaml` khi check, record hoặc run. Đường dẫn trong pipeline tính từ root repo.
2. Nếu cần hiệu chuẩn lại, dùng môi trường GUI của repo gốc. Sao chép YAML pipeline vào `gaze_validation/outputs/camera.yaml`, đặt `paths.calib_dir` thành thư mục mới như `gaze_validation/outputs/calib_01`. Chép intrinsics phù hợp vào đó hoặc chạy `python -m src.calib_intrinsics --config gaze_validation/outputs/camera.yaml` với bàn cờ. Sau đó chạy `python -m src.calib_gaze --config gaze_validation/outputs/camera.yaml` và dùng cùng YAML khi thu. Đổi intrinsics phải hiệu chuẩn lại JEO. Ưu tiên intrinsics đo thực tế, tránh dùng `nominal` cho kết luận định lượng.
3. Mở `gaze_validation/outputs/poster.pdf` tĩnh, hiện đủ marker và viền trắng. Giữ nguyên tỷ lệ và zoom. Đo bằng thước **từ mép đen ngoài cùng bên trái đến mép đen ngoài cùng bên phải của hàng marker trên cùng**, đơn vị mm. Không tính lề trang. Đặt `poster.grid_width_mm` trong `gaze_validation/config/default.yaml` hoặc dùng `--width-mm`. Có thể đo chiều cao tương tự theo cột ngoài cùng để kiểm tra tỷ lệ (dung sai 2%). Cả lưới, marker, vị trí và đường kính target được scale đồng nhất.
4. Đặt `poster.mode` là `monitor` hoặc `print`, ghi khoảng cách thực, mã người đo, ánh sáng và tư thế vào cấu hình. Khoảng cách khai báo không thay thế pose. Dùng `--config đường_dẫn_yaml` nếu dùng bản sao cấu hình thí nghiệm.

## Thu và phân tích

```bash
python -m gaze_validation check
python -m gaze_validation run
# Hoặc thu trước rồi phân tích nhiều lần
python -m gaze_validation record
python -m gaze_validation analyze --session gaze_validation/outputs/SESSION_ID
```

Để terminal có focus trên màn hình khác hoặc bên cạnh poster, nên có người hỗ trợ bấm phím. Check kiểm tra camera và số marker đúng ID trên nhiều frame. Không đủ tối thiểu ở mọi frame sẽ chặn thu. Enter bắt đầu, Enter kết thúc vòng. Nhìn 9 điểm lần lượt từ trái sang phải, trên xuống dưới, khoảng 1–2 giây mỗi điểm. Giữ đầu tương đối yên, giữ nguyên kính và calibration trong 10 vòng. Gõ `q` rồi Enter giữa các vòng để lưu sớm. Video có cả khoảng nghỉ. Chỉ vòng đã đóng được tính. Eye video mặc định tắt.

## Đọc kết quả

- Mỗi session có `raw/`, `metadata/` và manifest SHA-256. Scene MP4 H.264 có nén, không overlay, giữ kích thước và timestamp biến thiên. JEO dùng detector, ngưỡng confidence và mapper gốc, chiếu tia bằng `SceneCamera.project` ra pixel raw gốc trên trái. Không làm mượt hay nội suy gaze gốc.
- Clock `perf_counter` sau khi đọc frame, tính giây từ đầu vòng 1. Ghép pupil gần nhất với `t_scene − scene_latency_offset_s`. Generic dùng ms từ scene đầu đã bù trễ, frame từ 0. `max_scene_dt_s` chỉ chặn chiếu mẫu quá xa. Đây là thời gian nhận ảnh, chưa đảm bảo đồng bộ phơi sáng.
- Mỗi lần analyze ghi `runs/<id>/report.md`, `figures/`, `glassesvalidator/` và `analysis/`. Khi chạy lại với `--config`, chỉ khối `analysis` được thay. Không sửa raw, metadata hoặc calibration. Bật biến môi trường `GV_DEBUG=1` để xem traceback.
- Đọc `summary.json`, `per_round_metrics.csv`, `per_target_metrics.csv`. `data_loss` tính mẫu gaze invalid, `mapping_loss` gồm cả lệch thời gian và thiếu pose. Mẫu số là số mẫu đã thu trong vòng, gồm chuyển điểm. Theo target chỉ tính trong fixation đã ghép. Xem riêng mất frame, FPS và frame trùng ở `metadata/acquisition.json`.
- `fixation_errors.csv` có cả target trống. Sai số mm bằng trung vị các mẫu chiếu được trừ target, gốc tại điểm 5, X sang phải, Y xuống dưới. `n_mm` đếm fixation hợp lệ. RMS jitter chỉ dùng cặp mẫu hợp lệ liên tiếp cùng fixation. Góc lấy từ GV `pose_vidpos_ray` tại tâm camera, dùng biên thời gian của GV. Phần mm dùng chỉ số đầu/cuối I2MC để tránh lấy thêm mẫu ở biên.
- I2MC có thể nội suy nội bộ khi phân loại. GV ghép theo khoảng cách, mặc định tắt global shift, giới hạn nửa khoảng cách tới điểm gần nhất và bỏ qua fixation dưới 100 ms khi ghép. Sai số lớn có thể bị bỏ qua hoặc ghép nhầm. Xem `all_fixations.csv`, `order_violation`, tỷ lệ ghép và ảnh assignment trước khi kết luận.
- `gaussian_parameters.json` fit một vector mỗi fixation ở vòng 1–7. `bias_correction_results.json` so sánh trên cùng các fixation vòng 8–10. Cải thiện âm là xấu đi. Xem Q–Q, Mahalanobis, độ phủ và phân vị thực nghiệm. Thiếu test hoặc covariance suy biến sẽ để trống phép tính tương ứng. Correction chỉ chạy offline.

Thu session mới nếu kính xê dịch, đổi calibration, đổi zoom, nhập sai kích thước, mất nhiều marker/frame hoặc nhìn sai thứ tự. Giữ lại và báo cáo vòng lỗi, nhất là khi mất gaze lúc nhìn xuống.

## Test

```bash
python -m unittest discover -s gaze_validation/tests -t . -v
```

Đặt `GV_REPLAY=1` để thử phát lại với calibration cục bộ 1280×720 và mắt 320×240. Đặt `GV_EXAMPLE` trỏ tới thư mục [Pupil Invisible chính thức](https://github.com/dcnieho/glassesValidator/tree/c178bc69e14af9568957cf670c0c32f69832d3e6/example_data/Pupil%20Invisible) để chạy thêm kiểm thử tích hợp. Các test này không đo độ chính xác kính của bạn.
