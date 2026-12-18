# gaze_events: đĩa nào đang được nhìn

Kính eye-tracking tự chế cho robot đút ăn. Chương trình biết theo thời gian thực người đeo kính đang nhìn đĩa nào trên khay (A, B, C). Nó ghi log dwell/transition để sau này huấn luyện mô hình sở thích món ăn.

- Camera mắt (pupil cam): GC0308, hồng ngoại, chụp cận một mắt.
- Camera cảnh (scene cam): OV3660, góc rộng ~110°, gắn trên kính, nhìn ra khay.
- Code tìm đồng tử và mô hình mắt copy từ JEO ([third_party/jeo](third_party/jeo), license MIT) sang [src/jeo_pupil.py](src/jeo_pupil.py) và [src/jeo_gaze.py](src/jeo_gaze.py). Đầu mỗi file có ghi nguồn và license. **Không sửa gì trong `third_party/`.**

## Trạng thái (2026-12-14)

- Đã có code cho Pha 1–7 và lệnh thực nghiệm `run_test`.
- Có hai cách xác định đĩa, chọn bằng `aoi.mode`. `hybrid` (đang bật): YOLOE + mỗi đĩa một tag, xem [Chế độ hybrid](#chế-độ-hybrid-mỗi-đĩa-một-tag-không-cần-đo-khay). `tray`: tag dán trên khay + vị trí đĩa đo trước.
- Hybrid mặc định dùng YOLOE-26s đã fine-tune ở 640 px. Trên `anh.jpg`, cả bản này và bản gốc đều nhận đủ A, B, C. **Chưa chạy với kính thật, chưa đo trên RTX 4050.**
- Test tự động chạy toàn bộ chuỗi xử lý trên dữ liệu giả lập, kể cả khi đầu chuyển động. Các lệnh `run_test`, `run_live`, `calib_intrinsics --images` và `calib_tray --images` cũng được chạy thử, với video hoặc ảnh thay cho camera.
- **Chưa chạy với camera thật kể từ Pha 1.** Chưa ai bấm thử cửa sổ và phím của `calib_intrinsics` và `calib_tray` (chế độ camera), `setup_dishes`, `calib_gaze` và `annotate`. Lần chạy đầu có thể gặp lỗi giao diện.
- Các ô `null  # TODO` trong config.yaml là số bạn phải đo hoặc chọn. Mục [Thứ tự chạy](#thứ-tự-chạy) ghi rõ bước nào điền ô nào.

## Lệnh chạy test

Mở PowerShell trong thư mục có `config.yaml`. Nếu dùng bản ZIP, giải nén cả thư mục `models/`. Lần đầu trên máy mới, xem [Cài đặt trên máy có RTX 4050](#cài-đặt-trên-máy-có-rtx-4050).

**1. Thử đĩa và tag với ảnh mẫu `anh.jpg`** (không cần kính hay GPU).

```powershell
.\.venv-hybrid\Scripts\python.exe -m src.hybrid_aoi --benchmark anh.jpg --seconds 1 --save kiem_tra_finetuned.jpg
```

Đạt khi dòng cuối là `thấy 3 đĩa, định danh được: ABC`.

**Thử riêng camera cảnh trước khi đeo kính.** Hướng camera vào bàn có đĩa rồi chạy lệnh sau trong môi trường hybrid. Đổi `3` thành số đĩa thật luôn thấy trong khung. Nếu số đĩa thay đổi, bỏ `--expected 3`.

```bash
python -m src.test_scene --device cuda:0 --expected 3
```

Chương trình chỉ mở camera cảnh, đợi 2 giây rồi lấy 3 frame cách nhau ít nhất 1 giây. Có thể đổi bằng `--warmup` và `--interval`. Mỗi lần chạy tạo một thư mục `outputs/scene_test/<thời_gian>/` chứa đúng 6 ảnh PNG. Mỗi cặp `01_before.png` và `01_after.png` dùng cùng một frame, tương tự với `02` và `03`. Ảnh sau tô vùng đĩa theo cách của `run_live`. Dấu `?` là vùng chưa ghép được với tag. Khi không có đĩa hay tag, ảnh sau giống ảnh trước.

Trên Ubuntu, chạy `ls -l /dev/v4l/by-id/` để tìm hai camera USB. Trong bản sao cấu hình, đặt `backend: any` cho từng camera, dùng đường dẫn đầy đủ kết thúc bằng `-video-index0` làm `index` để tránh chọn nhầm sau khi khởi động lại. Truyền cùng `--config` cho cả ba lệnh `src.test_scene`, `src.calib_gaze` và `src.run_live`.

File `metrics.json` cạnh 6 ảnh ghi các kết quả sau.

- FPS camera tính từ số thứ tự và thời điểm nhận frame đầu đến frame cuối. FPS sau lọc trùng bỏ các lần driver gửi lặp ảnh theo `capture.duplicate_check_stride`.
- FPS xử lý cảnh đo YOLOE, ArUco, xử lý mask và ghép tag sau khi làm nóng model. Mặc định chạy 10 vòng trên 3 ảnh, bỏ thời gian chờ camera và ghi PNG. Dùng `--rounds` để đổi số vòng.
- Độ chính xác đếm là tỉ lệ ảnh có đúng số đĩa, chỉ chấm mỗi ảnh một lần. Nếu thiếu số tham chiếu, chương trình in `N/A`. Đếm đúng vẫn có thể vừa sót một đĩa vừa nhận nhầm một vật khác.

Để chấm **mask** với bộ kiểm thử có nhãn polygon YOLO lớp 0 trong thư mục `labels/` cạnh `images/`, chạy lệnh sau ở máy có dữ liệu.

```bash
python -m src.test_scene --dataset ../Plate_Segmentation/datasets/plates/test.txt
```

Kết quả ở `outputs/plate_benchmark/<thời_gian>/metrics.json`. Gaze so khớp từng đĩa theo độ tin cậy giảm dần, mỗi nhãn dùng tối đa một lần, ngưỡng IoU 0,50. Cả nhãn và vùng dự đoán đều dùng bao lồi như khi xác định điểm nhìn. Precision, recall và F1 tính trên tổng số đĩa. `frame_accuracy` là tỉ lệ ảnh có tất cả đĩa khớp nhãn, không thừa hoặc thiếu đĩa. Bộ 150 ảnh của dự án dùng nhãn tự động từ SAM nên cần kiểm chứng riêng trên ảnh camera thật.

**2. Thử với kính thật:**

```powershell
.\.venv-hybrid\Scripts\python.exe -m src.capture --list      # kiểm tra index hai camera
.\.venv-hybrid\Scripts\python.exe -m src.calib_gaze          # calibration 5 điểm, làm lại mỗi lần đeo kính
.\.venv-hybrid\Scripts\python.exe -m src.run_live            # nhìn lần lượt từng đĩa; Q để dừng và xem bảng tốc độ
```

**3. Đo tốc độ** trên máy RTX 4050, 60 giây:

```powershell
.\.venv-hybrid\Scripts\python.exe -m src.hybrid_aoi --benchmark anh.jpg --seconds 60 | Tee-Object benchmark_4050.txt
```

Kiểm tra dòng đầu có `plate-26s-v1.pt`, `cuda:0`, tên GPU và `FP16`. Mục tiêu cho dòng `total` là trung bình **≤ 53,76 ms/frame**. Ảnh lặp chỉ đo khả năng xử lý cảnh. Khi đeo kính, kiểm tra lại bằng `run_live`.

**4. Test tự động của code** (khoảng 4 phút, không cần camera):

```powershell
.\.venv-hybrid\Scripts\python.exe -m unittest discover -s tests -t .
```

## Cách hoạt động

Phần này mô tả chế độ `tray`. Chế độ `hybrid` thay bước 4 và 5 bằng việc so điểm nhìn với mask của từng đĩa trên ảnh.

1. Camera mắt → tâm đồng tử (detector của JEO, toạ độ float) và độ tin cậy `conf`.
2. Tâm đồng tử → hướng nhìn 3D, theo mô hình nhãn cầu của JEO. Tâm nhãn cầu được ước lượng một lần lúc calibration rồi **khoá** lại.
3. Hướng nhìn → điểm trên ảnh cảnh đã khử méo, qua calibration 5 điểm.
4. Với mỗi frame của camera cảnh: tìm các tag ArUco dán trên khay, rồi tính homography từ ảnh sang mặt khay (mm).
5. Điểm nhìn → toạ độ trên khay (mm) → nhãn vùng.
6. Chuỗi nhãn → dwell (fixation, glance) và transition (saccade, gaze shift).

| Nhãn vùng | Nghĩa |
|---|---|
| `A`, `B`, `C` | trong vòng tròn của đĩa đó |
| `tray` | trên khay, ngoài các đĩa |
| `none` | ngoài khay |
| `unknown` | không có homography: thấy ít hơn `aruco.min_tags` tag, hoặc frame scene gần nhất cách xa quá `aoi.max_scene_dt_s` |
| `invalid` | mất đồng tử (`conf` dưới `pupil_detector.valid_conf_threshold`), ví dụ khi chớp mắt |

Mỗi camera được đọc trong một thread riêng. Timestamp lấy bằng `perf_counter` ngay sau `read()`, và hai camera dùng chung đồng hồ này.

## Chế độ hybrid: mỗi đĩa một tag, không cần đo khay

Bật bằng `aoi.mode: hybrid` trong config.yaml (đang bật). YOLOE tìm và tách từng đĩa trên ảnh cảnh, tag ArUco dán trên đĩa cho biết đó là đĩa nào. Đĩa đặt đâu cũng được, dời hoặc đổi chỗ trong lúc chạy cũng được.

**Không cần** `calib_tray`, `setup_dishes`, `aruco.tray_tags`, `aruco.tag_size_mm`, `tray`, `dishes`. Chế độ hybrid hỗ trợ `run_live` và dựng video bằng `overlay`. Các lệnh `run_test`, `process`, `setup_dishes`, `calib_tray` vẫn cần `aoi.mode: tray`.

### Cài đặt trên máy có RTX 4050

Cần Python 3.12 và driver NVIDIA mới. Chạy trong thư mục dự án. Nếu đã có môi trường `.venv-hybrid` hoạt động trên máy này, chuyển sang bước kiểm tra GPU.

```powershell
py -3.12 -m venv .venv-hybrid
.\.venv-hybrid\Scripts\python.exe -m pip install -r requirements-hybrid.txt --extra-index-url https://download.pytorch.org/whl/cu132
.\.venv-hybrid\Scripts\python.exe -m pip install --no-deps ultralytics==8.4.236 https://github.com/ultralytics/CLIP/archive/7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40.zip
```

- Phải giữ `--no-deps` ở lệnh cuối. Thiếu nó, pip cài thêm `opencv-python`, đè lên `opencv-contrib-python` và làm hỏng `cv2.aruco`.
- Máy không có GPU: bỏ `--extra-index-url ...`. Chạy được nhưng chậm (xem [Tốc độ](#tốc-độ)).

Kiểm tra. Dòng in ra phải có `True` hai lần và tên GPU:

```powershell
.\.venv-hybrid\Scripts\python.exe -c "import cv2, torch, numpy, src.jeo_pupil; print(numpy.__version__, cv2.__version__, hasattr(cv2, 'aruco'), torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### Chọn model đĩa

Trong `config.yaml`, chỉ cần đổi `model_mode` ở mục `hybrid` rồi khởi động lại. Giữ nguyên `imgsz`, `confidence` và ảnh đầu vào khi so sánh tốc độ.

| `model_mode` | File trong `models/` | Cách dùng |
|---|---|---|
| `finetuned` (mặc định) | `plate-26s-v1.pt` | Đã học lớp `plate`. Dùng trực tiếp, bỏ qua prompt. |
| `pretrained` | `yoloe-26s-seg.pt` và `yoloe-26s-seg_plate.npz` | YOLOE gốc với prompt `plate`. Cấu hình cũ thiếu `model_mode` cũng dùng chế độ này. |

Bản ZIP có sẵn cả hai model. Git bỏ qua `models/`, nên nếu clone repo, hãy chép thư mục này từ bản ZIP. Nếu chỉ lấy checkpoint từ repo huấn luyện, chép `Plate_Segmentation/runs/ban-giao/best.pt` thành `models/plate-26s-v1.pt`. Không cần mang dataset hay chạy SAM.

Lệnh sau kiểm tra model đang chọn.

```powershell
.\.venv-hybrid\Scripts\python.exe -m src.hybrid_aoi --prepare
```

Với `finetuned`, `--prepare` kiểm tra checkpoint cục bộ và báo lỗi nếu thiếu file hoặc sai lớp. Với `pretrained`, chạy `--prepare` khi chưa có model gốc hoặc khi đổi `hybrid.model` hay `hybrid.prompt`. Bước này có thể tải weights và bộ mã hoá văn bản. Sau khi lưu prompt vào `.npz`, cả hai chế độ đều chạy được ngoại tuyến.

Trong phần này, `python` là `.\.venv-hybrid\Scripts\python.exe`.

### Dán tag

| Tag | Dán lên |
|---|---|
| ID 0 | đĩa A |
| ID 1 | đĩa B |
| ID 2 | đĩa C |
| ID 10 | thẻ calibration, **không** dán lên đĩa |

- Mỗi đĩa đúng **một** tag, mỗi ID chỉ xuất hiện **một** lần trước camera. Thấy hai tag cùng ID thì chương trình không tin cả hai.
- Tag ĐĨA A/B/C (50 mm) đã in trước đây dùng được luôn. In mới: `python -m src.make_markers` → `markers/dish_tags.png`.
- Dán **phẳng ở vành đĩa hoặc sát mép ngoài đĩa**, chừa viền trắng quanh tag. Không dán giữa lòng đĩa: chương trình ghép tag với đĩa có **mép** gần tag nhất.
- Xoay hướng nào cũng được, không cần đo gì. Tránh để tag của đĩa này nằm sát mép đĩa kia.
- Tag nên to: in 50 mm (mặc định của `make_markers`). Tag càng nhỏ trên ảnh càng dễ mất khi đầu chuyển động làm nhoè ảnh. Thử trên ảnh bàn ăn thật, có thêm nhoè giả lập (2026-12-13):

| Tag rộng trên ảnh | Không nhoè | Nhoè 5 px | Nhoè 7 px |
|---|---|---|---|
| ~38 px | 100 % | 100 % | 58–100 % |
| ~32 px | 100 % | 58–100 % | 8–100 % |
| ~23 px | 100 % | 0–100 % | 0 % |

  Mỗi ô là tỉ lệ đọc được của tag kém nhất và tag tốt nhất trong ba tag.
- Cất hết tag thừa khỏi bàn. Một tag ID 2 thứ hai lọt vào ảnh là đĩa C mất tên.

### Kiểm tra đĩa của bạn trước tiên

Làm được trên máy không GPU, không cần đeo kính. Đặt ba đĩa đã dán tag lên bàn, chụp một ảnh ngang từ chỗ ngồi (điện thoại cũng được), rồi:

```powershell
python -m src.hybrid_aoi --benchmark anh_ban_an.jpg --seconds 1 --save kiem_tra.jpg
```

Dòng cuối phải là `thấy 3 đĩa, định danh được: ABC`. Mở `kiem_tra.jpg` để xem mask có phủ trọn từng đĩa không.

**Đĩa trắng trơn, trống là trường hợp khó.** Kết quả trên cảnh ghép từ ảnh đĩa thật, 104 khung, đầu chuyển động, hai đĩa đổi chỗ (2026-12-13, model 26s gốc):

| Đĩa | `imgsz` | `confidence` | Khung nhận đủ A, B, C | Mẫu mắt đúng nhãn |
|---|---|---|---|---|
| đã dùng, còn ít thức ăn | 640 | 0.25 | 104/104 | 100 % |
| trắng trơn, trống | 640 | 0.25 | 0/104 | 5 % |
| trắng trơn, trống | 640 | 0.05 | 41/104 | 52 %, có mẫu **sai tên đĩa** |
| trắng trơn, trống | 960 | 0.10 | 101/104 | 98 % |

**Đĩa giấy trắng có gân vành** (ảnh thật của nhóm, đĩa trống, model gốc) nhận đủ A, B, C, độ tin cậy 0.84–0.87 khi ảnh đúng chiều, 0.62–0.73 khi ảnh nằm nghiêng 90°. Không cần đổi `imgsz` hay `confidence`.

Nếu ảnh của bạn sót đĩa: đặt `hybrid.imgsz: 960` và `hybrid.confidence: 0.10`, hoặc dùng đĩa có vành màu hay hoa văn. Đừng hạ `confidence` xuống 0.05 khi `imgsz` vẫn là 640. `imgsz: 960` nặng hơn khoảng 2 lần, phải đo lại tốc độ.

### Chạy

```powershell
python -m src.capture --list                  # kiểm tra index hai camera
python -m src.calib_intrinsics --nominal      # chỉ một lần, nếu chưa có calib/scene_intrinsics.yaml
python -m src.calib_gaze                      # hiệu chuẩn 5 điểm, làm lại mỗi lần đeo kính
python -m src.run_live
```

- Làm theo [bước 6](#bước-6-calibration-điểm-nhìn). Mặc định `calib_gaze` hiện lần lượt 5 chấm đỏ trên ảnh cảnh, không cần thẻ ID 10. Khi `pupil_detector.valid_conf_threshold` là `null`, `run_live` dùng ngưỡng đo lúc hiệu chuẩn.
- Intrinsics danh nghĩa (không cần bàn cờ) là đủ để chạy thử chế độ này: calibration và phân loại làm trên cùng một ảnh, nên phần lớn méo ống kính triệt tiêu nhau. Trên dữ liệu giả lập với ống kính góc rộng có méo, điểm nhìn lệch dưới 2 px, bán kính đĩa là 84 px.
- Cửa sổ hiển thị: mask và viền từng đĩa, tên đĩa, tag kèm ID, điểm nhìn (vòng xanh lơ), ảnh mắt, thời gian dwell, tốc độ. Đĩa đang nhìn tô **vàng**. Đĩa chưa rõ tên có màu xám và dấu `?`.

| Nhãn | Nghĩa ở chế độ hybrid |
|---|---|
| `A`, `B`, `C` | điểm nhìn nằm trong mask của đĩa đó |
| `none` | ngoài mọi đĩa |
| `unknown` | trong một đĩa chưa rõ tên, trong hai đĩa chồng nhau, thấy tag nhưng không thấy đĩa của nó, hoặc không có frame cảnh đủ gần về thời gian |
| `invalid` | mất đồng tử |

### Tốc độ

`run_live` in bảng tốc độ khi thoát và lưu vào `session.yaml` (`benchmark`). Chạy ít nhất 60 giây rồi đọc:

- **`cảnh/total`**: thời gian xử lý trọn một frame cảnh (ArUco, YOLO, mask, ghép tag, công bố kết quả). Mục tiêu: trung bình **≤ 53,76 ms**, tức năng lực ≥ 18,6 fps.
- **ảnh thật** và **xử lý** (fps): số frame khác nhau camera gửi được, và số frame đã xử lý. Nếu hai số bằng nhau mà vẫn dưới 18,6 thì camera là giới hạn (thiếu sáng), không phải chương trình.
- **trễ từ lúc chụp**: từ lúc nhận frame đến lúc có kết quả. Chương trình luôn lấy frame mới nhất và bỏ frame cũ đang chờ, nên số này không tăng dần.
- **mắt: camera → xử lý**: hai số phải gần bằng nhau (khoảng 120 fps).

Đo riêng năng lực xử lý cảnh, không cần đeo kính, với ảnh hoặc video chụp bàn ăn thật:

```powershell
python -m src.hybrid_aoi --benchmark outputs\sessions\<ngày_giờ>\scene.avi --seconds 60 --save kiem_tra.jpg
```

Nếu chưa đạt 18,6 fps, thử lần lượt và đo lại sau mỗi bước:

1. Dòng `Model:` lúc khởi động phải ghi `cuda:0` và `FP16`. Nếu ghi `cpu` thì PyTorch chưa thấy GPU.
2. `hybrid.parallel_aruco: true`. ArUco chạy trên CPU nên GPU không làm nó nhanh hơn; nền càng nhiều hoạ tiết càng chậm. Cách này không làm giảm chất lượng.
3. `hybrid.imgsz: 512`, rồi 416. Kiểm tra lại xem có sót đĩa không.
4. Thử `hybrid.model_mode: pretrained` và `hybrid.model: yoloe-26n-seg.pt` rồi chạy lại `--prepare`. Model này dễ sót đĩa trống.

**Chưa đo trên RTX 4050.** Bản fine-tune ở 640 px xử lý trung bình 180,21 ms/frame trên CPU khi lặp `anh.jpg` trong 3 giây. Bảng dưới dùng bộ 15 ảnh khác trên laptop không GPU (i7-1065G7, 640 px, 2026-12-13), nên cần đo lại trên cùng đầu vào để so sánh.

| Model | YOLO | ArUco | Cả frame | Năng lực |
|---|---|---|---|---|
| `yoloe-26s-seg.pt` (gốc) | 212 ms | 93 ms | 308 ms | 3,2 fps |
| `yoloe-26n-seg.pt` | 99 ms | 88 ms | 191 ms | 5,2 fps |

Ở tốc độ đó phần lớn mẫu mắt thành `unknown`, vì kết quả cảnh tới trễ hơn `aoi.max_scene_dt_s`. Muốn chạy thử trên máy như vậy thì tăng `aoi.max_scene_dt_s` (khi thoát, `run_live` in giá trị nên đặt) và giữ đầu yên.

### Khi có trục trặc

| Hiện tượng | Thử |
|---|---|
| Đĩa không được tô mask | `hybrid.imgsz: 960` và `hybrid.confidence: 0.10` (xem [Kiểm tra đĩa của bạn trước tiên](#kiểm-tra-đĩa-của-bạn-trước-tiên)). Thêm sáng nhưng tránh loá, dùng đĩa khác màu bàn. |
| Đĩa có mask nhưng tên là `?` | Xem quanh tag có khung xanh lá không. Không có: tag quá nhỏ, nhoè, loá hoặc mất viền trắng. Có: tag xa mép đĩa (tăng `hybrid.max_tag_distance_ratio`) hoặc nằm giữa hai đĩa (dời ra). |
| Điểm nhìn lệch đĩa | Làm lại `calib_gaze`. |

## Cài môi trường (Windows)

Dùng Python **3.12**: numpy 1.26 (numpy<2) không có bản cho 3.13 trở lên.

```powershell
cd C:\Gaze_vision\gaze_events
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

[requirements.txt](requirements.txt) cố định ba phiên bản:
- `numpy==1.26.4`: JEO lỗi với numpy 2.0.0.
- `opencv-contrib-python==4.11.0.86`: cần bản contrib để có `cv2.aruco`. OpenCV 4.12 trở lên đòi numpy>=2.
- `PyYAML==6.0.4`.

Mọi lệnh bên dưới chạy từ thư mục `gaze_events/` bằng `.\.venv\Scripts\python.exe` (viết tắt `python` cho gọn). Lệnh nào cũng nhận `--config <file>` để dùng một file config khác.

## Thư mục

| Đường dẫn | Nội dung |
|---|---|
| [config.yaml](config.yaml) | Mọi tham số, dòng nào cũng có chú thích. |
| [src/](src/) | Code. Mỗi script chạy bằng `python -m src.<tên>`. |
| [tests/](tests/) | Test tự động. Dữ liệu giả lập nằm ở [tests/synth.py](tests/synth.py). |
| `models/` | Checkpoint fine-tune, weights YOLOE gốc và prompt đã mã hoá. |
| `markers/` | Trang A4 để in, do `make_markers` tạo. |
| `calib/` | Kết quả calibration: `scene_intrinsics.yaml`, `gaze_calib.yaml`, `calib_tray.png`, `setup_dishes.png`, `intrinsics_images/`. |
| `test_results/<ngày_giờ>/` | Kết quả của mỗi lần chạy `run_test`. |
| `outputs/fps/`, `outputs/sessions/` | Kết quả của `test_fps` và `run_live`. |
| `third_party/jeo/` | Code gốc của JEO, chỉ đọc. |
| `third_party/gaze-in-wild/`, `data/` | Không dùng. Gaze-in-wild đã bị loại khỏi dự án nhưng chưa xoá. Code không đọc gì trong `data/`. |

## Thứ tự chạy

Đây là thứ tự cho `aoi.mode: tray`. Với `hybrid`, làm theo [Chế độ hybrid](#chế-độ-hybrid-mỗi-đĩa-một-tag-không-cần-đo-khay): không có bước 3, 4b, 5 và 7.

| Bước | Lệnh | Điền vào config.yaml |
|---|---|---|
| 1. Camera và fps | `src.capture --list`, `src.test_fps --probe ...` | `cameras.*` (đã làm 2026-12-09) |
| 2. In marker | `src.make_markers` | `aruco.tag_size_mm`, `checkerboard.square_mm` |
| 3. Dán tag lên khay | | ID và số bản trong `aruco.tray_tags` |
| 4. Intrinsics camera cảnh | `src.calib_intrinsics` | `cameras.scene.width/height` (chọn trước) |
| 4b. Đo vị trí tag | `src.calib_tray` | `aruco.tray_tags` (tool tự ghi) |
| 5. Khay và đĩa | `src.setup_dishes` | `tray`, `dishes` (tool tự ghi) |
| 6. Calibration điểm nhìn | `src.calib_gaze` | |
| 7. Thực nghiệm 5 giây | `src.run_test` | |
| 8. Tuỳ chọn | `src.run_live`, `src.annotate`, `src.evaluate` | |

Chữ trong cửa sổ OpenCV viết không dấu, vì font của OpenCV không có tiếng Việt. Console vẫn in có dấu.

### Bước 1: camera và fps

Bước này đã làm ở Pha 1 (xem [Phụ lục: Pha 1](#phụ-lục-pha-1)). Mỗi lần cắm lại camera, kiểm tra lại:

```powershell
python -m src.capture --list     # index có thể đổi khi cắm sang cổng USB khác
python -m src.capture            # xem trực tiếp hai camera, in fps đo được
```

- Nhìn lần lượt từng đĩa và xem ảnh mắt: đồng tử phải nằm trọn trong ảnh. Ở Pha 1, đồng tử bị cắt ở mép dưới ảnh mắt, nên cần chỉnh lại góc gắn camera mắt.
- Kiểm tra detector có theo kịp 120 fps không: `python -m src.test_fps --cams pupil --with-detector`.

### Bước 2: in marker

```powershell
python -m src.make_markers
```

Lệnh tạo ba trang A4 trong `markers/`:

| File | Dùng cho |
|---|---|
| `dish_tags.png` | chỉ khi `aoi.mode: hybrid`: tag dán lên đĩa, mỗi ID trong `hybrid.dish_tags` một tag kèm tên đĩa. Không cần đo. |
| `tray_tags.png` | chỉ khi `aoi.mode: tray`: tag dán lên khay: mỗi ID trong `aruco.tray_tags`, in đủ số bản (ID ghi `[null, null]` được in 2 lần) |
| `calib_card.png` | thẻ calibration điểm nhìn: tag `aruco.calib_marker_id`, chấm đỏ ở tâm |
| `checkerboard.png` | bàn cờ cho intrinsics (khổ ngang) |

- In ở chế độ **"Actual size" / 100 %**, không chọn "Fit to page". Đo thước in kèm trên trang (dài `markers.ruler_mm`) để kiểm tra tỉ lệ.
- Đo trên bản in bằng thước, rồi điền:
  - cạnh phần đen của tag khay → `aruco.tag_size_mm`;
  - cạnh một ô bàn cờ → `checkerboard.square_mm`.
- Dán bàn cờ lên tấm cứng và phẳng. Dán thẻ calibration lên bìa cứng.

### Bước 3: dán tag lên khay

Không cần đo bằng thước: vị trí tag được đo tự động ở bước 4b.

- Dán các tag thành một hình chữ nhật bao quanh cả ba đĩa, ở chỗ đĩa và tay không che. Tag càng xa nhau càng tốt. Tag phải phẳng và **không xê dịch** sau bước 4b.
- Dán tag "đứng thẳng": mép trên của tag (đầu đối diện với dòng chữ in bên dưới) quay về **phía xa** người ngồi. Bước 4b lấy hướng này làm hướng trục toạ độ.
- Cấu hình hiện tại, nhìn từ chỗ người ngồi:

  ```
    ID 1 ("ĐĨA B") ──────── ID 0 ("ĐĨA A")     ← phía xa
         │                        │
    ID 2 ("ĐĨA C") ──────── ID 1 ("ĐĨA B")     ← phía người ngồi
  ```

  Trong config: `0: null`, `1: [null, null]` (ID 1 dán hai bản), `2: null`. Chữ "ĐĨA" trên bản in chỉ là nhãn; vị trí đĩa khai báo ở bước 5.
- Một ID dán ở nhiều chỗ được phép. Chương trình tự xác định bản nào ở chỗ nào: thử mọi cách gán, giữ cách có tư thế camera khớp nhất (`aruco.duplicate_ambiguity_ratio`). Cần ít nhất một ID chỉ dán một chỗ.
- Mỗi frame cần thấy ít nhất `aruco.min_tags` tag. Muốn chịu được tay che nhiều hơn thì dán thêm tag (thêm ID vào `aruco.tray_tags`, chạy lại `make_markers`). ID tag khay phải khác `aruco.calib_marker_id`.

### Bước 4: intrinsics camera cảnh

Intrinsics chỉ đúng cho một độ phân giải, nên phải chọn `cameras.scene.width/height` trước (ô TODO Pha 3).
- Bắt đầu với giá trị đang có trong config.
- Ở bước 5, cửa sổ cho biết số tag nhận ra được ở khoảng cách khay. Nếu tag hay bị mất, chọn độ phân giải cao hơn rồi làm lại bước 4.

```powershell
python -m src.calib_intrinsics
```

- Cầm bàn cờ trước camera cảnh, chụp ở nhiều vị trí và nhiều góc nghiêng.
- Phủ **cả các góc** khung hình, vì ống góc rộng méo nhiều nhất ở đó. Vùng tô xanh là phần đã có ảnh.
- Cần ít nhất `intrinsics.min_views` ảnh.

| Phím | Việc |
|---|---|
| SPACE | chụp một ảnh |
| A | bật/tắt tự chụp (theo `intrinsics.auto_capture_*`) |
| BACKSPACE | bỏ ảnh vừa chụp |
| C | calibrate và lưu `calib/scene_intrinsics.yaml` |
| U | xem ảnh đã khử méo: đường thẳng ngoài đời phải thẳng trên ảnh |
| Q / ESC | thoát |

Sau phím C, tool in sai số RMS reprojection (px), ba ảnh lệch nhất và góc nhìn đo được. So góc nhìn đo được với thông số ~110° của camera: lệch xa là dấu hiệu calibration sai.

Ảnh đã chụp nằm trong `calib/intrinsics_images/<ngày_giờ>/`. Có thể tính lại từ ảnh mà không cần camera, ví dụ sau khi xoá một ảnh lệch nhiều:

```powershell
python -m src.calib_intrinsics --images calib\intrinsics_images\<ngày_giờ>
```

**Tạm bỏ qua bàn cờ:** `python -m src.calib_intrinsics --nominal` ghi intrinsics "danh nghĩa": pinhole, tâm ảnh ở giữa, tiêu cự tính từ `intrinsics.nominal_fov_deg` theo trục `intrinsics.nominal_fov_axis`, coi như **không méo**. Chạy tiếp được mọi bước, nhưng ống kính góc rộng thật có méo nên điểm xa tâm ảnh bị lệch (có thể vài cm trên khay), và sai số của `calib_tray` sẽ lớn hơn. Các lệnh đọc file này in cảnh báo. Khi có bàn cờ thì chạy `calib_intrinsics` thật rồi làm lại 4b, 5, 6.

### Bước 4b: đo vị trí tag (calib_tray)

Cần: intrinsics (bước 4) và `aruco.tag_size_mm` (bước 2). Tỉ lệ mm của cả hệ toạ độ lấy từ kích thước tag này.

```powershell
python -m src.calib_tray
```

1. Đeo kính (hoặc cầm camera cảnh), nhìn xuống khay. Cửa sổ viền các tag thấy được và đếm số lần thấy mỗi ID.
2. Cứ `calib_tray.sample_interval_s` giây, khi thấy ít nhất `calib_tray.min_tags_per_frame` tag, chương trình lấy một frame. Cử động đầu chậm, nhìn khay từ vài hướng và độ xa khác nhau, khoảng 20–30 giây. Mỗi vị trí tag phải được thấy ít nhất `calib_tray.min_views_per_tag` lần.
3. ENTER: tính. Console in bảng vị trí và sai số từng tag; một cửa sổ hiện sơ đồ tag nhìn từ trên xuống. Chưa ưng thì nhìn thêm rồi ENTER lại, hoặc C để xoá các frame đã lấy.
4. S: ghi `aruco.tray_tags` vào config.yaml (khối `# >>> calib_tray`) và sơ đồ `calib/calib_tray.png`. Q: thoát không lưu.

Cách tính: mỗi frame cho một tư thế camera so với mặt khay; mỗi tag là một hình vuông cạnh `tag_size_mm` đặt ở (x, y, góc) chưa biết. Chương trình tối ưu đồng thời tư thế camera ở mọi frame và vị trí mọi tag để góc tag chiếu lên ảnh khớp với góc tag phát hiện được (bundle adjustment).

Hệ toạ độ kết quả: các tag đứng thẳng (trung bình), gốc ở góc xa-trái của hình chữ nhật bao các tag, X sang phải, Y về phía người ngồi, đơn vị mm. Cột "góc" cho biết tag dán lệch bao nhiêu độ so với trung bình.

Đọc kết quả:
- "sai số RMS" của mỗi tag: thường dưới 1 mm. Vài mm trở lên thì có tag bị cong, bị nhận sai, hoặc intrinsics chưa tốt.
- Kiểm tra khoảng cách giữa hai tag trên sơ đồ bằng thước. Lệch theo tỉ lệ (mọi khoảng cách cùng dài hơn hoặc ngắn hơn vài phần nghìn) là do `tag_size_mm`; không ảnh hưởng nhãn đĩa vì bước 5 dùng cùng hệ toạ độ.

Từ video hoặc ảnh đã quay (không cần cửa sổ, ghi config luôn; thêm `--no-save` để chỉ xem):

```powershell
python -m src.calib_tray --video tray.avi
python -m src.calib_tray --images thu_muc_anh
```

Sau khi chạy calib_tray thì toạ độ khay có thể đã đổi: **chạy lại bước 5**.

### Bước 5: khay và đĩa

Đặt các đĩa đúng chỗ trên khay. Tên đĩa lấy từ `dishes` trong config.yaml: muốn đổi số đĩa hoặc tên đĩa thì sửa ở đó trước.

```powershell
python -m src.setup_dishes                 # từ camera
python -m src.setup_dishes --image FILE    # từ một ảnh scene đã lưu, cùng độ phân giải với intrinsics
```

1. Cửa sổ hiện số tag khay đang thấy. Bấm SPACE để dừng hình (cần ít nhất `aruco.min_tags` tag).
2. Click lần lượt các góc khay, rồi bấm ENTER.
3. Với mỗi đĩa: click tâm đĩa, rồi click một điểm trên mép đĩa, **chỗ đĩa chạm mặt khay**.
4. Bấm S hoặc ENTER để lưu.

BACKSPACE: bỏ click vừa rồi. R: làm lại. SPACE: bỏ dừng hình. Q / ESC: thoát không lưu.

- Tool chỉ ghi đè khối nằm giữa hai dòng `# >>> setup_dishes` và `# <<< setup_dishes` trong config.yaml. Phần còn lại giữ nguyên. Ảnh để kiểm tra lưu ở `calib/setup_dishes.png`.
- Điểm click được đổi sang mm trên khay qua homography của chính frame đó, nên camera không cần đứng yên ở chỗ cũ.
- Có thể sửa tay `tray.polygon_mm` và `dishes` (đơn vị mm).

### Bước 6: calibration điểm nhìn

Đeo kính như lúc ăn, ngồi đúng chỗ và hướng camera cảnh về phía khay. Mặc định `gaze_calibration.target_mode` là `screen`.

```powershell
python -m src.calib_gaze
```

1. **Ước lượng tâm mắt.** Bấm **Space**, giữ đầu yên rồi nhìn lần lượt lên, xuống, trái, phải trong 10 giây. Chưa cần đặt đĩa. Chương trình dùng hình dạng đồng tử ở nhiều hướng nhìn để ước lượng tâm nhãn cầu (dấu thập trên ảnh mắt), rồi cố định tâm này cho các bước sau.
2. **Phân biệt mắt mở và nhắm.** Bấm **B** để thử hai tiếng bíp. Có thể thử riêng bằng `python -m src.calib_gaze --test-beep` mà không mở camera. Trên Ubuntu, chương trình dùng `paplay`, sau đó thử `aplay` nếu cần. Bấm **Space**, nhắm mắt 3 giây rồi mở khi nghe tín hiệu. Chương trình dùng các mẫu mở và nhắm để đề xuất `pupil_detector.valid_conf_threshold`.
   - Nếu ô này còn trống, tool dùng luôn giá trị đề xuất cho lần calibration này.
   - Để trống cũng được: các lệnh sau dùng giá trị lưu trong `calib/gaze_calib.yaml`. Điền số vào config.yaml khi muốn tự đặt ngưỡng.
3. **Năm điểm** lần lượt là giữa, trên, dưới, trái, phải. Giữ đầu yên. Đưa đầu ngón tay vào vùng khay sao cho ảnh ngón tay trùng với chấm đỏ trên hình camera cảnh. Nhìn vào **đầu ngón tay thật**, bấm **Space** và giữ ánh nhìn đến khi chấm chuyển vị trí (khoảng 1,1 giây). Nếu thiếu mẫu đồng tử hợp lệ, làm lại điểm đó.
4. **Kiểm tra kết quả.** Nếu sai số khớp 5 điểm RMS vượt `warn_fit_rms_deg`, cửa sổ hiện **CHUA LUU** và giữ nguyên file cũ. Bấm **T** để chỉ đo lại 5 điểm nếu kính vẫn ở nguyên vị trí. **S** cho phép lưu dù có cảnh báo. Nếu không vượt ngưỡng, kết quả tự lưu vào `calib/gaze_calib.yaml`.
   - **V** mở bước kiểm tra tuỳ chọn. Ở chế độ `screen`, làm tương tự với lưới 3 × 3 điểm kiểm tra.
   - **R** làm lại từ đầu, **Q** hoặc **Esc** thoát. Nếu kính xê dịch, hãy đo lại cả tâm mắt.

**Tuỳ chọn dùng thẻ ID 10.** Nếu các chấm đỏ nằm quá xa vùng đặt đĩa, đặt `target_mode: marker`. Đặt thẻ ở giữa khay rồi lần lượt ở các mép khay theo hướng vòng vàng. Nhìn tâm thẻ và bấm **Space** ở mỗi điểm. Trong chế độ này, bấm **V** để kiểm tra thêm ở các vị trí tuỳ chọn, **Enter** để kết thúc kiểm tra. Trên dữ liệu giả lập:
- 5 điểm đích cách mép ảnh 15% (gần viền ảnh, xa khay): sai số ở giữa các điểm khoảng 2°;
- 5 điểm đích quanh khay: RMS 0.11°.

**Làm lại calibration điểm nhìn** mỗi lần đeo lại kính, hoặc khi kính xê dịch trên mặt.

### Bước 7: thực nghiệm 5 giây

```powershell
python -m src.run_test
```

1. Tool kiểm tra mọi điều kiện trước khi mở camera (intrinsics, calibration, tag, đĩa, ngưỡng, độ phân giải), rồi liệt kê những gì còn thiếu.
2. Đếm ngược `test.countdown_s` giây. Cửa sổ xem trước cho biết số tag thấy được, đồng tử OK hay mất (kèm `conf`), và vùng đang nhìn. Kiểm tra mọi thứ ổn trước khi tool bắt đầu ghi. Q / ESC để huỷ.
3. Ghi `test.duration_s` giây. Nhìn các đĩa theo kịch bản của bạn.
4. Xử lý, in báo cáo, rồi lưu tất cả vào `test_results/<ngày_giờ>/` (xem [Kết quả thực nghiệm](#kết-quả-thực-nghiệm)).

Tuỳ chọn: `--seconds 8` (ghi lâu hơn), `--no-preview`, `--no-render`.

Sau khi đổi tham số, có thể xử lý lại đúng bản ghi cũ mà không cần ghi lại:

```powershell
python -m src.run_test --reprocess test_results\<ngày_giờ>
```

- Khi xử lý lại, tool dùng bản sao calibration lưu trong thư mục kết quả. Thêm `--use-current-calib` để dùng calibration hiện tại trong `calib/`.
- Video mắt được ghi không mất dữ liệu, nên detector chạy lại cho đúng kết quả như lúc ghi.

### Bước 8 (tuỳ chọn)

- Chạy realtime: xem [Chạy realtime](#chạy-realtime-run_live).
- Đo độ chính xác bằng nhãn tay: xem [Gán nhãn tay và đánh giá](#gán-nhãn-tay-và-đánh-giá).

### Đổi gì thì phải làm lại gì

| Khi đổi | Làm lại |
|---|---|
| Đeo lại kính, kính xê dịch, chỉnh góc camera mắt hoặc camera cảnh | `calib_gaze` |
| `cameras.scene.width/height`, chỉnh nét ống kính camera cảnh | `calib_intrinsics`, rồi `calib_gaze` |
| `cameras.pupil.flip`, `pupil_detector.work_width/height` | `calib_gaze` (tool báo lỗi nếu không khớp) |
| Tham số khác của `pupil_detector` (trừ `valid_conf_threshold`), `eye_model`, `gaze_model`, `gaze_calibration.model` | `calib_gaze` |
| Dán lại tag, sửa `aruco.tag_size_mm` | `calib_tray`, rồi `setup_dishes` |
| Chạy `calib_tray`, sửa tay `aruco.tray_tags` | `setup_dishes` |
| Dời đĩa trên khay | `setup_dishes`, hoặc sửa tay `dishes` |
| `events`, `aoi`, `valid_conf_threshold`, `timing`, `render` | không cần; chạy `run_test --reprocess` để xem kết quả mới |

## Kết quả thực nghiệm

Mỗi lần chạy, `run_test` tạo một thư mục `test_results/<ngày_giờ>/`:

| File | Nội dung |
|---|---|
| `report.txt` | Báo cáo dễ đọc: fixation trên từng đĩa, chuyển đĩa, thời gian theo vùng, chất lượng calibration. |
| `gaze_path_tray.png` | Đường đi của điểm nhìn trên bản đồ khay, nhìn từ trên xuống. |
| `gaze_render.mp4` | Video cảnh có điểm nhìn, vòng tròn đĩa, event hiện tại, và bản đồ khay bên cạnh. |
| `events.csv`, `raw.csv` | Kết quả dạng bảng cho máy đọc (xem [Định dạng file](#định-dạng-file)). |
| `scene_tracking.csv` | Homography của từng frame scene. |
| `pupil.avi`, `scene.avi`, `*_frames.csv`, `session.yaml`, `calib/` | Dữ liệu gốc để xử lý lại. |

Ví dụ `report.txt` trên **dữ liệu giả lập** của test. Đây không phải số đo của kính.

```text
KẾT QUẢ THỰC NGHIỆM | 2026-12-10T15:36:38 | <thư mục kết quả>
Thời lượng 6.20 s | mẫu pupil 744 (120.0 Hz) | frame scene thật 115 (18.6 Hz)
Mẫu hợp lệ (thấy đồng tử): 98.0% | trong số đó có homography (≥2 tag, frame scene đủ gần): 96.4%
Tham số: T_MIN=0.08 s, T1=0.2 s, T2=0.15 s, BLINK_MAX=0.3 s. 'giây thứ' tính từ lúc bắt đầu ghi.

NHÌN ĐĨA (fixation: >= T1, glance: ngắn hơn)
  fixation 1: đĩa A: giây thứ 0.41: 146 frame pupil (146 mẫu trên đĩa), 23 frame scene | kéo dài 1.21 s (đến giây 1.62)
  fixation 2: đĩa B: giây thứ 1.63: 142 frame pupil (127 mẫu trên đĩa), 22 frame scene | kéo dài 1.17 s (đến giây 2.81)
  glance 1: đĩa C: giây thứ 2.83: 16 frame pupil (16 mẫu trên đĩa), 2 frame scene | kéo dài 0.12 s (đến giây 2.95)
  fixation 3: đĩa A: giây thứ 3.29: 159 frame pupil (159 mẫu trên đĩa), 24 frame scene | kéo dài 1.32 s (đến giây 4.61)
  fixation 4: đĩa C: giây thứ 4.64: 140 frame pupil (114 mẫu trên đĩa), 21 frame scene | kéo dài 1.16 s (đến giây 5.80)

CHUYỂN ĐĨA (saccade: < T2, gaze shift: >= T2)
  saccade 1: đĩa A → đĩa B: 0.02 s (giây 1.62 → 1.63) | đi qua: tray
  saccade 2: đĩa B → đĩa C: 0.02 s (giây 2.81 → 2.83) | đi qua: tray
  gaze shift 1: đĩa C → đĩa A: 0.34 s (giây 2.95 → 3.29) | đi qua: tray
  saccade 3: đĩa A → đĩa C: 0.03 s (giây 4.61 → 4.64) | đi qua: B

THỜI GIAN THEO VÙNG (số mẫu × chu kỳ mẫu trung vị)
  A: 2.54 s (41%) | B: 1.08 s (17%) | C: 1.08 s (17%) | tray: 0.76 s (12%) | none: 0.39 s (6%) | unknown: 0.22 s (3%) | invalid: 0.12 s (2%)
  dwell ngoài đĩa: tray 0.00–0.40 s, tray 2.96–3.28 s, none 5.81–6.19 s

CHẤT LƯỢNG CALIBRATION: calibration điểm nhìn: RMS 0.11° (1.1 px) trên các điểm fit | intrinsics: RMS reprojection 0.000 px
```

Cách đọc:
- `giây thứ` tính từ lúc bắt đầu ghi.
- `146 frame pupil (146 mẫu trên đĩa)`: số frame camera mắt trong fixation. Số trong ngoặc là số frame có nhãn đúng đĩa đó. Phần chênh lệch là các mẫu mà luật event bỏ qua bên trong fixation: chớp mắt, tay che tag, hoặc liếc rất ngắn. Trong ví dụ, fixation 2 có một lần chớp mắt, fixation 4 có một lần tay che tag.
- `23 frame scene`: số frame thật của camera cảnh trong khoảng thời gian đó.
- `đĩa A → đĩa B: 0.02 s (giây 1.62 → 1.63)`: thời gian từ lúc rời A tới lúc tới B. `đi qua` liệt kê các nhãn nằm giữa; `gap` nghĩa là mất đồng tử.

`gaze_path_tray.png`:
- Đường điểm nhìn đổi màu theo thời gian, theo thanh màu dưới ảnh (xanh đậm lúc đầu, đỏ lúc cuối).
- Đường bị ngắt ở chỗ mất đồng tử lâu hơn `BLINK_MAX`.
- Fixation (`F1`, `F2`…, hình tròn đặc) và glance (`g1`…, hình tròn rỗng) được đánh số theo thứ tự; chú thích thời gian ở dưới ảnh.
- Mũi tên cong nối hai đĩa khi chuyển đĩa, kèm thời gian chuyển.

`gaze_render.mp4`:
- Vòng tròn đĩa và mép khay được chiếu lại vào từng frame qua homography của frame đó, nên chúng bám theo khay khi đầu cử động.
- Vệt điểm nhìn dài `render.trail_s` giây.
- Dòng trên cùng: thời gian, vùng đang nhìn, số tag thấy được. Dòng thứ hai: event hiện tại.

## Camera cảnh gắn trên đầu

Hỏi: camera cảnh gắn trên kính nên ảnh cảnh không đứng yên. Vẫn dùng được không? **Được.**

- Mỗi frame scene được xử lý riêng: các tag trên khay cho homography từ ảnh sang mặt khay của **chính frame đó**.
- Điểm nhìn được đổi sang mm trên khay. Khay không chuyển động khi đầu chuyển động, nên cùng một điểm trên khay luôn cho cùng toạ độ, dù trên ảnh nó chạy đi đâu.
- Camera cảnh có ~19 frame thật/s, còn camera mắt có 120 mẫu/s. Giữa hai frame scene, toạ độ khay được nội suy theo thời gian (`aoi.interpolate_pose`).

Đã kiểm tra trên dữ liệu giả lập ([tests/test_synthetic_session.py](tests/test_synthetic_session.py)):
- Đầu đưa qua lại ±25 mm và xoay ±8°/6°/3° trong suốt phiên.
- Khi nhìn đĩa A, điểm nhìn trên ảnh chạy hơn 60 px, nhưng toạ độ trên khay chỉ dao động 1.3–1.4 mm (độ lệch chuẩn).
- Sai số toạ độ khay: trung vị 1.9 mm, p95 9.3 mm. Fixation và chuyển đĩa đúng như kịch bản.

Điều kiện: mỗi frame cần thấy ít nhất `aruco.min_tags` tag. Khi tay che tag, mẫu thành `unknown`. Che ngắn hơn `BLINK_MAX` (với `events.unknown_is_gap: true`) thì fixation không bị cắt. Test giả lập có một lần che 3 trong 4 tag trong 0.18 s.

## Chạy realtime: run_live

```powershell
python -m src.run_live
python -m src.run_live --no-display
python -m src.run_live --gaze-video
```

- In vùng đang nhìn mỗi `live.print_interval_s` giây, và in từng event khi nó kết thúc.
- Phím, trong cửa sổ hoặc ở console: D bật/tắt hiển thị, Q thoát.
- Để chấm độ chính xác nhìn đĩa, khi mắt đã nhìn ổn định vào đĩa A thì nhấn **A** trong cửa sổ `run_live`. Nhấn **Space** trước khi đổi hướng nhìn để tạm dừng chấm, rồi nhấn **B** hoặc **C** khi nhìn ổn định vào đĩa tương ứng. Chọn theo đĩa thực sự nhìn. Nhấn **Q** để kết thúc và xem kết quả.
- `session.yaml` ghi FPS ở `benchmark.fps` và tỉ lệ mẫu mắt khớp đĩa đã đánh dấu ở `benchmark.gaze.accuracy`. Chỉ các khoảng được đánh dấu mới có trong `gt.csv`. Mặc định `invalid` và `unknown` trong các khoảng này tính là sai. Không đánh dấu thì độ chính xác là `N/A`.
- Mỗi phiên ghi `raw.csv`, `events.csv` và `session.yaml` vào `outputs/sessions/<ngày_giờ>/`. Nếu bật `live.record_video: true`, chương trình lưu thêm video của cả hai camera.
- Mỗi mẫu mắt chờ đến khi có frame scene cùng thời điểm (hoặc hết `aoi.max_scene_dt_s`), nên được ghép giống hệt lúc xử lý offline. Đổi lại, vùng in ra trễ hơn mắt tối đa chừng đó, cộng thời gian xử lý.
- Nếu máy không kịp xử lý 120 frame/s, frame mắt chờ lâu hơn `live.max_lag_s` bị bỏ qua để giữ realtime. Số frame bị bỏ ghi ở `session.yaml` (`pupil_frames_skipped_lag`). Xử lý offline (`run_test`, `process`) không bỏ frame nào.
- Luật event dùng chung code với xử lý offline. Test xác nhận realtime và offline cho cùng event trên cùng một bản ghi.

### Ghi đường nhìn trên video cảnh

Sau khi lưu hiệu chuẩn, giữ nguyên vị trí kính và chạy `python -m src.run_live --config outputs/ubuntu.yaml --gaze-video` trên máy dùng cấu hình Ubuntu. Bấm **Q** trong cửa sổ để dừng và đợi chương trình in đường dẫn `gaze_render.mp4`. Với `live.record_video: false`, tùy chọn này chỉ ghi thêm camera cảnh (`scene.avi` và `scene_frames.csv`).

Vòng đỏ đánh dấu điểm nhìn hiện tại. Vệt xanh hiển thị đường đi trong `render.trail_s` giây gần nhất trên ảnh 2D, có thể dịch theo chuyển động đầu. Thanh dưới hiển thị thời gian, vùng nhìn và sự kiện. Khi mất mẫu mắt, video hiện `NO GAZE` và ngắt vệt.

Chạy `python -m src.overlay outputs/sessions/<ngày_giờ> --config outputs/ubuntu.yaml` để dựng lại từ cảnh và log của phiên. Chương trình dùng thời gian chụp trong CSV và thông số đồng bộ của phiên. Riêng `calib_gaze` chỉ lưu thông số hiệu chuẩn, nên cần chạy `run_live` để thu đường nhìn.

## Gán nhãn tay và đánh giá

Dùng để đo độ chính xác của chương trình trên một phiên đã ghi: thư mục của `run_test`, hoặc của `run_live` có `record_video: true`.

```powershell
python -m src.annotate test_results\<ngày_giờ>
python -m src.evaluate test_results\<ngày_giờ>
```

`annotate` phát video cảnh (video mắt ở một góc) với tốc độ `annotate.speed`. Bấm phím nhãn khi mắt bắt đầu nhìn một đĩa: nhãn đó áp dụng từ frame hiện tại tới lần bấm sau. Nếu đã có `gt.csv`, tool nạp lại để gán tiếp.

| Phím | Việc |
|---|---|
| A / B / C / N | nhãn, theo `annotate.keys` (N = không nhìn đĩa nào) |
| SPACE | dừng / phát |
| `,` `.` | lùi / tiến 1 frame |
| `[` `]` | lùi / tiến 1 giây |
| BACKSPACE | bỏ lần bấm nhãn cuối |
| S | lưu `gt.csv` |
| Q | lưu rồi thoát |
| ESC | thoát không lưu |

`evaluate` ghi `evaluate.txt` và `confusion.csv`:
- **Theo từng mẫu:** Cohen's kappa và ma trận nhầm lẫn giữa các đĩa và nhãn `annotate.none_label`. Nhãn `tray` và `none` của chương trình tính là `none_label`. `unknown` và `invalid` cũng tính là `none_label`, hoặc bị bỏ ra nếu `evaluate.exclude_invalid: true`.
- **Theo từng dwell:** một đoạn gán tay trên một đĩa khớp với một dwell của chương trình trên cùng đĩa, nếu hai đoạn trùng nhau ít nhất `evaluate.min_overlap` thời lượng đoạn gán tay. Đoạn gán tay không khớp được tính là **thiếu**; dwell của chương trình không khớp được tính là **thừa**.

## Các lệnh khác

| Lệnh | Việc |
|---|---|
| `python -m src.process <thư mục> [--use-current-calib]` | xử lý lại một phiên đã ghi → `scene_tracking.csv`, `raw.csv`, `events.csv` |
| `python -m src.report <thư mục>` | viết lại `report.txt` và in ra |
| `python -m src.overlay <thư mục> [--no-video] [--no-png] [--no-panel] [--use-current-calib]` | render lại `gaze_path_tray.png` và `gaze_render.mp4` |
| `python -m src.events <raw.csv> [-o events.csv]` | chỉ chạy luật event trên một `raw.csv` |
| `python -m src.jeo_pupil --video <video mắt> [--show]` | đo tốc độ detector, xem ellipse |
| `python -m src.jeo_pupil --compare-jeo <video mắt>` | so từng frame với hàm gốc của JEO |

## Định dạng file

Trong mọi file CSV của một phiên, `t`, `start`, `end` là số giây kể từ lúc bắt đầu ghi, đo lúc frame tới chương trình.

**raw.csv**: mỗi frame camera mắt một dòng.

| Cột | Nghĩa |
|---|---|
| `t` | thời điểm frame mắt |
| `pupil_x`, `pupil_y` | tâm đồng tử (px, trong hệ `pupil_detector.work_width × work_height`, sau khi lật ảnh) |
| `pupil_conf` | độ tin cậy của ellipse đồng tử |
| `valid` | 1 = thấy đồng tử (`conf` ≥ `valid_conf_threshold`) |
| `gaze_img_x`, `gaze_img_y` | điểm nhìn trên ảnh cảnh **đã khử méo** (px) |
| `gaze_raw_x`, `gaze_raw_y` | cùng điểm đó trên ảnh cảnh **gốc** (px), dùng để vẽ lên video |
| `tray_X_mm`, `tray_Y_mm` | điểm nhìn trên mặt khay (mm) |
| `aoi` | nhãn vùng: tên đĩa, `tray`, `none`, `unknown` hoặc `invalid` |
| `n_tags` | số tag khay thấy trong frame scene gần nhất |
| `scene_dt` | `t` trừ thời điểm của frame scene gần nhất (s) |
| `seq` | số thứ tự frame từ camera mắt (nhảy số = mất frame) |
| `scene_index` | cột `index` của frame scene gần nhất trong `scene_frames.csv` |

**events.csv**: mỗi dwell hoặc transition một dòng.

| Cột | Dwell (`fixation`, `glance`) | Transition (`saccade`, `gaze_shift`) |
|---|---|---|
| `start`, `end` | mẫu đầu và mẫu cuối trên vùng | cuối dwell trước → đầu dwell sau |
| `type` | `fixation` (≥ `T1`) hoặc `glance` | `saccade` (< `T2`) hoặc `gaze_shift` |
| `aoi_or_from` | vùng | đĩa rời đi |
| `to` | trống | đĩa đến |
| `duration` | `end − start` (s) | `end − start` (s) |
| `via` | trống | các nhãn nằm giữa, ví dụ `tray>none`; `gap` = mất đồng tử |
| `n_samples`, `n_on_aoi` | số mẫu trong khoảng; số mẫu có nhãn đúng vùng | số mẫu trong khoảng |

**scene_tracking.csv**: mỗi frame scene một dòng.
- `index`, `t`, `n_tags`, `ids` (ID các tag thấy được).
- `reproj_mm`: sai số RMS (mm) giữa góc tag chiếu qua homography và vị trí thật của góc đó trên khay.
- `h00` … `h22`: homography từ toạ độ ảnh đã khử méo (chuẩn hoá) sang mm trên khay. Trống khi thấy ít hơn `aruco.min_tags` tag.

**pupil_frames.csv, scene_frames.csv**: `index` (số thứ tự frame trong video), `seq` (số thứ tự frame từ camera), `t`, `duplicate` (1 = giống hệt frame trước).

**session.yaml**: thời điểm tạo, thời lượng, số frame đã ghi, số frame scene lặp bị bỏ, thông số driver báo lại, và bản sao toàn bộ config lúc ghi.

**gt.csv** (của `annotate`): `start`, `end`, `label`.

**calib/scene_intrinsics.yaml**: `K`, `dist`, `image_size`, `model`, `rms_px`, số ảnh, sai số từng ảnh, góc nhìn đo được.

**calib/gaze_calib.yaml**: tâm mắt đã khoá, ma trận calibration, 5 điểm đích, sai số (`fit.rms_deg` và từng điểm), ngưỡng `conf` đề xuất, kết quả kiểm tra bằng phím V nếu có.

## Giải thích config.yaml

Quy ước:
- `null  # TODO` = chưa đo hoặc chưa chọn. Script nào cần giá trị đó sẽ dừng và báo đúng khoá còn thiếu.
- Đường dẫn tương đối tính từ thư mục `gaze_events/`.
- Thời gian tính bằng giây, kích thước trên khay tính bằng mm.

### paths

| Khoá | Nghĩa |
|---|---|
| `output_dir` | kết quả của `test_fps` (`fps/`) và `run_live` (`sessions/`) |
| `calib_dir` | file calibration: intrinsics, calibration điểm nhìn, ảnh bàn cờ |
| `test_results_dir` | kết quả `run_test`, mỗi lần chạy một thư mục |
| `markers_dir` | ảnh để in do `make_markers` tạo |

### runtime

| Khoá | Nghĩa |
|---|---|
| `gil_switch_interval_s` | Python chỉ cho một thread chạy tại một thời điểm. Đây là thời gian tối đa một thread phải chờ tới lượt. Để nhỏ thì thread camera lấy timestamp kịp thời hơn khi luồng xử lý ảnh đang chạy. |
| `opencv_log_level` | mức log của OpenCV: `silent`, `fatal`, `error`, `warning`, `info`, `debug` |

### capture

| Khoá | Nghĩa |
|---|---|
| `max_consecutive_failures` | `read()` lỗi liên tiếp quá số lần này thì dừng camera đó |
| `open_timeout_s` | thời gian chờ mở camera tối đa |
| `duplicate_check_stride` | so frame với frame trước, lấy mẫu cách nhau chừng này px theo mỗi chiều, để phát hiện frame lặp. `null` = tắt. |
| `print_interval_s` | `src.capture` in fps mỗi khoảng này |
| `fps_window_s` | fps in ra = trung bình trong cửa sổ trượt dài chừng này |
| `list_backends`, `list_max_index` | backend và dải index được thử khi chạy `--list` |
| `preview.enabled`, `preview.max_fps`, `preview.scale` | cửa sổ xem trước của `src.capture`: bật/tắt, tốc độ vẽ, tỉ lệ. Không ảnh hưởng tốc độ đọc camera. |

### cameras.pupil, cameras.scene

| Khoá | Nghĩa |
|---|---|
| `index` | số thứ tự camera (xem `--list`), **hoặc** đường dẫn một video để chạy không cần camera (xem [Thử không cần kính](#thử-không-cần-kính)) |
| `backend` | `dshow`, `msmf` hoặc `any`. Pha 1 chọn `dshow` cho camera mắt và `msmf` cho camera cảnh. |
| `fourcc`, `width`, `height`, `fps` | chế độ yêu cầu camera. fps thật phải đo bằng `test_fps`. |
| `buffer_size` | `CAP_PROP_BUFFERSIZE`; `null` = không đặt |
| `flip` | lật ảnh: `none`, `vertical`, `horizontal`, `both`. JEO lật dọc ảnh mắt. Lúc calibration và lúc chạy phải dùng cùng giá trị. |
| `exposure.auto` | `true` = bật auto-exposure; `false` = tắt và dùng `exposure.value`; `null` = để nguyên như driver |
| `exposure.value` | TODO nếu `auto: false`. Đơn vị do driver quy định; DirectShow thường dùng log2(giây), ví dụ -7 ≈ 7.8 ms. Ở 120 fps, exposure phải dưới 8.3 ms. |
| `exposure.manual_mode_value`, `exposure.auto_mode_value` | giá trị `CAP_PROP_AUTO_EXPOSURE` mà driver hiểu là manual / auto. Mỗi driver mỗi khác. |
| `extra_props` | thuộc tính OpenCV khác, ví dụ `{CAP_PROP_GAIN: 0}` |
| `show_driver_settings` | `true` = mở hộp thoại cài đặt của driver khi mở camera (chỉ DirectShow) |
| `queue_len` | số frame chờ xử lý. Đầy thì bỏ frame cũ nhất và đếm vào `dropped`. Camera mắt cần hàng đợi dài vì mọi frame đều được xử lý. Camera cảnh chỉ cần vài frame gần nhất. |
| `probe_modes` | các chế độ để `test_fps --probe` thử lần lượt. Có thể thêm `backend` vào một dòng để so sánh backend. |

### pupil_detector

Mọi số ở đây, trừ `valid_conf_threshold`, là hằng số gốc của JEO, chưa tinh chỉnh cho kính này. Đổi chúng thì nên làm lại `calib_gaze`.

| Khoá | Nghĩa |
|---|---|
| `work_width`, `work_height` | ảnh mắt được cắt về tỉ lệ này rồi resize; `pupil_x/y` tính trong hệ toạ độ này |
| `darkest_ignore_bounds` | bỏ viền rộng chừng này px khi tìm vùng tối nhất |
| `darkest_image_skip` | bước lưới khi tìm vùng tối nhất |
| `darkest_search_area` | cạnh ô vuông dùng để cộng độ sáng |
| `darkest_internal_skip` | bước lấy mẫu trong ô đó |
| `threshold_offsets` | ngưỡng nhị phân = độ sáng điểm tối nhất + offset. Thử lần lượt từng offset, giữ ellipse có điểm cao nhất; hoà điểm thì giữ cái thử trước. |
| `mask_size` | chỉ giữ ô vuông cạnh chừng này quanh điểm tối nhất |
| `dilate_kernel`, `dilate_iterations` | làm dày vùng tối trước khi tìm contour |
| `min_contour_area` | bỏ contour nhỏ hơn chừng này (px², trong hệ work) |
| `max_aspect_ratio` | bỏ contour có tỉ lệ dài/rộng lớn hơn chừng này |
| `angle_spacing_divisor`, `angle_cos_threshold_deg` | lọc điểm contour theo góc trước khi fit ellipse. Khoảng cách điểm = số điểm contour / `angle_spacing_divisor`. |
| `goodness_thick_px` | độ dày viền ellipse khi chấm điểm để chọn ngưỡng |
| `goodness_thin_px` | độ dày viền ellipse khi tính `conf` |
| `valid_conf_threshold` | `conf` dưới ngưỡng này thì mẫu là `invalid` (mất đồng tử). `null` = dùng giá trị `calib_gaze` đã đo và lưu trong `gaze_calib.yaml`. |

### test_fps

| Khoá | Nghĩa |
|---|---|
| `duration_min` | thời lượng đo (phút); `--minutes` ghi đè |
| `cameras` | camera được đo; `--cams` ghi đè |
| `window_s` | độ dài mỗi cửa sổ, ứng với một dòng của `fps_windows.csv` |
| `warmup_s` | bỏ qua chừng này giây đầu khi tổng kết |
| `save_frame_timestamps` | ghi `frames.csv` (mỗi frame một dòng) |
| `gap_warn_factor` | khoảng giữa hai frame lớn hơn hệ số này × trung vị thì đếm là một "gap" |
| `poll_interval_s` | luồng chính gom timestamp mỗi khoảng này (khi không chạy detector) |
| `probe_seconds` | `--probe`: đo mỗi chế độ trong chừng này giây, sau `warmup_s` |

### timing

| Khoá | Nghĩa |
|---|---|
| `scene_latency_offset_s` | **TODO, chưa đo.** Frame camera cảnh tới chậm hơn camera mắt bao nhiêu giây. Thời điểm dùng để ghép frame scene = lúc nhận − giá trị này; 0 = không bù. Một cách đo: gõ nhẹ vào gọng kính, hai ảnh cùng rung, rồi so thời điểm rung đầu tiên trong hai video. |

### markers

| Khoá | Nghĩa |
|---|---|
| `dpi` | độ phân giải của ảnh in |
| `page_mm` | khổ giấy (A4 dọc) |
| `tag_print_mm` | cạnh phần đen của tag khay khi in. In xong đo lại rồi điền `aruco.tag_size_mm`. |
| `calib_card_mm` | cạnh tag trên thẻ calibration |
| `checker_square_print_mm` | cạnh ô bàn cờ khi in. In xong đo lại rồi điền `checkerboard.square_mm`. |
| `ruler_mm` | độ dài thước in kèm mỗi trang, để kiểm tra tỉ lệ in |

### checkerboard

| Khoá | Nghĩa |
|---|---|
| `inner_corners` | số góc **trong** (ngang, dọc). Bàn cờ có (ngang+1)×(dọc+1) ô. Đổi thì in lại bàn cờ. |
| `square_mm` | **TODO.** Cạnh ô đo trên bản in. |

### intrinsics

| Khoá | Nghĩa |
|---|---|
| `file` | tên file kết quả, trong `paths.calib_dir` |
| `model` | `pinhole` (k1, k2, p1, p2, k3), `rational` (thêm k4–k6, hợp với ống góc rộng) hoặc `fisheye` |
| `min_views` | số ảnh bàn cờ tối thiểu để calibrate |
| `auto_capture_interval_s`, `auto_capture_min_move_px` | tự chụp (phím A): tối đa 1 ảnh mỗi khoảng này, và chỉ khi bàn cờ đã dịch ít nhất chừng này px so với ảnh trước |
| `detect_max_width` | tìm bàn cờ trên ảnh thu nhỏ về bề ngang này cho nhanh. Lúc chụp, góc vẫn được tinh chỉnh trên ảnh gốc. |
| `undistort_alpha` | ảnh khử méo để xem (phím U): 0 = cắt hết viền đen, 1 = giữ mọi điểm ảnh |
| `nominal_fov_deg`, `nominal_fov_axis` | chỉ cho `calib_intrinsics --nominal` (tạm, chưa có bàn cờ): góc nhìn danh nghĩa của ống kính (~110°, theo thông số, chưa đo) và trục của góc đó (`horizontal`, `vertical`, `diagonal`). |
| `undistort_max_iter`, `undistort_eps` | số vòng lặp tối đa và sai số dừng khi khử méo một điểm |

### aruco

| Khoá | Nghĩa |
|---|---|
| `dictionary` | bộ tag trong `cv2.aruco` |
| `tag_size_mm` | **TODO.** Cạnh phần đen của tag khay, đo trên bản in. |
| `tray_tags` | **TODO (calib_tray ghi).** `ID: [x, y]` hoặc `ID: [x, y, góc]` = tâm tag trên mặt khay (mm). Một ID dán nhiều chỗ: `ID: [[x1, y1], [x2, y2]]`. Chưa đo: `null`, hoặc `[null, null]` cho ID dán 2 bản. Nằm trong khối `# >>> calib_tray` mà `calib_tray` ghi đè. Xem bước 3 và 4b. |
| `min_tags` | thấy ít hơn chừng này tag khay thì frame đó không có homography (nhãn `unknown`). Mỗi tag dùng cả 4 góc. |
| `duplicate_ambiguity_ratio` | chỉ dùng khi một ID dán ở nhiều chỗ. Với mỗi cách gán bản tag ↔ vị trí, chương trình ước lượng tư thế camera và tính sai số chiếu lại. Cách tốt nhất phải nhỏ hơn cách tốt nhì ít nhất chừng này lần, nếu không thì bỏ frame (`unknown`). Trên dữ liệu giả lập, tỉ số thực tế ≥ 287. |
| `homography_ransac_mm` | ngưỡng RANSAC (mm) khi tính homography, để loại góc tag bị nhận sai. `null` = bình phương tối thiểu thường. |
| `calib_marker_id` | ID của tag trên thẻ calibration điểm nhìn |
| `detector` | thuộc tính của `cv2.aruco.DetectorParameters`, đặt theo tên. `cornerRefinementMethod: 1` = tinh chỉnh góc tag dưới 1 px. |

### calib_tray

Dùng cho bước 4b.

| Khoá | Nghĩa |
|---|---|
| `sample_interval_s` | lấy một frame mỗi chừng này giây (camera hoặc video) |
| `min_tags_per_frame` | frame phải thấy ít nhất chừng này tag khay mới được dùng |
| `min_views_per_tag` | mỗi vị trí tag phải được thấy trong ít nhất chừng này frame, nếu không thì báo lỗi |
| `max_iterations` | số vòng tối ưu tối đa |
| `converge_mm` | dừng khi không tag nào dịch quá chừng này (mm) giữa hai vòng |
| `preview_px_per_mm` | tỉ lệ của sơ đồ `calib/calib_tray.png` |

### eye_model

Ước lượng tâm nhãn cầu từ giao điểm các pháp tuyến của ellipse đồng tử. Chỉ chạy ở bước 1 của `calib_gaze`, sau đó tâm mắt bị khoá. Mọi số là hằng số gốc của JEO.

| Khoá | Nghĩa |
|---|---|
| `ray_conf_threshold` | chỉ dùng ellipse có `conf` ≥ ngưỡng này |
| `max_rays` | giữ chừng này ellipse gần nhất |
| `intersection_ray_count` | mỗi lần lấy ngẫu nhiên chừng này ellipse, rồi tìm giao điểm của từng cặp liền nhau |
| `min_intersection_angle_deg` | hai ellipse phải lệch góc ít nhất chừng này thì mới lấy giao điểm |
| `intersection_pixel_limit` | các giao điểm của một lần phải nằm gần nhau trong chừng này px thì mới được nhận |
| `intersection_angle_threshold_deg` | điều kiện thêm của JEO: bỏ cả lần đó nếu hai ellipse lệch góc ít hơn chừng này |
| `max_stored_intersections` | giữ chừng này giao điểm gần nhất; mỗi ước lượng = trung bình của chúng |
| `center_average_count` | tâm mắt = trung bình của chừng này ước lượng gần nhất |
| `random_seed` | JEO chọn ngẫu nhiên; cố định seed để chạy lại ra cùng kết quả |
| `allow_fallback` | không ước lượng được tâm mắt thì dùng trung vị vị trí đồng tử (tool có cảnh báo) |

### gaze_model

Hằng số của mô hình 3D trong `compute_gaze_vector` của JEO. Một tia từ camera ảo đi qua tâm đồng tử, cắt một mặt cầu đặt ở tâm mắt; hướng nhìn là hướng từ tâm cầu tới giao điểm. Đổi các số này thì phải làm lại `calib_gaze`.

| Khoá | Nghĩa |
|---|---|
| `fov_y_deg` | góc nhìn dọc của camera ảo |
| `far_clip` | khoảng cách tới mặt phẳng xa của camera ảo |
| `camera_z` | vị trí camera ảo trên trục z |
| `inner_radius_divisor` | bán kính mặt cầu = 1 / số này |
| `sphere_offset_scale` | hệ số đổi vị trí tâm mắt trên ảnh sang toạ độ 3D |

### gaze_calibration

| Khoá | Nghĩa |
|---|---|
| `file` | tên file kết quả, trong `paths.calib_dir` |
| `target_mode` | `screen` (mặc định) hiện lần lượt 5 chấm trên ảnh cảnh. `marker` dùng thẻ ArUco để xác định vị trí từng điểm. |
| `model` | `jeo` = ma trận 2×2, điểm CENTER khớp tuyệt đối (đúng như JEO). `affine` = ma trận 2×2 + dịch chuyển, fit cả 5 điểm mà không ép CENTER khớp tuyệt đối. |
| `screen_target_margin` | khoảng cách từ mép ảnh tới các điểm đích của mode `screen`. Ở mode `marker`, đây là chỗ vẽ vòng tròn vàng chỉ hướng. |
| `look_around_s` | bước 1: thời gian đảo mắt |
| `eyes_closed_s` | bước 2: thời gian nhắm mắt |
| `sample_delay_s` | sau khi bấm SPACE, bỏ qua chừng này giây vì mắt còn đang di chuyển tới đích |
| `sample_window_s` | rồi gom mẫu trong chừng này giây |
| `min_samples_per_point` | ít hơn chừng này mẫu đồng tử hợp lệ thì phải lấy lại điểm |
| `warn_fit_rms_deg` | ngưỡng cảnh báo khi khớp 5 điểm, tạm đặt 5°. Đặt `null` để tắt. Để kiểm tra độ chính xác trên các điểm khác, dùng phím V. |
| `min_marker_detections` | mode `marker`: số frame scene thấy thẻ trong lúc lấy mẫu; ít hơn thì phải lấy lại điểm |
| `validation_grid` | mode `screen`: lưới điểm kiểm tra (phím V) |
| `min_up_norm`, `min_singular_value`, `max_singular_ratio`, `max_matrix_condition`, `min_depth` | ngưỡng phát hiện calibration suy biến (ví dụ 5 điểm gần như thẳng hàng). Hằng số gốc của JEO. |

### display

| Khoá | Nghĩa |
|---|---|
| `max_width` | thu nhỏ cửa sổ của các tool tương tác về bề ngang tối đa này |
| `fps` | tốc độ vẽ các cửa sổ đó |

### tray, dishes

Khối này do `setup_dishes` ghi, có thể sửa tay.

| Khoá | Nghĩa |
|---|---|
| `tray.polygon_mm` | **TODO.** Các đỉnh mép khay `[[x, y], ...]`, theo hệ toạ độ khay. |
| `dishes` | mỗi đĩa: `name`, `center_mm: [x, y]`, `radius_mm`. Muốn đổi tên hoặc số đĩa thì sửa ở đây trước khi chạy `setup_dishes`. |

### aoi

`dish_margin_mm` và `interpolate_pose` chỉ dùng cho `mode: tray`.

| Khoá | Nghĩa |
|---|---|
| `mode` | `hybrid` = YOLOE + mỗi đĩa một tag; `tray` = tag trên khay + vị trí đĩa |
| `dish_margin_mm` | nới bán kính mỗi đĩa thêm chừng này khi phân loại, để bù sai số điểm nhìn. Nếu hai đĩa nới ra chồng lên nhau, điểm thuộc về đĩa gần hơn (tính theo khoảng cách chia bán kính). |
| `max_scene_dt_s` | mẫu mắt cách frame scene gần nhất quá chừng này thì nhãn là `unknown`. Hiện đặt ≈ 2 chu kỳ frame scene thật (18.6 fps, đo ở Pha 1). |
| `interpolate_pose` | `true`: toạ độ khay = nội suy theo thời gian giữa frame scene ngay trước và ngay sau mẫu mắt. `false`: dùng frame gần nhất. |

### hybrid

Chỉ dùng khi `aoi.mode: hybrid`.

| Khoá | Nghĩa |
|---|---|
| `model_mode` | `finetuned` dùng checkpoint đã học lớp đĩa, `pretrained` dùng YOLOE gốc |
| `finetuned_model` | file checkpoint trong `models/` hoặc đường dẫn tuyệt đối |
| `model` | weights YOLOE cho chế độ `pretrained` |
| `prompt` | từ tiếng Anh mô tả vật cần tìm khi dùng `pretrained` |
| `device` | `auto` = GPU nếu có; `cuda:0`; `cpu` |
| `imgsz` | cạnh ảnh đưa vào mạng. Nhỏ hơn thì nhanh hơn nhưng dễ sót đĩa. |
| `confidence` | bỏ phát hiện có độ tin cậy dưới mức này |
| `half` | `true` = FP16 trên GPU |
| `dish_tags` | `ID tag: tên đĩa` |
| `aruco_detector` | đè lên `aruco.detector` cho chế độ này |
| `parallel_aruco` | `true` = ArUco chạy ở luồng riêng, cùng lúc với YOLO |
| `max_tag_distance_ratio` | tâm tag cách mép đĩa tối đa chừng này × đường kính đĩa (trên ảnh) thì mới ghép. **Giá trị khởi điểm**, chưa chỉnh trên ảnh thật. |
| `min_tag_margin_ratio` | cách ghép tốt nhất phải hơn cách ghép khác ít nhất chừng này (cùng đơn vị), nếu không thì đĩa không có tên. **Giá trị khởi điểm.** |

### events

Giá trị khởi điểm, **chưa kiểm chứng trên dữ liệu thật**. Chỉnh rồi chạy `run_test --reprocess` để so.

| Khoá | Nghĩa |
|---|---|
| `T_MIN` | chỉ đổi sang vùng mới khi nhìn liên tục vùng đó ít nhất chừng này giây. Ngắn hơn thì coi là nhiễu: A → B (ngắn) → A vẫn là một dwell trên A. Dwell mới bắt đầu từ mẫu **đầu tiên** trên vùng mới, không phải lúc được xác nhận. |
| `T1` | dwell dài ≥ `T1` là fixation; ngắn hơn là glance |
| `T2` | thời gian chuyển giữa hai đĩa < `T2` là saccade; còn lại là gaze shift |
| `BLINK_MAX` | mất đồng tử ngắn hơn chừng này, và cùng vùng trước và sau, thì không cắt dwell |
| `unknown_is_gap` | `true`: mẫu `unknown` (ví dụ tay che tag trong chốc lát) được xử lý như mất đồng tử |
| `dwell_aois` | `all` = ghi dwell trên mọi vùng (đĩa, `tray`, `none`); `dishes` = chỉ ghi dwell trên đĩa |

### record

| Khoá | Nghĩa |
|---|---|
| `pupil_codec` | `FFV1` = nén không mất dữ liệu: xử lý lại cho đúng kết quả như lúc ghi |
| `scene_codec`, `scene_quality` | video cảnh: MJPG, chất lượng 0–100 |
| `container` | định dạng file video (`avi`) |
| `skip_scene_duplicates` | không ghi frame scene lặp (MSMF gửi lại frame cũ) |
| `preview`, `preview_fps` | cửa sổ xem trước của `run_test`, và tốc độ vẽ của nó |

### test

| Khoá | Nghĩa |
|---|---|
| `duration_s` | `run_test` ghi chừng này giây; `--seconds` ghi đè |
| `countdown_s` | đếm ngược trước khi ghi |

### render

| Khoá | Nghĩa |
|---|---|
| `fps` | fps của video xuất ra |
| `speed` | tốc độ phát; 0.5 = chậm 2 lần |
| `fourcc` | codec của video xuất ra |
| `scene_width` | thu nhỏ khung scene về bề ngang này; `null` = giữ nguyên |
| `trail_s` | vệt điểm nhìn dài chừng này giây |
| `tray_px_per_mm`, `tray_margin_mm`, `tray_grid_mm` | bản đồ khay: số px mỗi mm, lề quanh khay, cỡ ô lưới nền |
| `panel` | ghép bản đồ khay cạnh video scene |

### live

| Khoá | Nghĩa |
|---|---|
| `display` | mở cửa sổ hiển thị (phím D bật/tắt khi đang chạy) |
| `display_fps`, `display_width` | tốc độ vẽ và bề ngang của cửa sổ |
| `print_interval_s` | in vùng đang nhìn mỗi khoảng này |
| `max_lag_s` | frame mắt chờ lâu hơn chừng này thì bị bỏ qua (máy không kịp 120 fps): giữ realtime, đổi lại có ít mẫu hơn |
| `record_video` | `true`: ghi luôn video hai camera, để xem lại, gán nhãn hoặc xử lý lại |

### annotate

| Khoá | Nghĩa |
|---|---|
| `keys` | phím → nhãn. Nhãn đĩa phải trùng tên trong `dishes`. |
| `none_label` | nhãn "không nhìn đĩa nào" |
| `speed` | tốc độ phát khi gán nhãn |
| `show_gaze` | `true`: vẽ điểm nhìn của chương trình lên video (dễ làm nhãn tay bị thiên lệch) |

### evaluate

| Khoá | Nghĩa |
|---|---|
| `min_overlap` | một dwell của chương trình khớp với một đoạn gán tay nếu trùng ít nhất tỉ lệ này thời lượng đoạn gán tay |
| `exclude_invalid` | `true`: bỏ mẫu `invalid` và `unknown` khi tính kappa; `false`: tính chúng là `none_label` |

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -t .
```

Test dùng dữ liệu giả lập ([tests/synth.py](tests/synth.py)): camera cảnh 1280×720 góc ~116°, khay 400×300 mm có ba đĩa, ảnh mắt vẽ bằng ellipse. Các số trong đó chỉ dùng cho test, không phải số đo của kính.

| File | Kiểm tra |
|---|---|
| [test_events.py](tests/test_events.py) | luật dwell/transition: debounce, glance, chớp mắt, mất đồng tử lâu, saccade, gaze shift, `via`, `unknown` |
| [test_geometry.py](tests/test_geometry.py) | mô hình camera, intrinsics từ ảnh bàn cờ, homography khi đầu chuyển động, một ID dán hai chỗ, đo vị trí tag (calib_tray), phân loại vùng, toán calibration, ghi config, đánh giá, file in |
| [test_hybrid.py](tests/test_hybrid.py) | chế độ hybrid, YOLOE được thay bằng bộ tách đĩa giả: ghép tag ↔ đĩa, đĩa dời và đổi chỗ khi đầu chuyển động, thiếu tag/đĩa, config không có số liệu khay, `run_live` khi model nhanh và khi model chậm, trang in tag. Nếu đã cài YOLOE và chạy `--prepare` thì chạy thử thêm model thật. |
| [test_pupil.py](tests/test_pupil.py) | đường xử lý nhanh của detector cho kết quả giống hệt đường đầy đủ |
| [test_synthetic_session.py](tests/test_synthetic_session.py) | cả chuỗi: calibration, phiên ghi có đầu chuyển động + chớp mắt + tay che tag, event đúng kịch bản, report, render, realtime = offline |
| [test_tools_smoke.py](tests/test_tools_smoke.py) | chạy thật `run_test`, `run_live`, `calib_intrinsics --images`, `calib_tray --images`, với video và ảnh thay cho camera |

### Thử không cần kính

`cameras.<role>.index` nhận cả đường dẫn video thay cho số camera.
- Video được phát theo đúng nhịp thời gian ghi trong file `<tên>_frames.csv` nằm cạnh nó. Không có file đó thì phát theo fps của video.
- Hết video thì `run_test` dừng ghi sớm, còn `run_live` kết thúc bình thường.

Ví dụ, chạy lại một bản ghi thật qua `run_live` để chỉnh tham số realtime. Chép `config.yaml` thành `config_replay.yaml` rồi sửa:

```yaml
cameras:
  pupil:
    index: test_results/<ngày_giờ>/pupil.avi
  scene:
    index: test_results/<ngày_giờ>/scene.avi
```

```powershell
python -m src.run_live --config config_replay.yaml
```

## Giới hạn đã biết

- **Chưa chạy với camera thật** từ Pha 1, và chưa ai bấm thử các cửa sổ tương tác (xem phần Trạng thái).
- **Chế độ hybrid:** chưa thử với đĩa, bàn và ánh sáng thật, chưa đo tốc độ trên RTX 4050. Đĩa trắng trơn, trống dễ bị sót ở cấu hình mặc định, xem [Kiểm tra đĩa của bạn trước tiên](#kiểm-tra-đĩa-của-bạn-trước-tiên).
- **Giấy phép Ultralytics là AGPL-3.0** (hoặc mua bản thương mại). Cần cân nhắc trước khi công bố code kèm bài báo.
- **Ngưỡng event** (`T_MIN`, `T1`, `T2`, `BLINK_MAX`) là giá trị khởi điểm, chưa kiểm chứng trên dữ liệu thật. Dùng `annotate` và `evaluate` để chỉnh.
- **Detector đồng tử** dùng nguyên hằng số của JEO, chưa tinh chỉnh cho ảnh mắt của kính này.
- **Thị sai theo chiều cao** (chỉ chế độ `tray`)**:** homography chỉ đúng trên mặt phẳng khay. Khi nhìn vào thức ăn cao hơn mặt khay, điểm trên khay bị đẩy ra xa người ngồi, dọc theo tia nhìn của camera. `aoi.dish_margin_mm` nới đĩa để bù một phần.
- **Khoảng cách hiệu chuẩn** ảnh hưởng tới độ chính xác vì hệ thống chỉ có một camera mắt. Đặt đầu ngón tay hoặc thẻ ở khoảng cách tương đương vị trí đĩa.
- **Camera cảnh chỉ có 18.6 frame thật/s** trong phòng tối (Pha 1). Thêm ánh sáng có thể tăng số này. `aoi.max_scene_dt_s` đang đặt theo mức 18.6.
- **Độ trễ giữa hai camera** (`timing.scene_latency_offset_s`) chưa đo, đang để 0.
- **Frame mắt tới theo cặp** (Pha 1): timestamp có thể lệch tới ~8 ms so với lúc chụp.

## Phụ lục: Pha 1

### Tìm index camera

```powershell
python -m src.capture --list
```

Rút và cắm từng camera để biết camera nào là index nào. Sau đó điền `cameras.pupil.index` và `cameras.scene.index`. Index của `dshow` và `msmf` có thể khác nhau, nên dùng index theo đúng `backend` đã chọn.

`--driver-settings pupil|scene` mở hộp thoại cài đặt của driver (exposure, bù thiếu sáng, ...).

### Tìm chế độ cho fps cao nhất

```powershell
python -m src.test_fps --probe pupil
python -m src.test_fps --probe scene
```

Lệnh này thử lần lượt từng chế độ trong `cameras.<cam>.probe_modes` (FOURCC, độ phân giải, fps yêu cầu), đo fps thật trong `test_fps.probe_seconds` giây, rồi in bảng xếp theo fps đo được.

- Cột **"driver báo"** không đáng tin. Ví dụ webcam laptop báo 120 nhưng đo chỉ được 29.8.
- Nếu **"frame thật"** khác **"yêu cầu"**, driver đã tự chọn chế độ khác.

Chọn chế độ tốt nhất rồi điền vào `fourcc / width / height / fps` của camera đó.

**Exposure:** ở 120 fps, exposure phải dưới 8.3 ms. Nếu auto-exposure kéo dài exposure khi thiếu sáng, fps sẽ tụt.
- Có thể đặt `exposure.auto: false` và điền `exposure.value`.
- Trên máy này, OpenCV đặt exposure được nhưng **camera bỏ qua**: driver đọc lại đúng giá trị mà độ sáng và fps không đổi.
- Cách chắc chắn hơn là mở hộp thoại driver rồi tắt *Low light compensation* / *Auto exposure*:

```powershell
python -m src.capture --driver-settings scene
```

### Phần cứng đã đo (2026-12-09)

| | Camera mắt GC0308 | Camera cảnh OV3660 |
|---|---|---|
| Index (dshow và msmf) | 1 | 2 |
| Chế độ camera tự khai báo | 120 fps **chỉ ở MJPG 320×240**; 640×480 tối đa 30 fps | MJPG tới 2048×1536, tất cả 30 fps |
| Backend chọn | `dshow`: 122.9 fps, 0 frame lặp | `msmf`: 30 fps nhưng chỉ **18.6 frame thật/s**. `dshow` cũng chỉ 15–20 fps |
| Ghi chú | Frame về **theo cặp** (cứ ~16 ms về 2 frame), nên timestamp lệch tới ~8 ms so với lúc chụp | 18.6 fps không đổi theo độ phân giải, nghi do camera tự kéo dài phơi sáng khi phòng tối |

Những điều rút ra:
- **MSMF độn frame:** khi camera không kịp tạo frame mới, MSMF gửi lại frame cũ để trông như đủ fps. Vì vậy hãy đọc dòng **fps THẬT (bỏ frame lặp)** trong `summary.txt`.
- **Thứ tự set ở DirectShow:** backend DirectShow của OpenCV reset FOURCC về YUY2 khi set kích thước hoặc fps. Vì vậy [src/capture.py](src/capture.py) set FOURCC cả trước lẫn sau. Thiếu bước này, camera mắt chỉ đạt 30 fps.
- **Index có thể đổi:** hai camera USB có cùng VID/PID, nên nếu cắm sang cổng khác thì index có thể đổi. Chạy lại `--list` để kiểm tra.

### Xem trực tiếp

```powershell
python -m src.capture                 # cả hai camera, cửa sổ xem trước, in fps đo mỗi giây
python -m src.capture --only pupil --no-preview
```

Phím `q` trong cửa sổ xem trước, hoặc Ctrl+C, để dừng.

### Đo fps theo thời gian

```powershell
python -m src.test_fps                      # thời lượng = test_fps.duration_min
python -m src.test_fps --minutes 10 --cams pupil
python -m src.test_fps --cams pupil --with-detector
```

Thêm `--with-detector` để chạy detector đồng tử trên **mọi** frame pupil, giống lúc chạy thật. Nếu detector chậm hơn camera, hàng đợi sẽ đầy và cột "bỏ" tăng.

Kết quả nằm trong `outputs/fps/<ngày_giờ>/`:

| File | Nội dung |
|---|---|
| `fps_windows.csv` | Mỗi camera, mỗi cửa sổ `test_fps.window_s` một dòng: `fps`, `dt_mean_ms`, `dt_max_ms`, `duplicates`, `read_failures`. Vẽ cột `fps` theo `t_end_s` để xem fps có tụt không. |
| `frames.csv` | Mỗi frame một dòng: `t` (giây kể từ lúc bắt đầu đo), `read_ms` (thời gian `read()` bị chặn), `duplicate`. |
| `detector.csv` | Chỉ có khi dùng `--with-detector`. Mỗi frame pupil: `proc_ms`, `latency_ms` (từ lúc nhận frame tới lúc xử lý xong), `found`, `conf`, `cx`, `cy`. |
| `camera_report.yaml` | Cấu hình đã yêu cầu so với giá trị driver báo lại. |
| `summary.txt` | Tổng kết sau warmup: fps trung bình, min/trung vị/max theo cửa sổ, phân vị khoảng giữa hai frame, số gap, số frame lặp. Nếu đo ≥ 2 phút thì có thêm so sánh phút đầu với phút cuối. |

### Cách đọc timestamp

- `t` = `time.perf_counter()` lấy **ngay sau** `cap.read()` trong thread riêng của từng camera.
- Đó là thời điểm frame tới chương trình, muộn hơn lúc phơi sáng một khoảng trễ USB/driver. Khoảng trễ này chưa đo.
- Hai camera dùng chung một đồng hồ `perf_counter`, nên so sánh thời gian giữa chúng được.
- Python chỉ cho một thread chạy tại một thời điểm (GIL). `runtime.gil_switch_interval_s` giới hạn thread camera phải chờ bao lâu khi thread xử lý ảnh đang chạy.
- **Frame lặp** là frame giống hệt frame trước trên lưới `capture.duplicate_check_stride`. Đây là dấu hiệu driver gửi lại buffer cũ để "đủ fps".

### Detector đồng tử ([src/jeo_pupil.py](src/jeo_pupil.py))

```powershell
python -m src.jeo_pupil --compare-jeo third_party\jeo\eye_test.mp4   # so từng frame với hàm gốc của JEO
python -m src.jeo_pupil --video third_party\jeo\eye_test.mp4 --show  # đo tốc độ, xem ellipse
```

Đây là bản copy phần tìm đồng tử của JEO, kèm license MIT. Đã bỏ GUI, biến global và việc ghi file mỗi frame. Hàm trả về tâm đồng tử dạng float và độ tin cậy `conf`; JEO có tính `conf` nhưng không trả về.

Để chạy nhanh hơn, các bước ngưỡng, dilate và contour chỉ chạy trên phần ảnh có thể chứa đồng tử, thay vì cả frame. Kết quả không đổi:
- Trên `eye_test.mp4`, 1033/1033 frame cho ellipse **giống hệt** JEO (so sánh `==`, không dung sai). Kiểm tra lại ngày 2026-12-10.
- Trên laptop này, đo ngày 2026-12-10: mỗi frame mất trung vị 4.58 ms, p95 6.38 ms. Trước khi tối ưu là 6.7 ms; JEO gốc khoảng 14.5 ms.
- Ảnh mắt từ kính thật có thể khác; đo lại bằng `python -m src.test_fps --cams pupil --with-detector`.

## Nguồn gốc code JEO và các lỗi đã tránh

Code copy từ `third_party/jeo/FrontCameraTracker/Orlosky3DEyeTrackerFrontCamera.py` (commit b1fbb66). Danh sách hàm đã copy và mọi thay đổi được ghi ở đầu [src/jeo_pupil.py](src/jeo_pupil.py) và [src/jeo_gaze.py](src/jeo_gaze.py).

| Trong JEO | Ở đây |
|---|---|
| ép camera 30 fps | dùng chế độ đã đo; camera mắt 122.9 fps |
| đọc hai camera tuần tự trong một vòng lặp | mỗi camera một thread |
| không có timestamp | `perf_counter` ngay sau `read()`, ghi vào mọi file |
| tâm đồng tử làm tròn thành số nguyên | giữ dạng float |
| tâm nhãn cầu tự điều chỉnh liên tục | ước lượng một lần lúc calibration rồi khoá |
| intrinsics camera cảnh hard-code (`EXT_FX=600`, FOV 60°) | calibrate bằng bàn cờ, mô hình `rational` cho ống góc rộng |
