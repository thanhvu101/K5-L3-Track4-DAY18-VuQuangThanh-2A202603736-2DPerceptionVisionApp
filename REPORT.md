# PPE Helmet Guard — Ứng dụng web giám sát mũ bảo hộ

## 1. Ý tưởng

- **App làm gì:** **PPE Helmet Guard** là ứng dụng web tĩnh (`.html`) nhận diện người đội mũ bảo hộ (`helmet`) và người không đội mũ bảo hộ (`no_helmet`), tự động đếm số lượng từng nhóm, tính **tỷ lệ tuân thủ an toàn (%)**, kích hoạt cảnh báo vi phạm chống nhấp nháy theo `N` frame liên tiếp trên webcam, và ghi nhật ký vi phạm xuất CSV.
- **Cho ai, ở đâu:** Dành cho cán bộ an toàn lao động hoặc quản lý xưởng thực hành kiểm tra nhanh qua ảnh hiện trường hoặc camera tại cổng công trường / nhà xưởng mà không cần cài đặt phần mềm hay server phức tạp (chạy 100% trên trình duyệt qua ONNX Runtime Web).
- **Chỉ số đánh giá mục tiêu:** Trên tập `test` chưa từng thấy, mô hình cần đạt **Recall lớp `no_helmet` ≥ 0.85** (ưu tiên không bỏ sót ca vi phạm an toàn), **mAP@0.5 ≥ 0.75**, và độ trễ suy luận trên trình duyệt **< 150 ms/ảnh**.

## 2. Dữ liệu (data card)

- **Nguồn dữ liệu công khai & License:**
  - Tuyển chọn từ [`keremberke/hard-hat-detection`](https://huggingface.co/datasets/keremberke/hard-hat-detection) (gốc Roboflow Universe [`roboflow-universe-projects/hard-hats-fhbh5`](https://universe.roboflow.com/roboflow-universe-projects/hard-hats-fhbh5), file `data/test.zip` gồm 2.001 ảnh, **License: CC BY 4.0**).
  - **Phần tự làm / tuyển chọn (Data Curation):**
    - Trong quá trình kiểm tra nhãn gốc, mình phát hiện bộ gộp đa nguồn có quy chuẩn box mâu thuẫn nhau (ví dụ nhóm `ppe_` chỉ đóng khung phần vỏ mũ, nhóm `youtube` chỉ đóng khung phần mặt/cằm, còn nhóm **SHWD `00xxxx`** đóng khung đồng nhất toàn bộ đầu + mũ cho `helmet` và toàn bộ đầu cho `no_helmet`).
    - Do đó, script `src/prepare_dataset.py` lọc riêng tập con **SHWD `00xxxx`** (619 ảnh gốc chuẩn đồng nhất), ánh xạ 2 lớp (`0: helmet`, `1: no_helmet`), loại bỏ box quá nhỏ (`< 12 px`), khử ảnh trùng/gần trùng bằng **perceptual hash `dHash`** (ngưỡng Hamming ≤ 8), và chuẩn bị sẵn thư mục `raw_data/self_captured/` để bổ sung ảnh tự chụp thực tế.
    - *Ghi chú trung thực:* Bài nộp hiện tại chưa bổ sung thêm ảnh tự chụp ngoài thực địa; toàn bộ 530 ảnh sử dụng được tuyển chọn, lọc sạch, khử trùng và chia nguồn độc lập từ tập SHWD `00xxxx` nêu trên.
- **Số lượng & Cách chia theo nguồn (không rò rỉ):**
  - Chia tách rạch ròi theo cụm ID tuần tự của SHWD (`dataset/manifest.csv`) và kiểm tra khẳng định không trùng `source` và không trùng `dHash` giữa các tập:
    - `train` (nguồn `shwd_batch_0001_4000`, ID `000005`–`004000`): **350 ảnh** (`959` `helmet`, `288` `no_helmet`).
    - `val` (nguồn `shwd_batch_4001_5500`, ID `004001`–`005500`): **90 ảnh** (`211` `helmet`, `61` `no_helmet`).
    - `test` (nguồn `shwd_batch_5501_plus`, ID `005501`–`007063`): **90 ảnh** (`232` `helmet`, `137` `no_helmet`).
- **Soát nhãn & Riêng tư:**
  - Dùng `src/visualize_labels.py` xuất lưới kiểm tra nhãn tập test tại [`docs/label-check-test.jpg`](docs/label-check-test.jpg) để soát bằng mắt thường trước khi train.
  - Đã viết sẵn `src/blur_faces.py` (OpenCV Haar Cascade) để tự động làm mờ khuôn mặt khi bổ sung ảnh tự chụp có người khác.

## 3. Model và train

- **Bài toán & Kiến trúc:** Object Detection 2 lớp dùng **`YOLO26n`** (`yolo26n.pt`, 2.39M tham số, 5.4 GFLOPs) — kích thước gọn nhẹ (~5.4 MB), phù hợp suy luận CPU và trình duyệt.
- **Cấu hình & Lý do chọn:**
  - `imgsz=320`, `epochs=20`, `batch=16`, `seed=0`, `patience=10`, `device="cpu"`, `workers=0`.
  - Chọn `imgsz=320` thay vì `256` dựa trên kết quả so sánh công bằng trên `val` (Mục 6): `imgsz=320` giữ được chi tiết các đầu/mũ kích thước nhỏ ở xa (cải thiện Recall từ `0.8467` lên `0.9003` và `mAP50-95` từ `0.5034` lên `0.5426`) mà tốc độ CPU vẫn nhanh.
- **Nơi train, thời gian & Log:**
  - Train cục bộ trên CPU **11th Gen Intel Core i5-1135G7 @ 2.40GHz** (không có GPU rời).
  - Thời gian train: **450.4 giây (~7.5 phút)**.
  - Trọng số chốt: [`models/final.pt`](models/final.pt) (`5.4 MB`) và bản ONNX [`docs/model/final.onnx`](docs/model/final.onnx) (`9.73 MB`).
  - Log quá trình train: [`docs/train-log.csv`](docs/train-log.csv).

## 4. Đo trung thực

Sau khi chốt mô hình `models/final.pt` và quét ngưỡng trên tập `val` ([`docs/val-threshold-sweep.csv`](docs/val-threshold-sweep.csv)), chọn ngưỡng `conf = 0.40` (lưu tại [`models/conf.txt`](models/conf.txt)) vì đây là ngưỡng đạt **Recall(`no_helmet`) = 0.8689 ≥ 0.85** với Precision cao nhất (`0.8833`) trên `val`. Sau đó chạy đo **đúng 1 lần duy nhất** trên tập `test` gồm **90 ảnh** (**369 đối tượng**: `232 helmet`, `137 no_helmet`):

Kết quả test: mAP50 = 0.8563, Recall (no_helmet) = 0.8905, Precision (no_helmet) = 0.9531

- **Chi tiết log test ([`docs/test-metrics.txt`](docs/test-metrics.txt)):**
  - `mAP@0.5 = 0.8563`, `mAP@0.5:0.95 = 0.5249`
  - Tổng thể (`conf = 0.40`): `Precision = 0.9405`, `Recall = 0.8564`, `F1 = 0.8965`
  - Lớp `helmet`: `Precision = 0.9327`, `Recall = 0.8362`, `F1 = 0.8818`
  - Lớp `no_helmet`: `Precision = 0.9531`, `Recall = 0.8905`, `F1 = 0.9208` (`TP = 122`, `FP = 6`, `FN = 15`)
  - Độ trễ trung bình PyTorch CPU (`imgsz=320`): `22.2 ms/ảnh`.

### Phân tích lỗi thật trên tập test

1. **Lỗi do thiếu nhãn gốc (Missing Ground-Truth Annotation) — `err-01`:**
   ![Phân tích lỗi 01 - thiếu nhãn gốc trên ảnh test](docs/errors/err-01_test_0086_shwd_batch_5501_plus.jpg)
   Mô hình dự đoán đúng cả 5 người trong ảnh (3 người đứng giữa không đội mũ `no_helmet` với độ tin cậy `0.59–0.84`, công nhân bên trái đội mũ đỏ `helmet 0.65`, và công nhân đứng gần bên phải `helmet 0.82`), nhưng nhãn gốc của SHWD chỉ gắn 1 hộp cho người đứng gần bên phải nên bị tính thành `4 FP`.

2. **Nhầm lẫn tóc búi tối màu thành mũ & bỏ sót khi quay lưng (`FN=3, FP=1`) — `err-02`:**
   ![Phân tích lỗi 02 - nhầm tóc búi và bỏ sót góc quay lưng](docs/errors/err-02_test_0088_shwd_batch_5501_plus.jpg)
   Người phụ nữ mặc váy hoa đứng nghiêng với búi tóc đen bị dự đoán nhầm thành `helmet (0.41)` do khối tóc tối màu ở kích thước `320×320` có đường nét giống mũ tối màu. Hai ca quay lưng/người ở xa bên trái và giữa bị bỏ sót (`FN`) do ít đặc trưng khuôn mặt và bị che khuất một phần.

3. **Bỏ sót góc chụp thẳng từ trên xuống (`FN=2, FP=1`) — `err-03`:**
   ![Phân tích lỗi 03 - góc chụp từ trên xuống](docs/errors/err-03_test_0017_shwd_batch_5501_plus.jpg)
   Ảnh công nhân trên sàn thép chụp gần như thẳng đứng từ trên xuống: người phía trên được nhận diện `helmet (0.56)` nhưng hộp dự đoán hơi hẹp hơn GT (`IoU < 0.50`), còn công nhân phía dưới đội mũ nâu vành rộng có khăn trùm bị bỏ sót hoàn toàn (`FN`) vì tập train ít góc chụp đỉnh đầu.

4. **Nhiễu nhãn ngược lớp từ bộ gốc & che khuất đám đông — `err-04`:**
   ![Phân tích lỗi 04 - nhãn gốc gán nhầm và che khuất](docs/errors/err-04_test_0029_shwd_batch_5501_plus.jpg)
   Người phụ nữ đeo kính ở hàng đầu rõ ràng không đội mũ bảo hộ (`Pred: no_helmet 0.84`) nhưng nhãn gốc SHWD gắn nhầm là `GT: helmet`; đồng thời một người đứng khuất sau hàng đầu bị bỏ sót (`FN`) do che khuất chồng lấp.

- **Giới hạn của phép đo:** Bộ test SHWD có một số ảnh bị thiếu nhãn cho người ở hậu cảnh (`err-01`) hoặc gán nhầm lớp (`err-04`), đồng thời thiên về ảnh chụp ngoài công trường Trung Quốc trong điều kiện ban ngày, chưa đo trên ảnh tự chụp tại Việt Nam trong môi trường ánh sáng yếu/ngược sáng.

## 5. App

Ứng dụng web tĩnh tại [`docs/index.html`](docs/index.html) ([`docs/app.js`](docs/app.js), [`docs/style.css`](docs/style.css)) chạy trực tiếp mô hình [`docs/model/final.onnx`](docs/model/final.onnx) trên trình duyệt thông qua **ONNX Runtime Web (WASM)** mà không cần backend Python:

- **Các chức năng hỗ trợ quyết định (vượt xa vẽ box):**
  - **Đếm & Tỷ lệ tuân thủ:** Đếm riêng `Đội mũ (helmet)` và `Vi phạm (no_helmet)`, tính `% Tỷ lệ tuân thủ` kèm thanh trạng thái trực quan.
  - **Cảnh báo chống nhấp nháy `N` frame liên tiếp (Webcam):** Chỉ kích hoạt banner đỏ **CẢNH BÁO VI PHẠM** (kèm tùy chọn âm báo Web Audio API) khi phát hiện `no_helmet` liên tục trong `N` frame (mặc định `N = 5`, chỉnh được `1–15`).
  - **Điều chỉnh ngưỡng Confidence:** Tải mặc định đúng `0.40` từ [`docs/model/config.json`](docs/model/config.json) (khớp `models/conf.txt`) kèm nút khôi phục nhanh ngưỡng tối ưu trên `val`.
  - **3 chế độ đầu vào & Log sự kiện:** Kéo thả/tải ảnh lên, 6 ảnh mẫu 1-click ([`docs/samples/`](docs/samples/)), Webcam trực tiếp, hiển thị `Latency (ms)` / `FPS` và bảng nhật ký xuất file `.csv`.
- **Kiểm chứng trên Chromium Headless (ONNX Runtime Web WASM):** `0` lỗi console; độ trễ thực tế trên trình duyệt đạt **69.5 – 87.3 ms/ảnh** (`11.5 – 14.4 FPS`, đạt mục tiêu `< 150 ms`).

Demo: docs/demo/demo-violation.png

![Demo PPE Helmet Guard - Trạng thái An toàn 100%](docs/demo/demo-safe.png)

![Demo PPE Helmet Guard - Trạng thái Cảnh báo Vi phạm](docs/demo/demo-violation.png)

https://thanhvu101.github.io/K5-L3-Track4-DAY18-VuQuangThanh-2A202603736-2DPerceptionVisionApp/

## 6. Thử nghiệm thêm (tuỳ chọn)

Thực hiện so sánh công bằng trên cùng tập `train` (350 ảnh), cùng tập `val` (90 ảnh, 272 đối tượng), cùng mô hình `yolo26n.pt`, `epochs=20`, `batch=16`, `seed=0`, **chỉ thay đổi kích thước ảnh đầu vào `imgsz`** ([`docs/val-experiments.csv`](docs/val-experiments.csv)):

| Thử nghiệm | `imgsz` | Thời gian train CPU | Val Precision | Val Recall | Val mAP@0.5 | Val mAP@0.5:0.95 | Val Recall (`no_helmet`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exp_imgsz256` | 256 | 311.8s | **0.9324** | 0.8467 | 0.9219 | 0.5034 | 0.836 |
| `exp_imgsz320` *(chốt)* | 320 | 450.4s | 0.9119 | **0.9003** | **0.9267** | **0.5426** | **0.914** |

Tăng `imgsz` từ `256` lên `320` giúp Recall lớp vi phạm `no_helmet` trên `val` tăng mạnh **+7.8 điểm phần trăm** (`0.836 → 0.914`) và `mAP@0.5:0.95` tăng **+3.92 điểm**, đổi lại thời gian train tăng ~2.3 phút — hoàn toàn xứng đáng cho bài toán an toàn ưu tiên Recall.

## 7. Hạn chế và bước tiếp

- **App sẽ hỏng ở đâu ngoài đời:**
  - Người đội mũ lưỡi trai, mũ bảo hiểm xe máy hoặc búi tóc dày có thể bị nhầm với mũ bảo hộ công trường (`helmet`).
  - Góc camera lắp quá cao nhìn thẳng từ đỉnh đầu xuống hoặc người quay lưng ở khoảng cách xa (`< 20 px`) dễ bị bỏ sót.
  - Thiếu dữ liệu chụp ban đêm, ngược sáng, hoặc có áo phản quang mờ.
- **Nếu có thêm một tuần, sẽ làm gì:**
  - Chụp bổ sung 50–100 ảnh thực tế bằng điện thoại/webcam đặt vào `raw_data/self_captured/` (chạy `src/blur_faces.py` làm mờ mặt), gán nhãn tay để fine-tune bổ sung và tạo tập kiểm thử đúng bối cảnh Việt Nam.
  - Kết hợp thêm theo dõi đối tượng (tracking theo ID) để không đếm trùng cùng một người vi phạm qua nhiều frame trên webcam.

## 8. Cách chạy lại

Chạy toàn bộ các lệnh sau từ thư mục gốc của repo (Python 3.11):

```sh
# 1. Tạo môi trường ảo và cài thư viện (CPU)
python3.11 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt

# 2. Tải dataset CC BY 4.0, lọc tập SHWD đồng nhất và chia train/val/test theo nguồn
.venv/bin/python src/prepare_dataset.py
.venv/bin/python src/visualize_labels.py --split test --output docs/label-check-test.jpg

# 3. Chạy thử nghiệm so sánh và lưu mô hình tốt nhất -> models/final.pt & docs/train-log.csv
.venv/bin/python src/train.py --imgsz 256 --epochs 20 --seed 0 --exp-name exp_imgsz256
.venv/bin/python src/train.py --imgsz 320 --epochs 20 --seed 0 --exp-name exp_imgsz320 --save-final

# 4. Quét ngưỡng trên val -> models/conf.txt
.venv/bin/python src/select_threshold.py --imgsz 320

# 5. Đo 1 lần trên test -> docs/test-metrics.txt và docs/errors/
.venv/bin/python src/evaluate_test.py --imgsz 320

# 6. Export ONNX -> docs/model/final.onnx và đối chiếu với PyTorch
.venv/bin/python src/export_onnx.py --imgsz 320 --verify

# 7. Mở app web .html demo cục bộ tại http://localhost:8000
python3 -m http.server 8000 --directory docs

# 8. Kiểm định định dạng nộp bài
python3 verify.py
```

- Đường dẫn chính tính từ gốc repo: dữ liệu cấu hình [`dataset/data.yaml`](dataset/data.yaml) & [`dataset/manifest.csv`](dataset/manifest.csv); trọng số PyTorch [`models/final.pt`](models/final.pt); ngưỡng tối ưu [`models/conf.txt`](models/conf.txt); trọng số ONNX [`docs/model/final.onnx`](docs/model/final.onnx); web app [`docs/index.html`](docs/index.html).
