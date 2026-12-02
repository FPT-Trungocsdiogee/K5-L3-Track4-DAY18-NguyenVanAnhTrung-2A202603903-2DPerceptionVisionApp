# Đọc số ngôn ngữ kí hiệu (ASL 0–9)

## 1. Ý tưởng
App chuyển số từ ngôn ngữ kí hiệu (chữ số 0–9 theo ASL, một bàn tay) thành chữ số trên màn hình, cho người bình thường muốn giao tiếp với người khiếm thính. Người dùng giơ tay trước webcam hoặc tải ảnh lên, app hiện chữ số đọc được. App dùng được khi **recall trung bình các class (macro recall) ≥ 0.75 trên dữ liệu chưa thấy**, và mỗi chữ số nên có recall ≥ 0.75 để không có số nào gần như không đọc được.

## 2. Dữ liệu (data card)
Link dataset được sử dụng: https://drive.google.com/file/d/1p4fxA0_MakxLnkdiqlZh7QHy9WTTAImb/view?usp=drive_link

**Train / val: phần tải về.** Bộ [Sign Language Digits Dataset](https://github.com/ardamavi/Sign-Language-Digits-Dataset) của học sinh trường Ayrancı Anadolu (Ankara, Thổ Nhĩ Kỳ), do Zeynep Dikle và Arda Mavi thực hiện. Giấy phép Apache 2.0. Trích dẫn: Mavi, A. (2020), arXiv:2011.08927. Bộ có 2062 ảnh RGB 100 × 100, 10 class (chữ số 0–9), chụp từ 218 học sinh, bàn tay dựng đứng trên nền tường trắng; 3 ảnh class 7 có kích thước gốc 3024 × 3024 đã được đổi về 100 × 100. Nhãn là tên thư mục class do tác giả gán; mình không gán lại và chưa rà từng ảnh.

**Chia train / val (80 / 20, chia theo nguồn, seed 42):**
- Nguồn ở đây là một học sinh. Các ảnh của cùng một học sinh gần giống nhau về người, nền và ánh sáng, nên chia ngẫu nhiên theo ảnh sẽ làm val có "anh em" nằm trong train. Vì vậy mọi ảnh của một học sinh nằm cùng một split.
- Repo gốc không có mã học sinh. Mình khôi phục phiên chụp từ số trong tên file: ảnh của một học sinh có số liền nhau và đi theo thứ tự chữ số 0 → 9, nên mỗi lần chữ số không tăng là bắt đầu một phiên mới. Cách này ra 220 phiên cho 218 học sinh, nên vẫn có khả năng nhỏ một học sinh bị tách vào hai split.
- Kết quả: 1650 ảnh train / 177 nguồn, 412 ảnh val / 43 nguồn. File được đổi tên `nguonNNN_IMG_xxxx.jpg` (NNN là nguồn), nên có thể kiểm tra không nguồn nào nằm ở cả hai split.
- Chia trước khi augmentation; chỉ augment trên train.

**Train: phần tự chụp (`data/train/homemade/`).** 80 ảnh, 8 ảnh mỗi chữ số, chụp bằng điện thoại trên lớp ngày 02/12/2026, một bàn tay, nền bàn học trắng, cả mặt lòng bàn tay và mu bàn tay, đổi về 100 × 100. Nhãn là tên thư mục; mỗi ảnh đã được rà bằng mắt so với ảnh mẫu của bộ GitHub (lúc rà phát hiện 8 ảnh của chữ số 8 bị chép nhầm vào thư mục 7 và đã xóa). Phần này được đưa vào train để model thấy thêm một người và mu bàn tay; nó không nằm trong val hay test.

**Test: dữ liệu tải về, chỉ dùng để đo (`data/test/`).** Bộ [American Sign Language Digit Dataset](https://www.kaggle.com/datasets/rayeed045/american-sign-language-digit-dataset) (S M Rayeed, giấy phép CC0), tác giả ghi nguồn tham khảo là bộ ảnh của Barczak và cộng sự (Massey University). Dùng 5000 ảnh gốc ("Input Images", 500 ảnh mỗi chữ số, bàn tay trên nền đen), đổi từ 400 × 400 về 100 × 100. Không dùng "Output Images" (cùng ảnh gốc vẽ thêm điểm khớp tay của MediaPipe). Nguồn và thay đổi ghi ở `data/test/SOURCE.md`; `data/test/manifest.csv` ghi đường dẫn gốc của từng ảnh. Bộ này khác train/val về người, nền (đen thay vì trắng) và góc tay (thường nghiêng 30–45°). Nhãn là tên thư mục do tác giả gán; mình đã xem 6 ảnh mẫu mỗi class (60 ảnh) và thấy khớp với ký hiệu của bộ train, nhưng chưa rà hết 5000 ảnh. Hạn chế: ít người (bộ Massey có 5 người), một bối cảnh chụp, các ảnh liền số gần như giống hệt, nên 5000 ảnh không phải 5000 mẫu độc lập.

**Riêng tư:** ảnh tải về chỉ có bàn tay và đã được công bố công khai kèm giấy phép. Ảnh tự chụp chỉ có bàn tay của mình, không có khuôn mặt.

## 3. Model và train
- **Bài toán:** phân loại ảnh, 10 class (chữ số 0–9).
- **Model:** SqueezeNet (v1.1, pretrained ImageNet, `imagePretrainedNetwork("squeezenet")`). Thay lớp `conv10` (1000 class) bằng conv 1 × 1 ra 10 class, learn-rate factor 10 cho lớp mới; các lớp khác fine-tune với learn rate gốc. Chọn SqueezeNet vì nhỏ, nhẹ (≈ 0.7 triệu tham số, file trọng số 3.5 MB), train nhanh trên laptop và chạy được trên CPU trong app (≈ 37 ms/ảnh bằng NumPy).
- **Cấu hình:** Adam, learning rate 1e-4 cố định, 30 epoch, mini-batch 25, input 227 × 227 × 3, chuẩn hoá zero-center (trừ ảnh trung bình ImageNet). 
- **Chọn checkpoint:** `OutputNetwork="best-validation"` (loss val thấp nhất) → iteration 1932 (epoch 28), val loss 0.0017, val accuracy 100%. Không dùng test để chọn.
- **Nơi train:** MATLAB R2025a, GPU NVIDIA GeForce RTX 4060 Laptop, ngày 02/12/2026 từ 16:39:59 đến 16:41:56 (≈ 2 phút, 2070 iteration).
- **Log:** `docs/training_log.md` (tóm tắt), `docs/training_epochs.csv` (theo epoch), `docs/training_history.csv` (từng iteration), `docs/training_curves.png`.
- **Trọng số:** `matlab_model/SqueezeNet_Results/SqueezeNet_Backup.mat` (dlnetwork) và `Class_Info.mat` (tên class, kích thước input).

![Đường cong train](docs/training_curves.png)

Val accuracy đạt 99–100% từ epoch 6, nên val (cùng nguồn dữ liệu với train) gần như không còn phân biệt được các checkpoint. Con số đáng tin để biết app có dùng được ngoài đời hay không là kết quả trên test ở mục 4.

## 4. Đo trung thực
Kết quả test: Macro recall = 0.8166

- **Tập test:** 5000 ảnh `data/test/` (500 ảnh mỗi chữ số). Quy tắc dự đoán: lấy class có xác suất cao nhất (argmax), không dùng ngưỡng.
- **Nguồn số liệu:** mọi con số trong mục này là output của mục 7 (*Test evaluation*) trong `trainning_squeezenet.mlx` (MATLAB, hàm `evaluateModel`).
- **Log:** `docs/training_log.md` (mục *Test result*); `matlab_model/SqueezeNet_Results/Test_Results.mat` (`testResults`: confusion matrix, chỉ số theo class, xác suất của từng ảnh).

**Chỉ số tổng (MATLAB):**

| Chỉ số | Macro | Weighted |
|---|---|---|
| Precision | 0.8612 | 0.8612 |
| Recall | 0.8166 | 0.8166 |
| Specificity | 0.9796 | 0.9796 |
| F1-score | 0.8189 | 0.8189 |

Overall accuracy = 0.8166 (81.66%), tức 4083/5000 ảnh đúng. Vì mỗi class có đúng 500 ảnh, macro và weighted bằng nhau, và accuracy bằng macro recall.

**Theo từng chữ số (MATLAB):**

| Chữ số | Precision | Recall | Specificity | F1-score | Support |
|---|---|---|---|---|---|
| 0 | 0.9881 | 1.0000 | 0.9987 | 0.9940 | 500 |
| 1 | 0.7298 | 0.9940 | 0.9591 | 0.8417 | 500 |
| 2 | 0.8747 | 0.6700 | 0.9893 | 0.7588 | 500 |
| 3 | 0.8291 | 0.8540 | 0.9804 | 0.8414 | 500 |
| 4 | 0.9972 | 0.7240 | 0.9998 | 0.8389 | 500 |
| 5 | 0.9551 | 0.9360 | 0.9951 | 0.9455 | 500 |
| 6 | 0.8182 | 0.7200 | 0.9822 | 0.7660 | 500 |
| 7 | 0.9345 | 0.5420 | 0.9958 | 0.6861 | 500 |
| 8 | 0.5216 | 0.9920 | 0.8989 | 0.6837 | 500 |
| 9 | 0.9633 | 0.7340 | 0.9969 | 0.8331 | 500 |

**Confusion matrix (MATLAB; hàng = nhãn đúng, cột = dự đoán):**

| Đúng \ Đoán | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | **500** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 1 | **497** | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 1 | 114 | **335** | 4 | 0 | 0 | 14 | 8 | 24 | 0 |
| 3 | 0 | 31 | 1 | **427** | 0 | 0 | 0 | 0 | 40 | 1 |
| 4 | 0 | 0 | 0 | 13 | **362** | 22 | 34 | 4 | 55 | 10 |
| 5 | 0 | 0 | 0 | 29 | 0 | **468** | 0 | 0 | 3 | 0 |
| 6 | 4 | 37 | 41 | 30 | 1 | 0 | **360** | 7 | 17 | 3 |
| 7 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | **271** | 225 | 0 |
| 8 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | **496** | 0 |
| 9 | 0 | 2 | 4 | 4 | 0 | 0 | 32 | 0 | 91 | **367** |

**Đạt mục tiêu chưa?** Macro recall 0.8166 ≥ 0.75 nên đạt mục tiêu chung, nhưng **5 chữ số dưới 0.75**: 7 (0.542), 2 (0.670), 6 (0.720), 4 (0.724), 9 (0.734). Chữ số 0, 1, 5, 8 đọc tốt (recall ≥ 0.936).

Model đoán "8" quá nhiều: 951 ảnh bị đoán là 8 nhưng chỉ 496 ảnh đúng (precision 0.5216, specificity 0.8989, thấp nhất trong 10 class). Các ảnh bị đọc thành 8 gồm 225 ảnh số 7, 91 ảnh số 9, 55 ảnh số 4, 40 ảnh số 3, 24 ảnh số 2 và 17 ảnh số 6. Tương tự, "1" bị đoán thừa (precision 0.7298), chủ yếu do 114 ảnh số 2, 37 ảnh số 6 và 31 ảnh số 3.

**Kiểm tra chéo bằng code của app (không thay số MATLAB ở trên):** `python evaluate.py` chạy model NumPy của app trên cùng 5000 ảnh, ra accuracy 0.8168 và cùng dự đoán với MATLAB ở 4984/5000 ảnh (16 ảnh khác do cách resize ảnh hơi khác). Log: `docs/test-metrics-python.txt`, `docs/test-errors-python.csv`.

**Phân tích lỗi** (ảnh trong `docs/errors/`; mỗi hàng của hình dưới: ảnh test bị sai, ảnh train của nhãn đúng, ảnh train của nhãn bị đoán). Cả 6 ảnh ví dụ đều bị MATLAB đoán sai đúng như ghi, với xác suất 0.997–1.000 (kiểm tra trong `Test_Results.mat`):

![Ảnh lỗi so với ảnh train](docs/errors_sheet.png)

1. **7 → 8 (225/500 ảnh số 7), ví dụ `docs/errors/true7_pred8_1.00_kaggle7_080.jpg`.** 7 và 8 chỉ khác nhau ở ngón nào chạm ngón cái (áp út hay giữa). Ảnh test nghiêng ~45° và chụp mặt lòng bàn tay, ba ngón còn lại toả ra, nên chi tiết phân biệt chỉ còn vài pixel ở ảnh 100 × 100. Model đoán 8 với xác suất ~1.00, tức là sai một cách tự tin.
2. **2 → 1 (114/500 ảnh số 2), ví dụ `docs/errors/true2_pred1_1.00_kaggle2_236.jpg`.** Trong ảnh test, hai ngón chữ V nghiêng gần như chồng lên nhau theo hướng nhìn, nên trông như một ngón. Ở train, số 2 luôn dựng đứng với hai ngón tách rõ.
3. **9 → 8 (91/500 ảnh số 9), ví dụ `docs/errors/true9_pred8_1.00_kaggle9_183.jpg`.** Số 9 là ngón trỏ chạm ngón cái; ở ảnh test bàn tay nằm gần ngang, vòng tròn ngón trỏ–ngón cái nằm ở góc dưới và bị cắt sát mép, nên model chỉ thấy "ba ngón duỗi" giống 7/8.
4. **4 → 8 (55/500), ví dụ `docs/errors/true4_pred8_1.00_kaggle4_413.jpg`:** ngón cái gập vào lòng bàn tay bị che, nghiêng 45°, nên số ngón duỗi trông không rõ.
5. **6 → 2 (41/500), ví dụ `docs/errors/true6_pred2_1.00_kaggle6_422.jpg`:** ngón út chạm ngón cái ở số 6 bị khuất sau các ngón khác ở góc chụp này.

**Nguyên nhân chung:** test khác train ở ba điểm cùng lúc: nền đen thay vì trắng, bàn tay nghiêng 30–45° (augmentation chỉ xoay ±10°), và thường là mặt lòng bàn tay. Lỗi tập trung ở các cặp chữ số chỉ khác nhau một ngón nhỏ. Hạn chế của phép đo: test chỉ có ít người và một bối cảnh, ảnh liền số gần giống nhau, nên khoảng tin cậy thực tế rộng hơn so với 5000 ảnh.

## 5. App
`app.py` dùng model ở `squeezenet_numpy.py`: SqueezeNet viết lại bằng NumPy, đọc trực tiếp trọng số từ `matlab_model/SqueezeNet_Results/`(Hỗ trợ bởi Claude Code)

- **Webcam liên tục** (tab đầu của web app, hoặc `python app.py --webcam` với cửa sổ OpenCV): mỗi khung hình được phân loại; app **chỉ hiện chữ số khi cùng một chữ số có xác suất ≥ 0.5 trên 5 khung hình liên tiếp**, để số không chớp theo từng frame. Khi tay rời khung hoặc model không chắc trong 5 khung, app hiện "—". Ngưỡng 0.5 và N = 5 là giá trị mặc định, chưa được chọn trên val; đổi được bằng biến môi trường `CONF_THRESHOLD`, `STABLE_FRAMES`.
- **Ảnh** (tab thứ hai): tải ảnh hoặc chụp một khung, app hiện 3 chữ số có xác suất cao nhất. Nút "Hỏi Gemini" gửi ảnh và dự đoán của model cho Gemini để có ý kiến thứ hai khi model không chắc.
- **Dòng lệnh:** `python app.py --image <ảnh>` in chữ số và xác suất.

Demo: docs/demo/

Link thử nghiệm:  https://anhtrungvatvavoiday18.ai.studio
## 6. Thử nghiệm thêm (tuỳ chọn)
Đã có một số cải tiến nhỏ, như bổ sung "BatchNormalization=auto", nhưng accuracy có xu hướng giảm xuống

Thử nghiệm thêm với GoogLeNet được kết quả như sau:

- **Cấu hình (`trainning_googlenet.mlx`):** GoogLeNet với trọng số khởi tạo từ `matlab_model/GoogLeNet.mat`, lớp phân loại cuối đổi thành 10 class; Adam, learning rate 1e-4, 30 epoch, mini-batch 35, input 227 × 227 × 3, augmentation giống mục 3. SqueezeNet ở mục 3 dùng mini-batch 25.
- **Dữ liệu:** cùng cách chia như trên (1730 ảnh train, 412 ảnh val), đo trên cùng 5000 ảnh test (Kaggle ASL digits, 500 ảnh mỗi chữ số), lấy class có xác suất cao nhất.
- **Nguồn số liệu:** output MATLAB của `evaluateModel`; kết quả lưu ở `matlab_model/GoogLeNet/Test_Results.mat`.

**Chỉ số tổng, so với SqueezeNet ở mục 4:**

| Chỉ số (macro) | SqueezeNet | GoogLeNet | Chênh lệch |
|---|---|---|---|
| Accuracy | 0.8166 | **0.8730** | +0.0564 |
| Precision | 0.8612 | **0.8948** | +0.0336 |
| Recall | 0.8166 | **0.8730** | +0.0564 |
| Specificity | 0.9796 | **0.9859** | +0.0063 |
| F1-score | 0.8189 | **0.8762** | +0.0573 |

GoogLeNet đúng 4365/5000 ảnh, nhiều hơn SqueezeNet 282 ảnh. Vì mỗi class có đúng 500 ảnh, macro và weighted bằng nhau.

**Theo từng chữ số (GoogLeNet):**

| Chữ số | Precision | Recall | Specificity | F1-score | Support | Recall của SqueezeNet |
|---|---|---|---|---|---|---|
| 0 | 0.9542 | 1.0000 | 0.9947 | 0.9766 | 500 | 1.0000 |
| 1 | 0.9934 | 0.8980 | 0.9993 | 0.9433 | 500 | 0.9940 |
| 2 | 0.8037 | 0.9500 | 0.9742 | 0.8708 | 500 | 0.6700 |
| 3 | 0.8767 | 0.9240 | 0.9856 | 0.8997 | 500 | 0.8540 |
| 4 | 0.9873 | 0.7780 | 0.9989 | 0.8702 | 500 | 0.7240 |
| 5 | 1.0000 | 0.9080 | 1.0000 | 0.9518 | 500 | 0.9360 |
| 6 | 0.6052 | 0.9380 | 0.9320 | 0.7357 | 500 | 0.7200 |
| 7 | 0.9245 | 0.7840 | 0.9929 | 0.8485 | 500 | 0.5420 |
| 8 | 0.9161 | 0.8300 | 0.9916 | 0.8709 | 500 | 0.9920 |
| 9 | 0.8867 | 0.7200 | 0.9898 | 0.7947 | 500 | 0.7340 |

**Confusion matrix (GoogLeNet; hàng = nhãn đúng, cột = dự đoán):**

| Đúng \ Đoán | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | **500** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 16 | **449** | 35 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 0 | 3 | **475** | 6 | 0 | 0 | 9 | 7 | 0 | 0 |
| 3 | 0 | 0 | 23 | **462** | 0 | 0 | 10 | 0 | 0 | 5 |
| 4 | 0 | 0 | 0 | 0 | **389** | 0 | 101 | 0 | 0 | 10 |
| 5 | 0 | 0 | 0 | 38 | 0 | **454** | 5 | 0 | 0 | 3 |
| 6 | 0 | 0 | 17 | 2 | 0 | 0 | **469** | 2 | 0 | 10 |
| 7 | 0 | 0 | 41 | 0 | 0 | 0 | 29 | **392** | 38 | 0 |
| 8 | 1 | 0 | 0 | 14 | 0 | 0 | 29 | 23 | **415** | 18 |
| 9 | 7 | 0 | 0 | 5 | 5 | 0 | 123 | 0 | 0 | **360** |

**Nhận xét:**
- Chỉ còn **chữ số 9 có recall dưới 0.75** (0.720), so với 5 chữ số ở SqueezeNet. Macro recall 0.8730 vẫn đạt mục tiêu ≥ 0.75.
- Cải thiện mạnh nhất ở 2 (0.670 → 0.950), 7 (0.542 → 0.784) và 6 (0.720 → 0.938). Lỗi 7 → 8 giảm từ 225 còn 38 ảnh, lỗi 2 → 1 giảm từ 114 còn 3 ảnh.
- Một số chữ số kém đi: 8 (0.992 → 0.830), 1 (0.994 → 0.898), 5 (0.936 → 0.908) và 9 (0.734 → 0.720).
- Lỗi chuyển sang đoán thừa "6": 775 ảnh bị đoán là 6 nhưng chỉ 469 ảnh đúng (precision 0.6052). Nhiều nhất là 123 ảnh số 9 và 101 ảnh số 4.
- GoogLeNet nặng hơn: file trọng số khoảng 24 MB so với 3.5 MB của SqueezeNet. App hiện vẫn dùng SqueezeNet.
- Hai model được so sánh trên chính tập test. Nếu chọn model cho app dựa trên bảng này thì con số test không còn là phép đo độc lập, nên cần một tập test mới để đo lại.


## 7. Hạn chế và bước tiếp
**App sẽ hỏng ở đâu ngoài đời:**
- Bàn tay nghiêng nhiều, nền tối hoặc rối, hoặc quay mặt lòng bàn tay về camera: đây chính là các trường hợp làm recall của 2, 4, 6, 7, 9 rơi xuống 0.54–0.73 trên test.
- Model đoán "8" quá dễ, và sai với xác suất ~1.00, nên ngưỡng xác suất không chặn được các lỗi này.
- App phân loại cả khung hình, không tìm bàn tay trước: tay nhỏ trong khung, nhiều tay, hoặc mặt người lọt vào khung đều làm kết quả kém.
- Val lấy cùng nguồn với train (đạt 100%), nên không báo trước được các lỗi trên; ngưỡng và N khung hình cũng chưa được chọn trên dữ liệu giống thực tế.

**Nếu có thêm một tuần:**
1. Tự chụp thêm dữ liệu có nhiều người, nhiều nền (tối, rối) và nhiều góc nghiêng, và lấy một phần làm val khác nguồn với train, để val phản ánh được lỗi ngoài đời.
2. Cắt vùng bàn tay bằng detector có sẵn (ví dụ MediaPipe Hands) trước khi phân loại, để giảm ảnh hưởng của nền và vị trí tay.
3. Chọn ngưỡng xác suất và số khung hình N trên val mới theo cái giá của lỗi (đọc sai số tệ hơn là chờ thêm), rồi đo lại một lần trên test.
4. So sánh SqueezeNet và GoogLeNet, từ đó phát triển thêm các mạng chuyên biệt cho bài toán. 

## 8. Cách chạy lại
Chạy từ gốc repo.

**Cài (Python 3.10–3.13; trên Python 3.15 `h5py` chưa cài được):**
```powershell
py -3.13 -m venv "$env:TEMP\ai20k-day18"
$LabPython = "$env:TEMP\ai20k-day18\Scripts\python.exe"
& $LabPython -m pip install -r requirements.txt
```

**Train (MATLAB R2024a trở lên, cần Deep Learning Toolbox và add-on "Deep Learning Toolbox Model for SqueezeNet Network"):** mở `trainning_squeezenet.mlx`, sửa `projectRoot` ở mục 1 thành đường dẫn repo trên máy, rồi Run All. Dữ liệu đọc từ `data/train/from_github`, `data/train/homemade`, `data/val`, `data/test`. Script ghi trọng số vào `matlab_model/SqueezeNet_Results/` và log vào `docs/`.

**Đo trên test bằng code của app:**
```powershell
& $LabPython evaluate.py
```
Ghi `docs/test-metrics-python.txt`, `docs/test-errors-python.csv` và ảnh lỗi trong `docs/errors/`.

**Chạy app:**
```powershell
& $LabPython app.py                    # web app: webcam liên tục + ảnh
& $LabPython app.py --webcam           # cửa sổ OpenCV, đọc camera liên tục (q để thoát)
& $LabPython app.py --image data/test/3/kaggle3_001.jpg
```
Trọng số: `matlab_model/SqueezeNet_Results/SqueezeNet_Backup.mat` và `Class_Info.mat`. Ngưỡng: `CONF_THRESHOLD` (mặc định 0.5), `STABLE_FRAMES` (mặc định 5). 
