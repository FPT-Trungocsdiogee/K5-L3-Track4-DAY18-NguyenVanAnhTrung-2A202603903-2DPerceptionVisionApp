# <Tên app của bạn>

> Giữ đủ 8 tiêu đề. Viết ít nhất 10 từ ở mỗi mục bắt buộc, rồi xóa các dòng gợi ý. Mục 6 có thể để trống nội dung.

## 1. Ý tưởng
> App làm gì, cho ai, ở đâu? Con số nào trên dữ liệu chưa thấy cho biết app dùng được (ví dụ: recall ≥ 0.8)?

## 2. Dữ liệu (data card)
> Nguồn: chụp/quay ở đâu, khi nào; bao nhiêu ảnh, từ bao nhiêu nguồn. Phần nào tự làm, phần nào tải về? Gán nhãn bằng gì (tay, auto-label + sửa...),
> mất bao lâu, soát thế nào. Chia train / val / test ra sao, vì sao không rò rỉ. License, riêng tư (đồng ý, làm mờ).

## 3. Model và train
> Ghi bài toán, mô hình, cấu hình và lý do chọn. Ghi nơi train, thời gian và đường dẫn log Coach mở được, chẳng hạn `docs/train-log.csv`.

## 4. Đo trung thực
> Ghi một dòng theo mẫu `Kết quả test: Accuracy = 0.87`. Dùng chỉ số và giá trị của bạn. Ghi số ảnh test, ngưỡng nếu có và đường dẫn log, chẳng hạn `docs/test-metrics.txt`.
>
> Kèm ảnh và giải thích cho ít nhất ba lỗi thật nếu tập test có đủ. Nếu có dưới ba lỗi, ghi số lỗi và phân tích toàn bộ lỗi thấy được. Nếu không có lỗi, ghi rõ và nêu giới hạn của tập test.

## 5. App
`app.py` dùng model ở `squeezenet_numpy.py`: SqueezeNet viết lại bằng NumPy, đọc trực tiếp trọng số từ `matlab_model/SqueezeNet_Results/`(Hỗ trợ bởi Claude Code)

- **Webcam liên tục** (tab đầu của web app, hoặc `python app.py --webcam` với cửa sổ OpenCV): mỗi khung hình được phân loại; app **chỉ hiện chữ số khi cùng một chữ số có xác suất ≥ 0.5 trên 5 khung hình liên tiếp**, để số không chớp theo từng frame. Khi tay rời khung hoặc model không chắc trong 5 khung, app hiện "—". Ngưỡng 0.5 và N = 5 là giá trị mặc định, chưa được chọn trên val; đổi được bằng biến môi trường `CONF_THRESHOLD`, `STABLE_FRAMES`.
- **Ảnh** (tab thứ hai): tải ảnh hoặc chụp một khung, app hiện 3 chữ số có xác suất cao nhất. Nút "Hỏi Gemini" gửi ảnh và dự đoán của model cho Gemini để có ý kiến thứ hai khi model không chắc(sẽ được phát triển sau)
- **Dòng lệnh:** `python app.py --image <ảnh>` in chữ số và xác suất.

Demo: docs/demo/
Link thử nghiệm: https://anhtrungvatvavoiday18.ai.studio
## 6. Thử nghiệm thêm (tuỳ chọn)
> Ghi điều đã thay đổi và kết quả trên cùng tập val. Nếu báo thêm baseline zero-shot, ghi cấu hình của cả hai đã chốt trên val và kết quả đo trên cùng tập test.

## 7. Hạn chế và bước tiếp
> App sẽ hỏng ở đâu ngoài đời? Nếu có thêm một tuần, bạn làm gì?

## 8. Cách chạy lại
> Ghi lệnh cài, train, đo và chạy app từ gốc repo. Ghi đường dẫn dữ liệu, trọng số và cấu hình ngưỡng theo gốc repo. Nếu tệp lưu ở ngoài Git, ghi link và vị trí cần đặt sau khi tải.
