# Plan: dựng khung báo cáo LaTeX "Phân loại rác tại nguồn từ ảnh"

## Context
- Bài tập lớn được định hướng lại thành **phân loại rác tại nguồn** (đây là mục tiêu chính, không phải hướng phát triển).
- Thư mục `report/` hiện chứa template HCMUT kèm báo cáo mẫu "Dự đoán mức thu nhập". Thư mục này **chưa được git theo dõi**, nên ghi đè thì không lấy lại được.
- Việc cần làm bây giờ: **dựng khung báo cáo** theo đúng cách tổ chức của mẫu. Mỗi file `.tex` chỉ có tiêu đề chương/mục và comment hướng dẫn cần viết gì.
- Phần nội dung về phân loại rác tại nguồn **người dùng tự viết sau**. Mình chỉ để chỗ trống kèm `% TODO`.
- Nguồn nội dung cho các comment hướng dẫn: notebook 01–06 và phần final test của notebook 08 (mục 8.1–8.3). Không dùng notebook 07. Không có câu hỏi nghiên cứu, không có phụ lục.

## Các bước thực hiện

**1. Giữ lại báo cáo mẫu (không xóa)**
- Chuyển các thư mục `report/Chương 1/` … `report/Chương 6/` hiện tại sang `report/mau_thu_nhap/` để vẫn tham khảo được giọng văn và cách trình bày bảng/hình.

**2. Tạo khung chương mới** trong `report/Chương N/`
- Mỗi chương gồm một file `Chương N.tex` (`\chapter{...}` và các dòng `\input{...}`) cùng các file mục con.
- Mỗi file mục con chứa `\section`/`\subsection` và các dòng `% ` hướng dẫn: cần nêu ý gì, lấy số liệu và hình từ notebook nào.
- Chỗ cần đặt hình hoặc bảng thì để khung `figure`/`table` được comment sẵn, ghi tên file hình cần xuất.
- Tạo thư mục `pic/` rỗng trong mỗi chương.

**3. Sửa `report/thesisdemo.tex`**
- Đổi `\title{Dự đoán mức thu nhập}` thành `\title{Phân loại rác thải tại nguồn từ ảnh}`.
- `\crname`, danh sách thành viên, giảng viên, lớp, nhóm, thời gian, bảng phân công, link GitHub: giữ nguyên, thêm comment `% TODO: cập nhật` (mình không biết thông tin của nhóm hiện tại).
- Thêm `\input{Chương 7/Chương 7.tex}`.

**4. Sửa `report/refs.bib`**
- Bỏ entry mẫu `ma2016`.
- Thêm 8 entry:
  - đặc trưng thủ công: HOG (Dalal & Triggs, 2005), SIFT (Lowe, 2004), BoVW (Csurka et al., 2004), LBP (Ojala et al., 2002);
  - mạng học sâu: ResNet (He et al., 2016), EfficientNet (Tan & Le, 2019), ViT (Dosovitskiy et al., 2021);
  - Luật Bảo vệ môi trường 2020.

---

## Quy ước viết (ghi vào comment đầu mỗi chương để cả nhóm theo)
- **Mở và kết chương:** mở bằng 2–3 câu nêu chương làm gì; kết bằng 1 đoạn tóm tắt và câu dẫn sang chương sau.
- **Trình bày một phương pháp** (khoảng nửa trang): ý tưởng → cách tính (tối đa 1 công thức hoặc 1 hình) → cấu hình dùng trong đề tài → ưu/nhược, kèm trích dẫn nếu có trong `refs.bib`.
- **Trình bày một thí nghiệm:** mục đích → thiết lập → kết quả (1 bảng hoặc 1 hình) → nhận xét bằng số cụ thể → kết luận cho bước sau.
- **Số liệu:**
  - macro-F1 là chỉ số chính, ghi 4 chữ số; kết quả CV ghi `mean ± std`;
  - kết quả trên final test ghi kèm CI 95%;
  - tên lớp viết bằng `\texttt{}`; bảng dùng `booktabs`.
- **Thuật ngữ:** development, final test, fold, OOF, macro-F1, embedding, đặc trưng thủ công / đặc trưng học sâu. Định nghĩa một lần ở 3.6.

## Khung mục lục và nội dung comment hướng dẫn

### Chương 1. Giới thiệu đề tài
- **1.1 Giới thiệu bài toán phân loại rác tại nguồn**: `% TODO (người dùng tự viết)`
- **1.2 Mục tiêu của bài tập lớn**: 1 câu mục tiêu tổng quát, rồi 4 mục con:
  - **Xây dựng pipeline học máy hoàn chỉnh:** từ ảnh thô qua EDA, làm sạch, chia tập, trích đặc trưng, huấn luyện, tinh chỉnh, đến đánh giá.
  - **So sánh nhiều mô hình trên cùng nền dữ liệu:** HOG/SIFT-BoVW + LR, SVM, RF; ResNet-50/EfficientNet-B0/ViT-B/16 + LR, LinearSVC, RF; cùng 5 fold và cùng chỉ số macro-F1.
  - **Phân tích tác động của tiền xử lý và biểu diễn dữ liệu:** đặc trưng xám so với có màu; giảm chiều PCA.
  - **Đánh giá tính phù hợp của học sâu trên dữ liệu ảnh:** mức vượt trội so với truyền thống và chi phí đi kèm.
  - Phần liên hệ với mục tiêu phân loại rác tại nguồn: `% TODO`.

### Chương 2. Dữ liệu và phân tích khám phá dữ liệu (notebook 01)
- **2.1 Tổng quan bộ dữ liệu**
  - Nguồn Kaggle, hai phiên bản (15 467 và 15 870 ảnh), 12 lớp.
  - `% TODO`: bảng ánh xạ 12 lớp vào các nhóm rác tại nguồn.
- **2.2 Chất lượng dữ liệu**
  - 0 ảnh lỗi, 113 ảnh RGBA/P.
  - 70 nhãn đã được sửa (hình ma trận sửa nhãn).
  - 2 nhóm ảnh trùng MD5 nhưng khác nhãn.
- **2.3 Phân bố lớp**
  - Hình bar chart; `clothes` 33%, tỷ lệ lệch 8.54.
  - Hệ quả: dùng macro-F1 và chia phân tầng.
- **2.4 Kích thước ảnh và nguồn ảnh**
  - Histogram kích thước và bảng chéo kích thước × lớp.
  - Kích thước gắn với lớp.
- **2.5 Màu sắc và nền ảnh**
  - Độ sáng theo lớp; ba lớp thủy tinh phân biệt bằng màu.
- **2.6 Nhận xét rút ra từ giai đoạn EDA**
  - Một đoạn tóm các nhận xét, mỗi nhận xét dẫn đến quyết định nào ở chương sau.

### Chương 3. Tiền xử lý dữ liệu và chiến lược đánh giá (notebook 02, đầu 05/06)
- **3.1 Mục tiêu và nguyên tắc:** chống rò rỉ, chỉ fit trên train, final test chỉ mở một lần.
- **3.2 Làm sạch dữ liệu:** chuyển về RGB; loại 4 ảnh trùng trước khi chia tập.
- **3.3 Chia tập dữ liệu:** development 12 692 / final test 3 174, phân tầng; bảng kiểm tra phân bố.
- **3.4 Chuẩn hóa ảnh đầu vào:** resize cạnh ngắn rồi center crop 224, không kéo giãn; mean/std ImageNet.
- **3.5 Xử lý mất cân bằng lớp:** `class_weight="balanced"`; ghi rõ 05 có dùng, 06 không dùng.
- **3.6 Chiến lược đánh giá**
  - 5-fold stratified CV; macro-F1 và các chỉ số phụ.
  - OOF để vẽ confusion matrix.
  - Nested CV ở nhánh học sâu.
  - Final test kèm CI 95% và McNemar.
  - Định nghĩa thuật ngữ.

### Chương 4. Pipeline học máy truyền thống (notebook 03, 05)
- **4.1 Trích xuất đặc trưng**
  - HOG, SIFT-BoVW, color histogram/moments, LBP, theo mẫu trình bày phương pháp.
  - Bảng tổng hợp số chiều.
- **4.2 Huấn luyện mô hình baseline và đánh giá sơ bộ**
  - Giới thiệu ngắn Dummy, LR, SVM, RF.
  - Bảng baseline; HOG overfit (train F1 = 1.0).
- **4.3 Tinh chỉnh siêu tham số**
  - Lưới log-scale, mở rộng khi đỉnh ở biên.
  - 1 bảng kết quả, 1–2 validation curve.
- **4.4 So sánh và lựa chọn mô hình**
  - Bảng 6 tổ hợp: SIFT + SVM RBF đạt 0.572.
  - PCA viết ngắn.
- **4.5 Phân tích lỗi**
  - Confusion matrix OOF.
  - Các lớp thủy tinh nhầm nhau; thí nghiệm `hog_color` (0.395 → 0.504).

### Chương 5. Pipeline học sâu (notebook 04, 06)
- **5.1 Giới thiệu tổng quan:** đặc trưng cố định từ mạng pretrain; lý do chọn.
- **5.2 Tiền xử lý cho học sâu:** đóng băng mạng, không augmentation, cache ảnh, giải thích vì sao không rò rỉ.
- **5.3 Các mạng trích đặc trưng:** ResNet-50, EfficientNet-B0, ViT-B/16; hình demo top-5 ImageNet.
- **5.4 Huấn luyện và so sánh 9 tổ hợp:** bảng và hình errorbar; các mô hình tuyến tính khoảng 0.94.
- **5.5 Tinh chỉnh siêu tham số bằng nested CV:** bảng trước/sau tinh chỉnh; PCA viết ngắn.
- **5.6 Phân tích lỗi:** `plastic` ↔ `white-glass`; đối chiếu lỗi giữa hai mô hình.
- Comment nhắc: chạy lại notebook 06 trước khi lấy số liệu.

### Chương 6. So sánh kết quả và phân tích (notebook 08, mục 8.1–8.3)
- **6.1 So sánh giữa pipeline truyền thống và pipeline học sâu**
  - Bảng kết quả trên final test (CV dev, test, CI 95%, accuracy).
  - F1 từng lớp, confusion matrix (`final_cm_vit_lr.png`).
  - McNemar; chốt mô hình tốt nhất.
- **6.2 Ưu và nhược điểm của từng hướng tiếp cận**

### Chương 7. Kết luận
- **7.1 Kết luận:** nhóm đã làm gì, 2–3 con số chính.
- **7.2 Hạn chế:**
  - Dữ liệu không phải ảnh Việt Nam; kích thước và nền gắn với lớp.
  - Chỉ loại trùng bằng MD5.
  - Rò rỉ nhẹ ở từ điển BoVW; chiến lược đánh giá của 05 và 06 chưa thống nhất.
- **7.3 Hướng phát triển:** thu ảnh chụp thật; fine-tune backbone; `% TODO` thêm ý của nhóm.

## Danh sách file tạo/sửa
- **Chuyển:** `report/Chương 1..6/` → `report/mau_thu_nhap/`.
- **Tạo:** `report/Chương N/Chương N.tex` (N = 1..7) và các file mục con, ví dụ:
  - `report/Chương 2/2.1 Tổng quan bộ dữ liệu.tex`
  - `report/Chương 4/4.1 Trích xuất đặc trưng.tex`
- **Sửa:** `report/thesisdemo.tex`, `report/refs.bib`.

## Kiểm tra
- Biên dịch thử `thesisdemo.tex` nếu máy có `xelatex`/`pdflatex` (kiểm tra bằng `which`). Không có thì kiểm tra thủ công rằng mọi `\input` trỏ đúng file đang tồn tại.
- Mục lục sinh ra đủ 7 chương với đúng tên mục như trên.
- Thư mục `report/mau_thu_nhap/` còn nguyên nội dung mẫu.
