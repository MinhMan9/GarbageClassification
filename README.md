# Phân loại rác thải gia dụng từ ảnh

Bài tập lớn môn CO3135 Lập trình cho AI và Khoa học dữ liệu.

## Vấn đề

Từ 31/12/2024, Luật Bảo vệ môi trường 2020 (Điều 75) yêu cầu hộ gia đình phân loại rác sinh hoạt thành 3 nhóm: **tái sử dụng/tái chế**, **thực phẩm**, **rác khác**. Pin và các chất thải nguy hại khác phải để riêng. Trên thực tế, người dân, kể cả sinh viên ở trọ, thường không biết một món đồ thuộc nhóm nào. Đề tài đặt câu hỏi: **một mô hình nhận diện từ ảnh có giúp được việc này không, và đặc trưng học sâu hơn đặc trưng thủ công bao nhiêu?**

**Dữ liệu:** Garbage Classification, 12 lớp (bản *enhanced* có sửa nhãn, Kaggle `huberthamelin/garbage-classification-labels-corrections`), 15 866 ảnh sau khi loại trùng.

## Mạch phân tích (thứ tự notebook = thứ tự trình bày)

| Bước | Notebook | Câu hỏi | Kết quả chính |
|---|---|---|---|
| 1. Hiểu dữ liệu | `01_eda` | Dữ liệu có vấn đề gì? | Lệch lớp (`clothes` 33%); kích thước ảnh và nền gắn với lớp |
| 2. Chuẩn bị | `02_data_prep` | Chia tập thế nào để đánh giá trung thực? | Loại trùng MD5, chia development 80% / final test 20% phân tầng |
| 3. Đặc trưng | `03`, `04` | Biểu diễn ảnh bằng vector thế nào? | Thủ công (HOG, SIFT-BoVW, màu) và học sâu đóng băng (ResNet-50, EfficientNet-B0, ViT-B/16) |
| 4. Mô hình | `05`, `06` | Mô hình nào tốt nhất trên mỗi đặc trưng? | Macro-F1 CV: truyền thống tốt nhất 0.576; học sâu tốt nhất 0.945 |
| 5. Đánh giá cuối | `07_final_evaluation` | Kết quả trên final test? | Bảng dưới đây |

### Kết quả trên final test (3 174 ảnh)

| Đặc trưng | Mô hình | Macro-F1 | Accuracy |
|---|---|---|---|
| ResNet-50 | LinearSVC | **0.956** | 0.968 |
| ViT-B/16 | Logistic Regression | 0.948 | 0.963 |
| EfficientNet-B0 | Logistic Regression (chưa tuning) | 0.942 | 0.959 |
| SIFT-BoVW | PCA-256 + SVM RBF | 0.609 | 0.706 |
| HOG | PCA-128 + SVM RBF | 0.579 | 0.690 |

## Cài đặt

Cần **Python ≥ 3.11** (`hashlib.file_digest` trong `modules/classify.py`).

### Cách 1: Sử dụng `uv` (Khuyên dùng - tốc độ cài cực nhanh)

```bash
# Tạo môi trường ảo
uv venv

# Kích hoạt môi trường ảo:
# macOS/Linux:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

# Cài đặt thư viện
uv pip install -r requirements.txt
```

### Cách 2: Sử dụng `pip` truyền thống

```bash
python -m venv .venv
source .venv/bin/activate  # Trên Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Ứng dụng demo

Tải ảnh lên hoặc chụp bằng webcam, ViT-B/16 + Logistic Regression dự đoán 1 trong 12 lớp rồi gợi ý nhóm phân loại rác tại nguồn. Cần có sẵn `data/processed/` (notebook 02) và `artifacts/results/classify_deep/` (notebook 06).

```bash
streamlit run app/app.py --server.address localhost
```

## Cấu trúc thư mục

```
garbage-classification/
├── README.md
├── requirements.txt
├── config.yaml                        # seed, đường dẫn, tỷ lệ chia, số fold, tham số BoVW (không tự ý sửa)
├── .gitignore
│
├── data/                              # KHÔNG commit
│   ├── raw/                           # ảnh gốc tải từ Kaggle (mỗi lớp một thư mục), do 01_eda tải
│   └── processed/                     # SINH RA bởi 02_data_prep
│       ├── meta.csv                   # đường dẫn, nhãn, md5, cột split = train / val / test
│       ├── label2id.json              # ánh xạ nhãn -> 0..11
│       ├── config.json                # seed, img_size, mean/std, tỷ lệ chia
│       └── class_weights.json         # trọng số lớp tính từ tập train
│
├── modules/                           # hàm dùng chung
│   ├── data_prep.py                   # bỏ trùng, chia tập, transform, lưu data/processed/
│   ├── eda.py                         # hàm phục vụ EDA
│   ├── extract.py                     # trích đặc trưng, lưu/nạp .npy
│   ├── classify.py                    # mô hình LR / SVM / RF, tuning
│   └── evaluation.py                  # CV 5 fold, macro-F1 mean ± std, biểu đồ
│
├── scripts/
│   └── pca_512_ablation.py            # ablation PCA 512 chiều cho 06 (06 tự gọi)
│
├── app/                               # ứng dụng demo: app.py (giao diện), predict.py (dự đoán, ánh xạ nhóm rác)
│
├── notebooks/                         # đánh số theo thứ tự chạy
│   ├── 01_eda.ipynb                   # EDA trên ảnh gốc
│   ├── 02_data_prep.ipynb             # làm sạch, bỏ trùng, chia tập
│   ├── 03_extract_traditional.ipynb   # HOG, SIFT + BoVW
│   ├── 04_extract_deep.ipynb          # ResNet, EfficientNet, ViT
│   ├── 05_classify_traditional.ipynb  # LR, SVM, RF trên HOG, SIFT-BoVW (+ ablation PCA)
│   ├── 06_classify_deep.ipynb         # LR, LinearSVC, RF trên 3 embedding (nested CV)
│   └── 07_final_evaluation.ipynb      # so sánh truyền thống và học sâu trên final test
│
└── artifacts/                         # KHÔNG commit
    ├── features/                      # đặc trưng .npy + .json cấu hình (03, 04)
    ├── cache/                         # ảnh đã resize dạng uint8 cho 04 (xóa được)
    ├── results/                       # kết quả .csv/.json; results/cache/ là kết quả từng bước của 05,
    │                                  # results/classify_deep/ là kết quả + mô hình bàn giao của 06
    └── figures/                       # biểu đồ

Vì `artifacts/` không được commit, muốn chạy 07 thì phải chạy 03 → 06 trên chính máy đó
(hoặc chép cả `artifacts/` của cùng một lần chạy; 06 kiểm tra checksum của file `.npy`).
```
