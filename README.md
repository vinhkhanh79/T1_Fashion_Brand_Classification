# T1 — Nhận diện loại trang phục kết hợp nhận diện thương hiệu
### Deep Learning-Based Fashion Product and Brand Classification

## Cấu trúc project

```
T1_Fashion_Brand_Classification/
├── README.md                  <- file này
├── requirements.txt            <- cài đặt đầy đủ (notebook + demo app)
├── .gitignore
├── BaoCao_DoAn_T1.docx         <- báo cáo tiếng Việt đầy đủ
│
├── notebooks/
│   ├── 01_fashion_mnist_classification.ipynb   <- Phần chính (baseline, CNN, Mini-ResNet)
│   └── 02_brand_classification.ipynb           <- Phần mở rộng (ResNet50 + 20 thương hiệu)
│
├── app/
│   ├── app.py                  <- demo Gradio (upload ảnh -> dự đoán)
│   └── requirements.txt
│
├── checkpoints/                <- (rỗng) trọng số mô hình sẽ lưu vào đây khi chạy notebook
├── results/                    <- (rỗng) số liệu JSON/CSV từ notebook 01
├── results_brand/              <- (rỗng) số liệu JSON từ notebook 02
├── figures/                    <- (rỗng) hình ảnh từ notebook 01
└── figures_brand/               <- (rỗng) hình ảnh từ notebook 02
```

## Quy trình hoàn thiện (làm theo đúng thứ tự)

1. **Cài đặt** (nếu chạy local): `pip install -r requirements.txt`
   Trên Colab thì không cần — mỗi notebook tự cài phần thiếu.

2. **Chạy notebook 1** (`notebooks/01_fashion_mnist_classification.ipynb`) trên Google
   Colab, bật GPU (Runtime > Change runtime type > GPU), Run all.
   → Sinh ra: `checkpoints/mini_resnet.pt`, `results/fashion_mnist_results.json`,
   `results/model_comparison.csv`, các hình trong `figures/`.

3. **Chạy notebook 2** (`notebooks/02_brand_classification.ipynb`) trên Colab. Cần
   upload `kaggle.json` (API key cá nhân từ kaggle.com/settings) khi được hỏi ở Bước 1.
   → Sinh ra: `checkpoints/brand_resnet50.pt`, `results_brand/brand_results.json`,
   `results_brand/brand_classes.json`, các hình trong `figures_brand/`.
   *(Dataset ~44k ảnh — nếu cần chạy nhanh hơn, đổi `DATASET_SLUG` sang bản "small"
   như chú thích trong notebook.)*

4. **Tải các file đã sinh ra** ở bước 2-3 về máy, đặt đúng vào các thư mục
   `checkpoints/`, `results/`, `results_brand/`, `figures/`, `figures_brand/` tương ứng
   trong project này (giữ nguyên tên thư mục).

5. **Hoàn thiện báo cáo**: mở `BaoCao_DoAn_T1.docx`, copy số liệu từ file JSON/CSV và
   chèn hình ảnh vào đúng vị trí được đánh dấu [⚠ ghi chú vàng] ở Chương 6. Viết nhận
   xét ở Chương 7 (Thảo luận) và Chương 8 (Kết luận) dựa trên số liệu thật.

6. **Chạy demo** (tuỳ chọn, để thuyết trình):
   ```
   pip install -r app/requirements.txt
   python app/app.py
   ```
   Trên Colab: copy nội dung `app/app.py` vào 1 cell, đổi dòng cuối thành
   `demo.launch(share=True)` để có link public demo trực tiếp trên lớp.

## Điểm cần lưu ý

- **Nhãn thương hiệu tự động:** dataset không có cột brand label sẵn — nhãn được suy ra
  từ tên sản phẩm (`productDisplayName`) theo logic ở Bước 2 của notebook 02. Sau khi
  tải dữ liệu thật, nên kiểm tra `brand_counts.head(30)` xem heuristic có bắt đúng
  brand không, chỉnh `KNOWN_MULTIWORD_BRANDS` nếu cần.
- **Số liệu trong báo cáo là khung mẫu:** vì không có GPU/dataset thật khi soạn project,
  mọi bảng kết quả ở Chương 6 để dạng placeholder — bắt buộc phải điền số liệu thật sau
  khi chạy xong 2 notebook trên Colab của bạn.
- **Demo app phụ thuộc checkpoint:** nếu chưa chạy notebook (chưa có file .pt), app vẫn
  chạy được nhưng chỉ hiện cảnh báo thay vì kết quả dự đoán — đây là hành vi có chủ đích,
  không phải lỗi.

## Changelog
- Notebook 02: sửa lỗi dò đường dẫn `styles.csv` / `images/` — trước đây hardcode
  `fashion_data/styles.csv`, nay tự động dò đệ quy trong toàn bộ `fashion_data/`
  (một số cách giải nén tạo thêm thư mục con lồng, ví dụ `fashion_data/fashion-dataset/`).
