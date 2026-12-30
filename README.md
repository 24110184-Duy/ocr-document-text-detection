# Đề tài 30: Nhận dạng chữ trong ảnh tài liệu (Text Detection & OCR)

> **Môn học:** Xử lý ảnh — Đồ án Cuối kỳ  
> **Nhóm thực hiện (2 thành viên):** Võ Lý Quốc Duy & Phạm Tấn Tài  
> **Nhiệm vụ:** Phát hiện vùng chữ (Text Detection) và Nhận dạng văn bản (OCR) trên ảnh chụp tài liệu (giấy tờ, hóa đơn, biển quảng cáo) và tập dữ liệu chuẩn **ICDAR 2015 Scene Text Dataset**.

---

## 1. Tổng quan giải pháp & Kiến trúc hệ thống

Hệ thống giải quyết bài toán nhận dạng chữ trong điều kiện thực tế (chữ nghiêng, ánh sáng không đều, bóng đổ, nhiễu nền phức tạp) bằng pipeline 2 giai đoạn kết hợp **Xử lý ảnh truyền thống** và **Học sâu (Deep Learning)**:

1. **Tiền xử lý thích nghi (Mục 1.2 & 1.4):** Đánh giá tự động độ sáng (Luminance) và độ nét/nhiễu (Laplacian Variance) để áp dụng chọn lọc khử nhiễu giữ biên (**Bilateral Filter**) và cân bằng sáng cục bộ (**CLAHE trên kênh L không gian màu LAB**).
2. **Phát hiện vùng chữ — Text Detection (Mục 1.3):** Mô hình **CRAFT** (*Character Region Awareness for Text Detection*) dự đoán bản đồ tâm ký tự (Region Score) và liên kết ký tự (Affinity Score), trích xuất chính xác khung đa giác 4 đỉnh cho cả chữ nằm nghiêng/xoay.
3. **Chỉnh phối cảnh từng vùng chữ — Cải tiến cốt lõi (Mục 1.4):** Biến đổi phối cảnh 4 đỉnh (`cv2.getPerspectiveTransform` + `cv2.warpPerspective`) kèm mở rộng biên (padding) để duỗi thẳng vùng chữ nghiêng thành ảnh chữ nằm ngang sạch nền trước khi đưa vào OCR.
4. **Nhận dạng văn bản — Text Recognition (Mục 1.3):** Mô hình **CRNN** (*CNN + BiLSTM + CTC Decoding*) đọc chuỗi ký tự end-to-end không cần tách từng ký tự thủ công.
5. **Hậu xử lý & Đánh giá (Mục 1.4, 2.2–2.5):** Lọc nhiễu theo tỉ lệ khung hình/độ tin cậy, chuẩn hóa chuỗi; đánh giá bằng **Polygon IoU, Precision, Recall, F1 (Hmean), Word Accuracy, CER, WER, FPS**; so sánh với **Baseline truyền thống (MSER/Morphology + Tesseract)** và thực hiện **Stress-test + Ablation Study**.

---

## 2. Phân công thành viên & Lộ trình 5 ngày

| Thành viên | Mục phụ trách | Tổng điểm thang (Trần 40đ/mục · 100đ tổng) | Trọng tâm kỹ thuật |
| :--- | :--- | :---: | :--- |
| **Võ Lý Quốc Duy** | `1.1`, `1.2`, `1.4`, `2.2`, `2.5`, `3.1`, `3.3` | **160đ** (7 mục) | Kiến trúc Pipeline, Tiền xử lý, Cải tiến Warp/Adaptive, Bộ đo Eval, Độ bền vững & Ablation, Khung Báo cáo & Hình/Bảng |
| **Phạm Tấn Tài** | `1.3`, `1.5`, `2.1`, `2.3`, `2.4`, `3.2`, `3.4`, `3.5` | **170đ** (8 mục) | Bộ dữ liệu & EDA, Mô hình chính CRAFT+CRNN, App Demo (Ảnh/Video/Cam), So sánh Baseline, Phân tích lỗi, Trích dẫn IEEE & Hoàn thiện Word |

---

## 3. Cấu trúc thư mục dự án

```text
ocr-document-text-detection/
├── .gitignore                   # Chặn đẩy ảnh dataset gốc, weights, video, file tạm Word
├── README.md                    # Tài liệu tổng quan & hướng dẫn chạy
├── spec.md                      # (1.1) Chuẩn giao tiếp Input/Output (Contract) giữa các module
├── requirements.txt             # (1.3) Danh sách phiên bản thư viện Python thống nhất
├── docs/
│   └── 1_1_phan_tich_bai_toan.md # (1.1) Phân tích bài toán, đặc điểm ảnh & kiến trúc Pipeline
├── data/                        # Ảnh gốc tải từ Google Drive (KHÔNG push Git)
│   ├── gt_standard.json         # (2.1) Nhãn Ground Truth chuẩn hóa (tách nhãn '###')
│   └── splits.json              # (2.1) Danh sách phân chia cố định train / val / test
├── src/
│   ├── schema.py                # (1.1) Hằng số & hàm kiểm tra hợp lệ OCRResult Contract
│   ├── dataset_prep.py          # (2.1) Chuẩn hóa nhãn ICDAR 2015 + thống kê EDA
│   ├── preprocessing.py         # (1.2) Tiền xử lý & tăng cường ảnh + ảnh trung gian
│   ├── core_ocr.py              # (1.3) Mô hình chính CRAFT + CRNN bản gốc
│   ├── improved_pipeline.py     # (1.4) Bản cải tiến: Adaptive Pre + 4-pt Warp + Post-proc
│   ├── evaluate.py              # (2.2) Bộ đo Polygon IoU, P/R/F1, Word Acc, CER, WER, FPS
│   ├── baseline_compare.py      # (2.4) Đối chiếu Baseline truyền thống vs Gốc vs Cải tiến
│   ├── error_analysis.py        # (2.3) Ma trận nhầm lẫn ký tự & lọc ca Đúng/Sai
│   └── robustness_ablation.py   # (2.5) Stress-test điều kiện ảnh + Ablation Study
├── app/
│   └── demo_app.py              # (1.5) Giao diện Streamlit (Ảnh / Video / Camera + bước trung gian)
├── outputs/                     # Lưu hình (Hinh_X_Y_*.png), bảng (Bang_X_Y_*.csv), predictions.json
└── report/                      # Báo cáo Word (Draft -> Final + PDF) & Phiếu điểm Excel
```

---

## 4. Cài đặt môi trường & Tải dữ liệu

### 4.1. Cài đặt thư viện
```bash
# Khuyến nghị Python 3.10+
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 4.2. Dữ liệu (Dataset)
- **Tập chuẩn:** ICDAR 2015 Incidental Scene Text Dataset (1.000 ảnh train + 500 ảnh test).
- **Tập thực tế mở rộng:** 30–50 ảnh chụp giấy tờ, hóa đơn, biển quảng cáo.
- **Link Google Drive bộ ảnh gốc (cập nhật cuối Ngày 1 bởi Phạm Tấn Tài):** `[Cập nhật link Drive tại đây ở nhánh tai/2.1-dataset]`  
  → Tải về giải nén vào đúng `data/icdar2015/` và `data/custom_docs/`.

---

## 5. Quy tắc làm việc Git (Duy & Tài)

1. **Trước khi làm mỗi mục:** luôn kéo bản mới nhất từ `main` và tạo nhánh riêng theo đúng tên quy ước:
   ```bash
   git checkout main
   git pull origin main
   git checkout -b <ten>/<muc>-<mo-ta>   # ví dụ: duy/1.1-pipeline, tai/2.1-dataset
   ```
2. **Đẩy bài & bàn giao:** kiểm tra `git status` (tuyệt đối không add thư mục ảnh gốc, weights, video hay file `~$*.docx`), push lên nhánh và tạo **Pull Request merge vào `main`**.
3. **Chi tiết chuẩn Input/Output cho từng module:** xem đầy đủ trong [`spec.md`](./spec.md).
