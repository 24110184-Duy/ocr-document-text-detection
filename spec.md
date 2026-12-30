# Đặc tả Kỹ thuật & Chuẩn Giao tiếp Module (`spec.md`)

> **Mục phụ trách:** `1.1` — Võ Lý Quốc Duy (Bàn giao Mốc 1 — Cuối Ngày 1)  
> **Phạm vi áp dụng:** Toàn bộ mã nguồn từ Ngày 1 đến Ngày 5 của nhóm **Võ Lý Quốc Duy** & **Phạm Tấn Tài**  
> **Nguyên tắc:** Mọi module (`preprocessing.py`, `core_ocr.py`, `improved_pipeline.py`, `baseline_compare.py`, `evaluate.py`, `error_analysis.py`, `demo_app.py`) **BẮT BUỘC** tuân thủ chính xác định dạng dữ liệu trong tài liệu này để ghép nối không xung đột.

---

## 1. Bộ công nghệ thống nhất (Tech Stack)

| Thành phần | Lựa chọn chính thức | Lý do kỹ thuật & Vai trò trong đồ án |
| :--- | :--- | :--- |
| **Ngôn ngữ** | Python `3.10+` | Tương thích tốt PyTorch, OpenCV, EasyOCR, Streamlit |
| **Xử lý ảnh truyền thống** | `opencv-python` (`cv2`), `numpy` | Tiền xử lý (`1.2`), Perspective Warp (`1.4`), MSER/Morphology (`2.4`), Stress-test (`2.5`) |
| **Text Detection chính (`1.3`)** | **CRAFT** (qua `easyocr` / PyTorch pretrained) | Xử lý chữ nghiêng/xoay đa hướng vượt trội trên ICDAR 2015; có Region & Affinity Score trực quan |
| **Text Recognition chính (`1.3`)** | **CRNN** (CNN + BiLSTM + CTC qua `easyocr` / PyTorch) | Đọc chuỗi ký tự ảnh tự nhiên chính xác cao, không cần phân tách từng ký tự thủ công |
| **Baseline truyền thống (`2.4`)** | **MSER / Morphological Gradient + Contour** + **Tesseract OCR** (`pytesseract`) | Mốc so sánh xử lý ảnh cổ điển theo yêu cầu mục `2.4` |
| **Đo lường & Phân tích (`2.2–2.5`)** | `shapely` (Polygon IoU), `rapidfuzz` / `python-Levenshtein` (CER/WER), `pandas`, `matplotlib`, `seaborn` | Tính IoU đa giác 4 đỉnh chuẩn ICDAR 2015 và khoảng cách chỉnh sửa ký tự nhanh, chính xác |
| **Giao diện Demo (`1.5`)** | `streamlit` | Hỗ trợ nhanh Ảnh tĩnh, Video (`.mp4`), Camera/Webcam và lưới ảnh trung gian nhiều bước |

---

## 2. Quy ước tọa độ & Không gian màu (Bắt buộc)

1. **Định dạng ảnh vào/ra giữa các hàm Python:**
   - Mọi ảnh truyền giữa các module đều là `numpy.ndarray`, kiểu `np.uint8`, **3 kênh màu chuẩn OpenCV `BGR`**, kích thước `(H, W, 3)`.
   - Khi hiển thị lên `Streamlit` hoặc `Matplotlib`, chuyển đổi sang `RGB` tại tầng hiển thị (`cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`), **không** đổi chuẩn bên trong pipeline xử lý.
2. **Định dạng hộp bao vùng chữ (`quad box`):**
   - Mọi hộp bao đều biểu diễn dưới dạng **đa giác 4 đỉnh theo chiều kim đồng hồ bắt đầu từ góc trên-trái**:
     ```python
     # Shape: [4, 2], kiểu int, đơn vị pixel theo ảnh gốc
     box = [
         [x_tl, y_tl],  # Top-Left     (trên-trái)
         [x_tr, y_tr],  # Top-Right    (trên-phải)
         [x_br, y_br],  # Bottom-Right (dưới-phải)
         [x_bl, y_bl],  # Bottom-Left  (dưới-trái)
     ]
     ```
   - Dùng sẵn hàm `order_quad_points(pts)` trong [`src/schema.py`](./src/schema.py) để đảm bảo thứ tự 4 đỉnh luôn đồng nhất giữa Detection (`1.3`), Perspective Warp (`1.4`) và Polygon IoU (`2.2`).

---

## 3. Chuẩn dữ liệu Ground Truth & Phân chia tập (Mục `2.1` — Tài giao Duy)

### 3.1. Xử lý dữ liệu ICDAR 2015 gốc
- Khi đọc các file nhãn `gt_img_*.txt` của ICDAR 2015, **BẮT BUỘC**:
  1. Mở file với `encoding="utf-8-sig"` để tự động loại bỏ ký tự BOM (`\ufeff`) ở đầu tọa độ `x1`.
  2. Mỗi dòng có dạng `x1,y1,x2,y2,x3,y3,x4,y4,transcription` → tách bằng `line.split(",", maxsplit=8)` (không split hết để giữ nguyên dấu phẩy nếu xuất hiện bên trong chuỗi văn bản!).
  3. Đánh dấu cờ `ignore = True` nếu `transcription.strip() == "###"` (vùng chữ "don't care" của ICDAR 2015 quá mờ/nhỏ không đọc được — bắt buộc loại trừ khỏi lỗi FP/FN khi chấm ở mục `2.2`).

### 3.2. Cấu trúc file `data/gt_standard.json`
```json
{
  "meta": {
    "dataset_name": "ICDAR2015 + CustomDocs",
    "created_by": "Pham Tan Tai",
    "total_images": 1540,
    "dont_care_token": "###"
  },
  "images": [
    {
      "image_id": "img_1",
      "file_path": "data/icdar2015/test_images/img_1.jpg",
      "source": "icdar2015",
      "category": "scene_text",
      "split": "test",
      "width": 1280,
      "height": 720,
      "annotations": [
        {
          "box": [[377, 117], [463, 117], [465, 130], [378, 130]],
          "text": "Genaxis",
          "ignore": false
        },
        {
          "box": [[100, 210], [140, 210], [140, 224], [100, 224]],
          "text": "###",
          "ignore": true
        }
      ]
    }
  ]
}
```
- **Giá trị hợp lệ cho `source`:** `"icdar2015"` hoặc `"custom_docs"`.
- **Giá trị hợp lệ cho `category`:** `"scene_text"`, `"receipt"` (hóa đơn), `"document"` (giấy tờ), `"billboard"` (biển quảng cáo).
- **Giá trị hợp lệ cho `split`:** `"train"`, `"val"`, `"test"`, `"custom_test"`.

### 3.3. Cấu trúc file `data/splits.json`
```json
{
  "seed": 42,
  "train": ["train_img_1", "..."],
  "val": ["train_img_801", "..."],
  "test": ["img_1", "..."],
  "test_subset_200": ["img_1", "..."],
  "custom_test": ["doc_01", "..."]
}
```
> **Lưu ý hiệu năng CPU:** Nếu chạy trên laptop không có GPU rời, cả Duy (`2.2`, `2.5`) và Tài (`2.3`, `2.4`) thống nhất chạy trên cùng danh sách `test_subset_200` (hoặc toàn bộ 500 ảnh `test` nếu có GPU/Colab) đã chốt cố định trong `splits.json` với `seed=42`, để 100% bảng số liệu khớp nhau tuyệt đối.

---

## 4. Chuẩn Output thống nhất `OCRResult` (Bắt buộc cho `1.3`, `1.4`, `1.5`, `2.2`, `2.4`)

Mọi pipeline OCR (`CoreOCR.run`, `ImprovedOCR.run`, `TraditionalOCR.run`) nhận vào `image_bgr: np.ndarray` và **BẮT BUỘC trả về dict `OCRResult` theo đúng schema sau** (kiểm tra tự động bằng `src.schema.validate_ocr_result(result)`):

```python
OCRResult = {
    "model_name": "improved_craft_crnn",        # str: "traditional_mser_tesseract" | "core_craft_crnn" | "improved_craft_crnn"
    "boxes": [                                  # list[list[list[int]]], shape (N, 4, 2), thứ tự TL->TR->BR->BL
        [[120, 45], [260, 48], [258, 92], [118, 89]],
    ],
    "texts": ["COFFEE"],                        # list[str], dài N, khớp 1-1 với boxes
    "scores": [0.9421],                         # list[float], dài N, độ tin cậy OCR trong [0.0, 1.0]
    "det_scores": [0.9105],                     # list[float], dài N, độ tin cậy Detection trong [0.0, 1.0] (1.0 nếu truyền thống)
    "inference_ms": 148.6,                      # float: tổng thời gian xử lý ảnh (ms) để tính FPS = 1000 / inference_ms
    "stage_timings_ms": {                       # dict[str, float]: phân rã thời gian theo từng bước cho mục 2.2
        "preprocess": 8.2,
        "detection": 96.4,
        "warp": 5.1,
        "recognition": 37.5,
        "postprocess": 1.4,
    },
    "intermediates": {                          # dict: ảnh trung gian cấp trực tiếp cho Demo 1.5
        "1_original": img_bgr,                  # np.ndarray (H, W, 3) BGR — Ảnh gốc đầu vào
        "2_preprocessed": img_pre_bgr,          # np.ndarray (H, W, 3) BGR — Sau tiền xử lý (bản gốc = ảnh gốc)
        "3_detection_overlay": img_det_bgr,     # np.ndarray (H, W, 3) BGR — Ảnh vẽ khung 4 đỉnh phát hiện (hoặc kèm heatmap)
        "4_warped_crops": [crop1_bgr, ...],     # list[np.ndarray] — Các ảnh chữ đã cắt (và xoay thẳng ở 1.4), tối đa 16 crop tiêu biểu
        "5_final": img_final_bgr,               # np.ndarray (H, W, 3) BGR — Ảnh cuối vẽ box + nhãn text + confidence
    },
    "meta": {                                   # dict tùy chọn (dùng ghi log trạng thái thích nghi ở 1.4)
        "applied_clahe": True,
        "applied_denoise": False,
        "mean_luminance": 68.4,
        "laplacian_var": 215.7,
    },
}
```

---

## 5. Giao diện lập trình (API Signatures) từng module

### 5.1. `src/preprocessing.py` — Mục `1.2` (Võ Lý Quốc Duy)
```python
def analyze_image_quality(image_bgr: np.ndarray) -> dict:
    """Trả về {'mean_luminance': float, 'contrast_std': float, 'laplacian_var': float}."""

def preprocess_image(
    image_bgr: np.ndarray,
    config: dict | None = None,
    return_intermediates: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Thực hiện chuỗi tiền xử lý ảnh:
      - Khử nhiễu giữ biên: Bilateral Filter (hoặc Gaussian để đối chiếu)
      - Cân bằng sáng cục bộ: CLAHE trên kênh L (không gian LAB)
      - Chuẩn hóa kích thước giữ tỉ lệ / Deskew (tùy chọn cho ảnh tài liệu)
      - Nhị phân hóa thích nghi (chỉ bật cho nhánh ảnh tài liệu trắng-đen)
    Trả về: (image_out_bgr, intermediates_dict)
    """

def augment_image(image_bgr: np.ndarray, mode: str = "all", seed: int = 42) -> dict[str, np.ndarray]:
    """Sinh ảnh tăng cường (xoay nhẹ, thay đổi sáng/tương phản, thêm nhiễu nhẹ) minh họa mục 1.2."""
```

### 5.2. `src/core_ocr.py` — Mục `1.3` (Phạm Tấn Tài)
```python
class CoreOCR:
    def __init__(
        self,
        languages: list[str] = ["en"],
        gpu: bool = False,
        text_threshold: float = 0.7,
        link_threshold: float = 0.4,
        low_text: float = 0.4,
        canvas_size: int = 1280,
        mag_ratio: float = 1.0,
        min_conf: float = 0.0,
    ):
        """Khởi tạo mô hình chính CRAFT (Detection) + CRNN (Recognition)."""

    def detect(self, image_bgr: np.ndarray) -> tuple[list[list[list[int]]], list[float]]:
        """
        TÁCH RIÊNG bước Detection để ImprovedOCR (1.4) tái sử dụng!
        Trả về: (boxes_4pts_ordered, det_scores)
        """

    def recognize_crop(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        """
        TÁCH RIÊNG bước Recognition trên từng ảnh cắt để ImprovedOCR (1.4) chèn 4-point Perspective Warp ở giữa!
        Trả về: (text, confidence_score)
        """

    def run(self, image_bgr: np.ndarray, return_intermediates: bool = True) -> dict:
        """Chạy end-to-end bản gốc (không tiền xử lý, cắt axis-aligned) và trả về đúng chuẩn OCRResult."""
```
> **Điểm cực kỳ quan trọng cho Tài ở `1.3`:** Việc tách riêng 2 phương thức `detect()` và `recognize_crop()` giúp Duy ở Ngày 3 kế thừa/bọc trực tiếp `CoreOCR` để chèn bước **4-point Perspective Warp** vào đúng giữa mà không phải tải lại trọng số mô hình hai lần!

### 5.3. `src/improved_pipeline.py` — Mục `1.4` (Võ Lý Quốc Duy)
```python
class ImprovedOCR:
    def __init__(
        self,
        core_ocr: CoreOCR | None = None,
        use_adaptive_pre: bool = True,       # Cờ Ablation 1: Tiền xử lý thích nghi
        use_perspective_warp: bool = True,   # Cờ Ablation 2: Chỉnh phối cảnh 4 đỉnh + padding 4px
        use_postprocess: bool = True,        # Cờ Ablation 3: Lọc box nhiễu + xoay dọc + chuẩn hóa chuỗi
        warp_padding: int = 4,
        min_conf: float = 0.25,
        min_box_side: int = 8,
    ):
        """Pipeline cải tiến kết hợp Xử lý ảnh cổ điển + CRAFT/CRNN; hỗ trợ bật/tắt từng khối cho Ablation 2.5."""

    def run(self, image_bgr: np.ndarray, return_intermediates: bool = True) -> dict:
        """Chạy pipeline cải tiến và trả về đúng chuẩn OCRResult."""
```

### 5.4. `src/baseline_compare.py` — Mục `2.4` (Phạm Tấn Tài)
```python
class TraditionalOCR:
    """Baseline 1 (Xử lý ảnh truyền thống): MSER / Morphological Gradient + Contour filtering + Tesseract OCR."""
    def run(self, image_bgr: np.ndarray, return_intermediates: bool = True) -> dict:
        """Trả về đúng chuẩn OCRResult để chạy công bằng qua cùng hàm evaluate_predictor()."""
```

### 5.5. `src/evaluate.py` & `outputs/predictions.json` — Mục `2.2` (Duy giao Tài chạy `2.3`, `2.4`)
```python
def evaluate_predictor(
    predictor,
    gt_json_path: str = "data/gt_standard.json",
    split_json_path: str = "data/splits.json",
    split_name: str = "test_subset_200",
    iou_threshold: float = 0.5,
    save_predictions_path: str | None = None,
) -> dict:
    """
    Trả về dict tổng hợp các độ đo chuẩn:
      - Detection: mean_iou, precision, recall, f1 (Hmean), tp, fp, fn
      - Recognition (trên TP matched & End-to-End): word_acc_exact, word_acc_ci, cer, wer
      - Performance: avg_inference_ms, fps, stage_timings_ms
    """
```
- **Cấu trúc file `outputs/predictions.json` (đầu vào cho `src/error_analysis.py` ở mục `2.3`):**
  ```json
  {
    "model_name": "improved_craft_crnn",
    "split": "test_subset_200",
    "iou_threshold": 0.5,
    "records": [
      {
        "image_id": "img_1",
        "file_path": "data/icdar2015/test_images/img_1.jpg",
        "matched_pairs": [
          {"gt_box": [[...]], "pred_box": [[...]], "iou": 0.84, "gt_text": "COFFEE", "pred_text": "C0FFEE", "score": 0.91, "cer": 0.1667, "exact_match": false, "ci_match": false}
        ],
        "false_positives": [
          {"pred_box": [[...]], "pred_text": "|||", "score": 0.31}
        ],
        "false_negatives": [
          {"gt_box": [[...]], "gt_text": "EXIT"}
        ]
      }
    ]
  }
  ```

---

## 6. Quy chuẩn đặt tên file đầu ra & Làm tròn số liệu

Để Sáng Ngày 5 ghép toàn bộ vào Báo cáo Word (`3.1`, `3.3`) nhanh và khớp 100%, hai thành viên tuân thủ quy chuẩn sau:

| Mục | Người phụ trách | Tên file Hình ảnh (`outputs/`, PNG ≥240–300 DPI) | Tên file Bảng số liệu (`outputs/`, CSV / JSON) |
| :---: | :--- | :--- | :--- |
| `1.1` | Duy | `Hinh_1_1_pipeline.png`, `Hinh_1_1_dac_diem_anh_thach_thuc.png` | — |
| `1.2` | Duy | `Hinh_1_2_tien_xu_ly_truoc_sau.png`, `Hinh_1_2_augmentation.png` | — |
| `1.3` | Tài | `Hinh_1_3_mo_hinh_goc_demo.png`, `Hinh_1_3_tham_so.png` | — |
| `1.4` | Duy | `Hinh_1_4_perspective_warp_so_sanh.png` | — |
| `1.5` | Tài | `Hinh_1_5_demo_giao_dien.png`, `Hinh_1_5_demo_buoc_trung_gian.png` | — |
| `2.1` | Tài | `Hinh_2_1_eda_phan_bo.png`, `Hinh_2_1_samples_gt.png` | `Bang_2_1_dataset.csv` |
| `2.2` | Duy | `Hinh_2_2_latency_breakdown.png` | `Bang_2_2_metrics.csv`, `predictions.json` |
| `2.3` | Tài | `Hinh_2_3_confusion_matrix.png`, `Hinh_2_3_success_cases.png`, `Hinh_2_3_failure_cases.png` | `Bang_2_3_error_types.csv` |
| `2.4` | Tài | `Hinh_2_4_baseline_chart.png`, `Hinh_2_4_visual_compare.png` | `Bang_2_4_baseline.csv` |
| `2.5` | Duy | `Hinh_2_5_robustness.png`, `Hinh_2_5_perturbations.png`, `Hinh_2_5_custom_docs.png` | `Bang_2_5_robustness.csv`, `Bang_2_5_ablation.csv` |

- **Quy chuẩn làm tròn số liệu trong toàn bộ bảng/biểu đồ:**
  - Các chỉ số phần trăm (`Precision`, `Recall`, `F1`, `Word Accuracy`, `CER`, `WER`, `Mean IoU`): hiển thị dạng **`XX.XX%`** (làm tròn **2 chữ số thập phân**).
  - Thời gian suy luận (`ms/ảnh`) và tốc độ (`FPS`): làm tròn **1 chữ số thập phân** (vd: `148.6 ms`, `6.7 FPS`).
