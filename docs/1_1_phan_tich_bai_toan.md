# Mục 1.1: Phân tích Bài toán, Đặc điểm Ảnh đầu vào & Thiết kế Sơ đồ Pipeline Tổng thể

> **Đề tài 30:** Nhận dạng chữ trong ảnh tài liệu (*Text Detection & OCR*)  
> **Sinh viên thực hiện:** Võ Lý Quốc Duy (MSSV: 24110184)  
> **Tài liệu dùng cho:** Chương 1 (Giới thiệu) & Chương 3 (Phương pháp đề xuất) của Báo cáo Word + Kịch bản Vấn đáp Mục 1.1.

---

## 1. Đặt vấn đề & Phát biểu bài toán

### 1.1. Bối cảnh và mục tiêu
Trong thực tế chuyển đổi số, nhu cầu trích xuất tự động thông tin văn bản từ **ảnh chụp tài liệu** (giấy tờ hành chính, hóa đơn bán lẻ, nhãn sản phẩm, biển hiệu/biển quảng cáo) ngày càng lớn. Khác với tài liệu quét phẳng (scanned document) vốn có nền trắng đồng nhất, ánh sáng đều và dòng chữ nằm ngang tuyệt đối, ảnh chụp bằng camera điện thoại hoặc thiết bị cầm tay trong môi trường tự nhiên thường tồn tại đồng thời nhiều biến dạng hình học và nhiễu quang học.

Bài toán đặt ra cho **Đề tài 30** là xây dựng một hệ thống xử lý ảnh hoàn chỉnh có khả năng thực hiện đồng thời hai nhiệm vụ cốt lõi:
1. **Phát hiện vùng chữ (Text Detection):** Xác định vị trí chính xác của tất cả các vùng chứa văn bản trong ảnh đầu vào dưới dạng hộp bao đa giác 4 đỉnh (quadrilateral bounding box), kể cả khi chữ bị nghiêng hoặc xoay góc.
2. **Nhận dạng văn bản (Text Recognition — OCR):** Giải mã từng vùng chữ đã phát hiện thành chuỗi ký tự số hóa tương ứng, kèm độ tin cậy (confidence score).

### 1.2. Phát biểu bài toán dưới dạng toán học
Cho một ảnh màu đầu vào $I \in \mathbb{R}^{H \times W \times 3}$ (không gian màu BGR/RGB, giá trị pixel nguyên trong $[0, 255]$). Hệ thống xây dựng hàm ánh xạ tổng hợp $\mathcal{F} = \mathcal{P}_{\text{post}} \circ \mathcal{R} \circ \mathcal{W} \circ \mathcal{D} \circ \mathcal{P}_{\text{pre}}$ sao cho:

$$\mathcal{F}(I) = \left\{ \left(B_i,\; t_i,\; s_i^{\text{det}},\; s_i^{\text{rec}}\right) \right\}_{i=1}^{N}$$

Trong đó:
- $\mathcal{P}_{\text{pre}}$: Bộ tiền xử lý thích nghi nhằm cải thiện chất lượng quang học của ảnh $I \rightarrow I'$.
- $\mathcal{D}$: Bộ phát hiện vùng chữ sinh ra $N$ hộp bao tứ giác $B_i = \{(x_{i,k}, y_{i,k})\}_{k=1}^{4} \subset \mathbb{Z}^2$ (sắp xếp theo chiều kim đồng hồ: Trên-Trái $\rightarrow$ Trên-Phải $\rightarrow$ Dưới-Phải $\rightarrow$ Dưới-Trái) kèm độ tin cậy phát hiện $s_i^{\text{det}} \in [0, 1]$.
- $\mathcal{W}$: Phép biến đổi phối cảnh (4-point Perspective Transform) ánh xạ từng vùng tứ giác nghiêng $B_i$ trên ảnh $I'$ về ảnh cắt chữ nhật nằm ngang chuẩn $C_i \in \mathbb{R}^{h_i \times w_i \times 3}$.
- $\mathcal{R}$: Bộ nhận dạng chuỗi ký tự ánh xạ ảnh $C_i \rightarrow (t_i, s_i^{\text{rec}})$ với $t_i \in \Sigma^*$ ($\Sigma$ là bảng chữ cái Latin, chữ số và ký tự đặc biệt) và độ tin cậy $s_i^{\text{rec}} \in [0, 1]$.
- $\mathcal{P}_{\text{post}}$: Bộ hậu xử lý loại bỏ dự đoán nhiễu (diện tích/tỉ lệ bất thường, độ tin cậy thấp) và chuẩn hóa chuỗi kết quả.

---

## 2. Phân tích đặc điểm ảnh đầu vào

Đề tài sử dụng tập dữ liệu chuẩn học thuật **ICDAR 2015 Incidental Scene Text Dataset** làm trục đánh giá chính, kết hợp bổ sung tập **ảnh chụp tài liệu thực tế** (giấy tờ, hóa đơn, biển quảng cáo) nhằm phản ánh đúng mô tả đề bài. Đặc trưng chi tiết của hai nguồn ảnh được tổng hợp tại **Bảng 1.1** và trực quan hóa tại **Hình 1.2** (`outputs/Hinh_1_1_dac_diem_anh_thach_thuc.png`).

### Bảng 1.1: Phân tích so sánh đặc điểm ảnh đầu vào của bài toán

| Tiêu chí đặc điểm | Nguồn 1: ICDAR 2015 Scene Text Dataset (Chuẩn đánh giá chính) | Nguồn 2: Ảnh chụp tài liệu, hóa đơn, biển quảng cáo (Mở rộng thực tế) |
| :--- | :--- | :--- |
| **Nguồn gốc & thiết bị chụp** | Chụp tự nhiên ngoài trời/trong nhà bằng thiết bị đeo (Google Glass) không chủ đích căn chỉnh (*incidental scene text*). | Chụp bằng camera điện thoại thông minh trong điều kiện cầm tay hàng ngày (quầy thu ngân, bàn làm việc, đường phố). |
| **Số lượng & phân chia dự kiến** | 1.000 ảnh huấn luyện + 500 ảnh kiểm thử (chia lại Train / Val / Test cố định theo `splits.json`). | 30–50 ảnh thực tế chia đều 3 nhóm: giấy tờ, hóa đơn nhiệt, biển quảng cáo (dùng làm tập kiểm thử mở rộng ở mục 2.5). |
| **Kích thước & độ phân giải** | Đồng nhất ở độ phân giải HD `1280 × 720` pixels (`W × H`), tỉ lệ 16:9. | Không đồng nhất (`800×600` đến `4000×3000` pixels), cả ảnh ngang (landscape) và ảnh dọc (portrait) — bắt buộc có bước resize giữ tỉ lệ. |
| **Kênh màu & độ sâu bit** | Ảnh màu 3 kênh RGB/BGR, 8-bit/kênh (`uint8`). Nền đa sắc phức tạp, chữ nhiều màu (đỏ, trắng, vàng, xanh) trên nền tương phản thấp. | Ảnh màu 3 kênh RGB/BGR 8-bit; giấy tờ/hóa đơn chủ yếu chữ đen–xám trên nền trắng/ngà nhưng hay bị ám màu vàng/xanh theo nguồn đèn; biển quảng cáo đa sắc. |
| **Điều kiện ánh sáng** | Biến thiên mạnh: thiếu sáng trong hành lang, ngược sáng ngoài trời, phản chiếu qua mặt kính cửa hàng, chói đèn biển hiệu. | Thường xuất hiện bóng đổ cục bộ (bóng tay/điện thoại che nửa hóa đơn), lóa sáng cục bộ trên giấy in nhiệt hoặc mặt mica biển quảng cáo. |
| **Biến dạng hình học & góc chụp** | Chữ nghiêng đa hướng ($-45^\circ$ đến $+45^\circ$), méo phối cảnh (perspective distortion) do chụp xiên góc từ xa. | Hóa đơn bị cong/nhăn nhẹ, chụp nghiêng góc so với mặt bàn; biển quảng cáo chụp ngước từ dưới lên gây méo hình thang. |
| **Đặc trưng vùng chữ & nhiễu** | Chữ nhỏ (nhiều từ cao $<20$ px), nhòe chuyển động (*motion blur*), che khuất một phần, nhiều vùng quá mờ được gán nhãn đặc biệt `"###"` (*don't care*). | Hóa đơn in nhiệt có nét mảnh, đứt nét hoặc mờ mực; mật độ dòng chữ dày đặc cần tách dòng chính xác; nhiều cặp ký tự dễ nhầm (`0/O`, `1/I/l`, `5/S`, `8/B`). |

---

## 3. Phân tích 6 thách thức kỹ thuật & Tại sao cần Pipeline 2 giai đoạn

### 3.1. Tại sao không thể đưa trực tiếp ảnh vào bộ OCR truyền thống (như Tesseract thuần)?
Các bộ OCR tài liệu cổ điển (ví dụ Tesseract OCR chạy toàn ảnh) giả định ảnh đầu vào là **trang văn bản phẳng, nền sạch, độ sáng đồng nhất và dòng chữ nằm ngang**. Khi áp dụng trực tiếp lên ảnh ICDAR 2015 hoặc ảnh chụp biển quảng cáo/hóa đơn nghiêng:
- Thuật toán nhị phân hóa toàn cục (Otsu) sẽ làm mất nét chữ ở vùng bóng đổ hoặc tạo vô số đốm nhiễu từ nền phong cảnh/hoa văn.
- Thuật toán phân tích bố cục (Page Segmentation) thất bại khi chữ bị xoay góc, kích thước không đều, hoặc nằm rải rác trên nhiều mặt phẳng phối cảnh khác nhau.
- Hệ quả: độ chính xác giảm rất mạnh (thường chỉ đạt F1 thấp và tỉ lệ lỗi ký tự CER rất cao — sẽ được chứng minh định lượng ở **Mục 2.4**).

Do đó, kiến trúc chuẩn mực và hiệu quả nhất là **tách bài toán thành 2 giai đoạn độc lập** (*Text Detection* $\rightarrow$ *Text Recognition*) kết hợp **tiền xử lý thích nghi** và **chỉnh phối cảnh hình học** ở giữa.

### 3.2. Ánh xạ 6 thách thức ảnh đầu vào sang các khối xử lý trong Pipeline

| # | Thách thức xử lý ảnh | Hệ quả nếu không xử lý | Kỹ thuật xử lý tương ứng trong Pipeline đề xuất |
| :---: | :--- | :--- | :--- |
| **1** | **Thiếu sáng, bóng đổ cục bộ, tương phản thấp** | Detector bỏ sót chữ (False Negative tăng mạnh), nét chữ mờ lẫn vào nền. | **Cân bằng sáng cục bộ CLAHE** áp dụng riêng trên **kênh L (Luminance)** của không gian màu **LAB** (tăng tương phản mà không méo màu), kích hoạt **thích nghi** khi độ sáng trung bình thấp (`1.2`, `1.4`). |
| **2** | **Nhiễu cảm biến / nhiễu hạt ISO cao** | Tạo các điểm biên giả làm Detector bắt nhầm (False Positive) và làm méo ký tự. | **Bộ lọc song phương Bilateral Filter** làm mịn nhiễu nền nhưng bảo toàn cạnh sắc nét của nét chữ (vượt trội Gaussian Blur), chỉ kích hoạt khi phát hiện ảnh nhiễu (`1.2`, `1.4`). |
| **3** | **Chữ nghiêng, xoay đa hướng, méo phối cảnh** | Cắt hộp chữ nhật đứng (*axis-aligned crop*) dính nhiều nền rác và giữ nguyên độ nghiêng khiến CRNN/Tesseract đọc sai ký tự. | **CRAFT Detector** phát hiện khung tứ giác 4 đỉnh ôm sát từ nghiêng (`1.3`) + **Chỉnh phối cảnh 4 đỉnh (`cv2.warpPerspective`) kèm padding 4px** duỗi thẳng chữ thành ảnh ngang chuẩn (`1.4`). |
| **4** | **Nền phức tạp, vật thể giống chữ (hàng rào, gạch, logo)** | Sinh nhiều hộp bao nhiễu có diện tích quá nhỏ hoặc tỉ lệ bất thường. | **Hậu xử lý lọc hình học & độ tin cậy:** lọc box có cạnh nhỏ hơn ngưỡng tối thiểu (`min_box_side`), lọc tỉ lệ khung hình bất thường và loại dự đoán có `score < min_conf` (`1.4`). |
| **5** | **Đa kích thước chữ & không cần tách từng ký tự** | Phương pháp tách từng ký tự cổ điển hay bị dính nét (hóa đơn) hoặc đứt nét (biển hiệu). | **CRNN (CNN + BiLSTM + CTC Decoding):** trích đặc trưng liên tiếp theo chiều ngang, học ngữ cảnh chuỗi 2 chiều và giải mã đầu-cuối không cần cắt từng ký tự (`1.3`). |
| **6** | **Kích thước ảnh đa dạng & vùng chữ không đọc được (`###`)** | Ảnh quá lớn làm tràn RAM/chậm FPS; vùng `###` làm sai lệch chỉ số đánh giá. | Resize giữ tỉ lệ khung hình với `canvas_size=1280` (`1.2`, `1.3`); tách và loại trừ vùng `ignore=True` (`###`) khi tính **Polygon IoU & Precision/Recall/F1** (`2.1`, `2.2`). |

---

## 4. Kiến trúc Sơ đồ Pipeline Tổng thể (5 Giai đoạn)

Sơ đồ kiến trúc tổng thể được trình bày tại **Hình 1.1** (`outputs/Hinh_1_1_pipeline.png`). Pipeline được thiết kế theo đúng chuẩn 5 khối của đề bài, đồng thời tách bạch rõ **Luồng mô hình gốc (`1.3`)** và **3 điểm cải tiến đề xuất (`1.4`)** để phục vụ đối chiếu Baseline (`2.4`) và thí nghiệm loại bỏ từng thành phần Ablation Study (`2.5`):

```text
[1. Ảnh đầu vào BGR (H × W × 3)]
        │
        ▼
[2. Tiền xử lý thích nghi — Mục 1.2 & Cải tiến 1.4]
    • Đánh giá chất lượng ảnh: Mean Luminance (L) & Laplacian Variance
    • Nếu tối/tương phản thấp → BGR → LAB → CLAHE(kênh L, clip=2.0, grid=8×8) → BGR
    • Nếu nhiễu hạt cao       → Bilateral Filter (giữ biên chữ sắc nét)
    • Xuất ảnh trung gian #2 (2_preprocessed)
        │
        ▼
[3. Phát hiện vùng chữ (Text Detection) — CRAFT — Mục 1.3]
    • Backbone VGG16-BN + nhánh giải mã kiểu U-Net
    • Dự đoán Region Score (tâm ký tự) & Affinity Score (liên kết giữa các ký tự)
    • Ngưỡng hóa (text_threshold, link_threshold, low_text) → Trích N đa giác 4 đỉnh (N × 4 × 2)
    • Xuất ảnh trung gian #3 (3_detection_overlay)
        │
        ▼
[4. Biến đổi phối cảnh 4 đỉnh (Cải tiến 1.4) + Nhận dạng chữ CRNN (Mục 1.3)]
    • Chuẩn hóa thứ tự 4 đỉnh (TL → TR → BR → BL) bằng order_quad_points()
    • Biến đổi phối cảnh cv2.getPerspectiveTransform + cv2.warpPerspective (+ padding 4px)
      → Duỗi thẳng từng vùng chữ nghiêng thành ảnh cắt ngang (H' × W' × 3)
    • Xuất ảnh trung gian #4 (4_warped_crops)
    • Đưa từng ảnh cắt qua CRNN: CNN (đặc trưng) → BiLSTM (ngữ cảnh 2 chiều) → CTC Decoding
      → Chuỗi ký tự + độ tin cậy (text_i, score_i)
        │
        ▼
[5. Hậu xử lý (Cải tiến 1.4) & Kết quả đầu ra]
    • Lọc box nhiễu (kích thước tối thiểu, tỉ lệ khung hình), tự xoay nếu box dựng đứng
    • Lọc ngưỡng độ tin cậy (min_conf) & chuẩn hóa chuỗi ký tự
    • Trả về OCRResult chuẩn (spec.md) + ảnh trung gian #5 (5_final)
    • Cấp đầu vào trực tiếp cho: Giao diện Demo 1.5 (Ảnh/Video/Cam) & Hệ thống đánh giá 2.2–2.5
```

---

## 5. Căn cứ lựa chọn kỹ thuật (Design Rationale)

| Quyết định thiết kế | Các phương án đã khảo sát | Phương án được chọn & Lý do cốt lõi |
| :--- | :--- | :--- |
| **Text Detector** | (a) MSER/Morphology truyền thống; (b) EAST; (c) **CRAFT** | Chọn **CRAFT** làm mô hình chính vì định vị đến cấp *từng ký tự* (Region + Affinity Score), bắt chữ nghiêng và chữ kích thước nhỏ trên ICDAR 2015 vượt trội hơn EAST (vốn hay cắt hụt từ dài) và MSER (yếu khi nền rối). Giữ MSER/Morphology làm Baseline truyền thống (`2.4`). |
| **Text Recognizer** | (a) Tesseract OCR; (b) **CRNN (CNN+BiLSTM+CTC)** | Chọn **CRNN** làm mô hình chính vì học đặc trưng sâu bền vững với font đa dạng, ánh sáng tự nhiên và chữ mờ nhẹ; giữ **Tesseract** kết hợp MSER/Morphology làm Baseline truyền thống (`2.4`) để đối chiếu định lượng. |
| **Cân bằng sáng** | (a) Global Histogram Equalization; (b) **CLAHE trên kênh L (LAB)** | Global EqualizeHist làm cháy sáng vùng nền sáng và khuếch đại nhiễu; **CLAHE trên kênh L** giới hạn độ tương phản cục bộ (`clipLimit`) và giữ nguyên thông tin sắc độ (kênh A, B). |
| **Khử nhiễu** | (a) Gaussian Blur; (b) Median Blur; (c) **Bilateral Filter** | Gaussian Blur làm nhòe cả nét biên chữ nhỏ; **Bilateral Filter** kết hợp trọng số không gian và trọng số chênh lệch cường độ sáng giúp làm mịn vùng nền nhiễu nhưng vẫn bảo toàn biên nét chữ sắc nét. |
| **Cắt vùng chữ trước OCR** | (a) Hộp chữ nhật đứng (Axis-Aligned Crop); (b) **4-point Perspective Warp** | Hộp chữ nhật đứng trên chữ nghiêng chứa đến 30–50% nền rác và giữ nguyên góc nghiêng gây nhiễu trực tiếp cho tầng CNN của CRNN; **Perspective Warp 4 đỉnh** khử hoàn toàn độ nghiêng và méo hình thang trước khi nhận dạng. |

---

## 6. Ghi chú chuẩn bị Video Vấn đáp Mục `1.1` (2.5 – 3 phút)

### Dàn ý trình bày ngắn gọn, ăn trọn 20/20 điểm:
1. **30 giây đầu — Giới thiệu bài toán:** Nêu Đề tài 30 (*Detection + Recognition/OCR*), phạm vi ứng dụng trên giấy tờ, hóa đơn, biển quảng cáo và tập chuẩn **ICDAR 2015**.
2. **60 giây tiếp — Phân tích đặc điểm ảnh đầu vào:** Mở **Hình 1.2** (`Hinh_1_1_dac_diem_anh_thach_thuc.png`) so sánh 2 nguồn ảnh (kích thước, 3 kênh màu RGB/BGR, điều kiện ánh sáng, góc nghiêng, nhãn `###`) và chỉ rõ **vì sao không đưa thẳng vào Tesseract** mà phải tách 2 giai đoạn.
3. **70 giây cuối — Trình bày Sơ đồ Pipeline tổng thể:** Mở **Hình 1.1** (`Hinh_1_1_pipeline.png`), đi từ trái sang phải qua đủ 5 khối, nêu rõ dữ liệu truyền giữa các khối (`BGR H×W×3` → `Quad N×4×2` → `Warped Crop` → `Text + Score`) và nhấn mạnh 3 điểm kết hợp Xử lý ảnh truyền thống + Học sâu mà nhóm đề xuất cải tiến (`Adaptive CLAHE/Bilateral`, `4-point Perspective Warp`, `Post-processing`).

### Các câu hỏi vấn đáp có thể gặp & gợi ý trả lời nhanh:
- **Hỏi 1:** *Tại sao áp CLAHE trên kênh L của không gian LAB thay vì áp thẳng lên 3 kênh R, G, B?*  
  **Đáp:** Vì áp riêng lẻ lên từng kênh R, G, B làm thay đổi tương quan màu sắc dẫn đến sai lệch màu (color shift); tách sang LAB giúp kênh L chỉ chứa độ sáng nên cân bằng sáng hiệu quả mà vẫn giữ nguyên màu gốc của chữ và nền.
- **Hỏi 2:** *Tại sao dùng hộp đa giác 4 đỉnh (quad box) thay vì hình chữ nhật thẳng (x, y, w, h)?*  
  **Đáp:** Vì ảnh ICDAR 2015 và ảnh chụp thực tế có nhiều chữ nghiêng/méo phối cảnh. Dùng 4 đỉnh cho phép tính IoU đa giác chính xác hơn và thực hiện biến đổi phối cảnh `warpPerspective` để duỗi thẳng chữ trước khi đưa vào CRNN.
- **Hỏi 3:** *Nhãn `"###"` trong ICDAR 2015 là gì và nhóm xử lý thế nào?*  
  **Đáp:** Đó là các vùng chữ quá mờ, quá nhỏ hoặc bị che khuất mà người gán nhãn cũng không đọc được (*don't care*). Trong `gt_standard.json` nhóm đánh dấu `ignore=True` để khi đánh giá không tính phạt False Negative nếu mô hình bỏ qua, và cũng không tính phạt False Positive nếu mô hình phát hiện trúng vùng đó.
