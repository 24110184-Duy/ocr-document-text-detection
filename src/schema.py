"""
src/schema.py — Hợp đồng dữ liệu (Data Contract) dùng chung cho toàn bộ hệ thống OCR.

Mục 1.1 — Võ Lý Quốc Duy (Bàn giao Mốc 1 — Ngày 1).
Cả CoreOCR (1.3), ImprovedOCR (1.4), TraditionalOCR (2.4), Evaluate (2.2) và Demo (1.5)
import module này để chuẩn hóa tọa độ 4 đỉnh và kiểm tra tính hợp lệ của OCRResult.
"""

from __future__ import annotations

from typing import Any
import numpy as np

# Hằng số chuẩn dùng chung giữa các module
DONT_CARE_TOKEN: str = "###"

REQUIRED_OCR_RESULT_KEYS: tuple[str, ...] = (
    "model_name",
    "boxes",
    "texts",
    "scores",
    "det_scores",
    "inference_ms",
    "stage_timings_ms",
    "intermediates",
)

INTERMEDIATE_KEYS: tuple[str, ...] = (
    "1_original",
    "2_preprocessed",
    "3_detection_overlay",
    "4_warped_crops",
    "5_final",
)

STAGE_TIMING_KEYS: tuple[str, ...] = (
    "preprocess",
    "detection",
    "warp",
    "recognition",
    "postprocess",
)


def order_quad_points(pts: Any) -> list[list[int]]:
    """
    Sắp xếp 4 đỉnh đa giác bất kỳ về đúng thứ tự chuẩn theo chiều kim đồng hồ:
        [Top-Left, Top-Right, Bottom-Right, Bottom-Left]

    Args:
        pts: Mảng/list shape (4, 2) chứa tọa độ [x, y].

    Returns:
        Danh sách 4 đỉnh dạng [[x_tl, y_tl], [x_tr, y_tr], [x_br, y_br], [x_bl, y_bl]] kiểu int.
    """
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)

    # Sắp theo trục x để chia thành 2 điểm bên trái và 2 điểm bên phải
    x_sorted = arr[np.argsort(arr[:, 0]), :]
    left_two = x_sorted[:2, :]
    right_two = x_sorted[2:, :]

    # Trong 2 điểm bên trái: y nhỏ hơn là Top-Left, y lớn hơn là Bottom-Left
    tl, bl = left_two[np.argsort(left_two[:, 1]), :]

    # Trong 2 điểm bên phải: điểm gần TL hơn theo khoảng cách Euclidean hoặc y nhỏ hơn
    # Dùng so sánh theo góc/khoảng cách từ TL để bền vững kể cả khi box xoay gần 45 độ
    d_to_tl = np.linalg.norm(right_two - tl, axis=1)
    if abs(right_two[0, 1] - right_two[1, 1]) > 1e-3:
        tr, br = right_two[np.argsort(right_two[:, 1]), :]
    else:
        tr, br = right_two[np.argsort(d_to_tl), :]

    ordered = np.array([tl, tr, br, bl], dtype=np.float32)
    return [[int(round(float(x))), int(round(float(y)))] for x, y in ordered]


def build_empty_result(
    model_name: str,
    image_bgr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Khởi tạo một dict OCRResult hợp lệ với giá trị rỗng mặc định."""
    intermediates: dict[str, Any] = {}
    if image_bgr is not None:
        intermediates = {
            "1_original": image_bgr.copy(),
            "2_preprocessed": image_bgr.copy(),
            "3_detection_overlay": image_bgr.copy(),
            "4_warped_crops": [],
            "5_final": image_bgr.copy(),
        }

    return {
        "model_name": str(model_name),
        "boxes": [],
        "texts": [],
        "scores": [],
        "det_scores": [],
        "inference_ms": 0.0,
        "stage_timings_ms": {k: 0.0 for k in STAGE_TIMING_KEYS},
        "intermediates": intermediates,
        "meta": {},
    }


def validate_ocr_result(
    result: dict[str, Any],
    require_intermediates: bool = False,
) -> tuple[bool, list[str]]:
    """
    Kiểm tra một dict kết quả trả về từ CoreOCR / ImprovedOCR / TraditionalOCR
    có tuân thủ đúng đặc tả trong spec.md hay không.

    Returns:
        (is_valid, list_of_error_messages)
    """
    errors: list[str] = []

    if not isinstance(result, dict):
        return False, ["OCRResult phải là kiểu dict."]

    for key in REQUIRED_OCR_RESULT_KEYS:
        if key not in result:
            errors.append(f"Thiếu khóa bắt buộc: '{key}'.")

    if errors:
        return False, errors

    boxes = result["boxes"]
    texts = result["texts"]
    scores = result["scores"]
    det_scores = result["det_scores"]

    n = len(boxes)
    if not (len(texts) == n and len(scores) == n and len(det_scores) == n):
        errors.append(
            f"Độ dài không khớp: boxes={n}, texts={len(texts)}, "
            f"scores={len(scores)}, det_scores={len(det_scores)}."
        )

    for idx, box in enumerate(boxes):
        if not isinstance(box, (list, tuple, np.ndarray)) or len(box) != 4:
            errors.append(f"boxes[{idx}] phải có đúng 4 đỉnh [[x,y], ...].")
            break
        for pt in box:
            if not isinstance(pt, (list, tuple, np.ndarray)) or len(pt) != 2:
                errors.append(f"boxes[{idx}] chứa đỉnh không hợp lệ (cần [x, y]).")
                break

    for idx, sc in enumerate(scores):
        if not (0.0 <= float(sc) <= 1.0):
            errors.append(f"scores[{idx}]={sc} nằm ngoài khoảng [0.0, 1.0].")
            break

    for idx, dsc in enumerate(det_scores):
        if not (0.0 <= float(dsc) <= 1.0):
            errors.append(f"det_scores[{idx}]={dsc} nằm ngoài khoảng [0.0, 1.0].")
            break

    if float(result["inference_ms"]) < 0.0:
        errors.append("inference_ms không được âm.")

    timings = result["stage_timings_ms"]
    if not isinstance(timings, dict):
        errors.append("stage_timings_ms phải là dict.")
    else:
        for k in STAGE_TIMING_KEYS:
            if k not in timings:
                errors.append(f"stage_timings_ms thiếu khóa '{k}'.")

    intermediates = result["intermediates"]
    if not isinstance(intermediates, dict):
        errors.append("intermediates phải là dict.")
    elif require_intermediates:
        for k in INTERMEDIATE_KEYS:
            if k not in intermediates:
                errors.append(f"intermediates thiếu khóa bắt buộc '{k}'.")

    return len(errors) == 0, errors


def validate_gt_dataset(gt_data: dict[str, Any]) -> tuple[bool, list[str]]:
    """
    Kiểm tra cấu trúc file data/gt_standard.json do Mục 2.1 (Tài) xuất ra
    đảm bảo tương thích 100% với src/evaluate.py (Mục 2.2 — Duy).
    """
    errors: list[str] = []
    if not isinstance(gt_data, dict):
        return False, ["gt_standard.json phải có root là JSON object."]

    if "images" not in gt_data or not isinstance(gt_data["images"], list):
        return False, ["gt_standard.json thiếu danh sách 'images'."]

    required_img_keys = ("image_id", "file_path", "source", "category", "split", "width", "height", "annotations")
    for idx, item in enumerate(gt_data["images"][:50]):  # kiểm tra nhanh mẫu 50 ảnh đầu
        for k in required_img_keys:
            if k not in item:
                errors.append(f"images[{idx}] thiếu khóa '{k}'.")
                break
        for a_idx, ann in enumerate(item.get("annotations", [])):
            if "box" not in ann or "text" not in ann or "ignore" not in ann:
                errors.append(f"images[{idx}].annotations[{a_idx}] thiếu box/text/ignore.")
                break
            if len(ann["box"]) != 4:
                errors.append(f"images[{idx}].annotations[{a_idx}].box không đủ 4 đỉnh.")
                break

    return len(errors) == 0, errors


if __name__ == "__main__":
    # Tự kiểm tra hợp đồng dữ liệu (Self-check)
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    sample = build_empty_result("core_craft_crnn", dummy_img)
    sample["boxes"] = [order_quad_points([[260, 48], [120, 45], [118, 89], [258, 92]])]
    sample["texts"] = ["COFFEE"]
    sample["scores"] = [0.95]
    sample["det_scores"] = [0.91]
    sample["inference_ms"] = 120.5

    ok, errs = validate_ocr_result(sample, require_intermediates=True)
    assert ok, f"Schema validation failed: {errs}"
    assert sample["boxes"][0] == [[120, 45], [260, 48], [258, 92], [118, 89]]
    print("[OK] src/schema.py self-check passed! Ordered box:", sample["boxes"][0])
