import numpy as np
import cv2 


def detect_on_tile(
    img_bgr: np.ndarray, #obraz kafla w formacie BGR (tak jak zwraca cv2.imdecode)
    processor,
    image_id: str,
    tile_x: int,
    tile_y: int,
    tile_w: int,
    tile_h: int,
    contour_area_threshold: int = 20, #minimalna powierdzchnia  konturu w pikselach kafla aby uznać go za wykrycie
) -> list[dict]:

    actual_h, actual_w = img_bgr.shape[:2]
    scale_x = tile_w/actual_w
    scale_y = tile_h/actual_h

    result = processor.execute_cams_pred(img_bgr)
    score = result.classification_scores[0]
    cam_matrix = result.global_cams[0]

    detections =[]

    # Processing CAM maps to bboxes
    cam_8bit =np.uint8 (255* cam_matrix)
    _, thresholded = cv2.threshold(cam_8bit, 128, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        if cv2.contourArea(contour) <= contour_area_threshold:
            continue

        crop_x, crop_y, crop_w, crop_h = cv2.boundingRect(contour)

        #position in the whole photo, not only tile
        global_x = tile_x + int(crop_x * scale_x)
        global_y = tile_y + int(crop_y * scale_y)
        global_w = int(crop_w * scale_x)
        global_h = int(crop_h * scale_y)

        #add_detection(image_id, preprocessing_type, global_x, global_y, global_w, global_h, float(score))

        detections.append(
        {
            "x": global_x,
            "y": global_y,
            "width": global_w,
            "height": global_h,
            "confidence": float(score),
        }
    )

    return detections

def tile_grid(x: int, y:int, w:int, h:int, tile_size:int, overlap: int = 0):

    if overlap >= tile_size:
        raise ValueError("overlap musi być mniejszy niż tile_size")

    if w < tile_size or h < tile_size:
        raise ValueError(
            f"Obszar ({w}x{h}) jest mniejszy niż tile_size ({tile_size}) - "
            f"brak sensownej siatki kafli o pełnym rozmiarze."
        )

    step = tile_size - overlap

    def anchored_starts(start: int, length: int) -> list[int]:
        starts = list(range(start, start + length - tile_size, step))
        starts.append(start + length - tile_size) #adding the last full tile to the list
        return starts

    x_starts = anchored_starts(x, w)
    y_starts = anchored_starts(y, h)

    for tile_x in x_starts:
        for tile_y in y_starts:
            yield tile_x, tile_y, tile_size, tile_size

def _iou(box_a: dict, box_b: dict) -> float:
    """Intersection over Union dwóch wykryć w formacie {x, y, width, height}."""
    ax1, ay1 = box_a["x"], box_a["y"]
    ax2, ay2 = ax1 + box_a["width"], ay1 + box_a["height"]
    bx1, by1 = box_b["x"], box_b["y"]
    bx2, by2 = bx1 + box_b["width"], by1 + box_b["height"]

    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    if inter_area == 0:
        return 0.0

    area_a = box_a["width"] * box_a["height"]
    area_b = box_b["width"] * box_b["height"]
    union_area = area_a + area_b - inter_area

    return inter_area / union_area if union_area > 0 else 0.0

def deduplicate_detections(detections:list[dict], iou_threshold: float =0.3) -> list[dict]:

    sorted_detections = sorted(detections, key=lambda d: d["confidence"], reverse = True)
    kept: list[dict] = []

    for candidate in sorted_detections:
        if all(_iou(candidate, existing) <= iou_threshold for existing in kept):
            kept.append(candidate)

    return kept