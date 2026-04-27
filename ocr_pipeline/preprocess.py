import cv2
import numpy as np
import imutils
from pathlib import Path
from ocr_pipeline.edge_cases import validate_image

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def resize_image(img, max_width=1200):
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        img = cv2.resize(img, (max_width, int(h * scale)), interpolation=cv2.INTER_LANCZOS4)
    return img


def to_grayscale(img):
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def remove_noise(img_gray):
    blurred = cv2.GaussianBlur(img_gray, (3, 3), 0)
    return cv2.medianBlur(blurred, 3)


def enhance_contrast(img_gray):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img_gray)


def correct_skew(img_gray):
    edges = cv2.Canny(img_gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=100, maxLineGap=10)

    if lines is None:
        return img_gray, 0.0

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 != x1:
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if -45 < angle < 45:
                angles.append(angle)

    if not angles:
        return img_gray, 0.0

    median_angle = float(np.median(angles))

    if abs(median_angle) < 0.5:
        return img_gray, median_angle

    corrected = imutils.rotate_bound(img_gray, -median_angle)
    return corrected, median_angle


def binarize(img_gray):
    return cv2.adaptiveThreshold(
        img_gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=10
    )


def morphological_cleanup(img_binary):
    kernel = np.ones((1, 1), np.uint8)
    cleaned = cv2.morphologyEx(img_binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    return cleaned


def preprocess_receipt(image_path, max_width=1200, save_path=None):
    image_path = Path(image_path)

    metadata = {
        "filename": image_path.name,
        "status": "failed",
        "skew_angle": None,
        "original_shape": None,
        "final_shape": None,
        "saved_to": None,
        "error": None,
        "flags": []
    }

    check = validate_image(image_path)
    if not check["passed"]:
        metadata["error"] = check["reason"]
        metadata["flags"] = check["flags"]
        return None, metadata

    metadata["flags"] = check["flags"]

    img = cv2.imread(str(image_path))
    if img is None:
        metadata["error"] = "load_failed"
        return None, metadata

    metadata["original_shape"] = list(img.shape)

    try:
        img = resize_image(img, max_width)
        img = to_grayscale(img)
        img = remove_noise(img)
        img = enhance_contrast(img)
        img, angle = correct_skew(img)
        img = binarize(img)
        img = morphological_cleanup(img)
    except Exception as e:
        metadata["error"] = f"pipeline_error: {e}"
        return None, metadata

    metadata["skew_angle"] = round(angle, 2)
    metadata["final_shape"] = list(img.shape)
    metadata["status"] = "success"

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), img)
        metadata["saved_to"] = str(save_path)

    return img, metadata


def process_folder(input_dir, output_dir, max_width=1200):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted([
        p for p in input_dir.iterdir()
        if p.suffix.lower() in SUPPORTED_EXTENSIONS
    ])

    all_metadata = {}
    success_count = 0

    for img_path in image_paths:
        save_path = output_dir / f"preprocessed_{img_path.stem}.png"
        _, meta = preprocess_receipt(image_path=img_path, max_width=max_width, save_path=save_path)
        all_metadata[img_path.name] = meta
        if meta["status"] == "success":
            success_count += 1

    return {
        "total": len(image_paths),
        "success": success_count,
        "failed": len(image_paths) - success_count,
        "results": all_metadata
    }