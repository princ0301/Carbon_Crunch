import cv2
import numpy as np
from pathlib import Path

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
MIN_IMAGE_SIZE = 100
BLUR_THRESHOLD = 50.0
MIN_TEXT_LENGTH = 10
MIN_CONFIDENCE = 0.1


def check_image_file(image_path) -> dict:
    image_path = Path(image_path)
    result = {"valid": True, "reason": None}

    if not image_path.exists():
        result["valid"] = False
        result["reason"] = "file_not_found"
        return result

    if image_path.stat().st_size == 0:
        result["valid"] = False
        result["reason"] = "file_empty"
        return result

    if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        result["valid"] = False
        result["reason"] = "unsupported_format"
        return result

    return result


def check_image_quality(img: np.ndarray) -> dict:
    result = {"valid": True, "reason": None, "flags": []}

    if img is None:
        result["valid"] = False
        result["reason"] = "load_failed"
        return result

    h, w = img.shape[:2]
    if h < MIN_IMAGE_SIZE or w < MIN_IMAGE_SIZE:
        result["valid"] = False
        result["reason"] = "too_small"
        result["flags"].append(f"size_{w}x{h}")
        return result

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    if blur_score < BLUR_THRESHOLD:
        result["flags"].append(f"blurry_{round(blur_score, 2)}")

    mean_brightness = float(np.mean(gray))
    if mean_brightness < 30:
        result["flags"].append("too_dark")
    elif mean_brightness > 230:
        result["flags"].append("overexposed")

    non_white = np.sum(gray < 250)
    total_pixels = h * w
    if non_white / total_pixels < 0.02:
        result["valid"] = False
        result["reason"] = "blank_image"
        return result

    return result


def check_ocr_output(text: str, confidence: float) -> dict:
    result = {"valid": True, "reason": None, "flags": []}

    if not text or text.strip() == "":
        result["valid"] = False
        result["reason"] = "empty_text"
        return result

    cleaned = text.strip()
    if len(cleaned) < MIN_TEXT_LENGTH:
        result["valid"] = False
        result["reason"] = "too_short"
        result["flags"].append(f"length_{len(cleaned)}")
        return result

    alpha_count = sum(c.isalpha() for c in cleaned)
    if alpha_count / len(cleaned) < 0.1:
        result["valid"] = False
        result["reason"] = "unreadable"
        result["flags"].append("mostly_symbols")
        return result

    if confidence < MIN_CONFIDENCE:
        result["valid"] = False
        result["reason"] = "very_low_confidence"
        result["flags"].append(f"conf_{confidence}")
        return result

    non_ascii = sum(1 for c in cleaned if ord(c) > 127)
    if non_ascii / len(cleaned) > 0.5:
        result["flags"].append("possibly_non_english")

    return result


def check_extracted_fields(extracted: dict) -> dict:
    result = {"valid": True, "warnings": []}

    store = extracted.get("store_name", {}).get("value")
    date = extracted.get("date", {}).get("value")
    total = extracted.get("total_amount", {}).get("value")
    items = extracted.get("items", {}).get("value", [])

    if not store:
        result["warnings"].append("store_name_missing")
    if not date:
        result["warnings"].append("date_missing")
    if not total:
        result["warnings"].append("total_missing")
    if not items:
        result["warnings"].append("items_missing")

    if not store and not date and not total:
        result["valid"] = False
        result["reason"] = "all_fields_missing"

    return result


def validate_image(image_path) -> dict:
    report = {
        "filename": Path(image_path).name,
        "passed": False,
        "stage": None,
        "reason": None,
        "flags": []
    }

    file_check = check_image_file(image_path)
    if not file_check["valid"]:
        report["stage"] = "file"
        report["reason"] = file_check["reason"]
        return report

    img = cv2.imread(str(image_path))
    quality_check = check_image_quality(img)
    if not quality_check["valid"]:
        report["stage"] = "quality"
        report["reason"] = quality_check["reason"]
        report["flags"] = quality_check["flags"]
        return report

    report["flags"] = quality_check["flags"]
    report["passed"] = True
    report["stage"] = "ok"
    return report


def validate_ocr(text: str, confidence: float) -> dict:
    report = {"passed": False, "reason": None, "flags": []}

    ocr_check = check_ocr_output(text, confidence)
    if not ocr_check["valid"]:
        report["reason"] = ocr_check["reason"]
        report["flags"] = ocr_check["flags"]
        return report

    report["passed"] = True
    report["flags"] = ocr_check["flags"]
    return report


def validate_extraction(extracted: dict) -> dict:
    report = {"passed": False, "warnings": [], "reason": None}

    field_check = check_extracted_fields(extracted)
    if not field_check["valid"]:
        report["reason"] = field_check.get("reason")
        report["warnings"] = field_check["warnings"]
        return report

    report["passed"] = True
    report["warnings"] = field_check["warnings"]
    return report