import cv2
import numpy as np
import pytesseract
import easyocr
from pathlib import Path
import json
import warnings
from ocr_pipeline.edge_cases import validate_ocr
warnings.filterwarnings('ignore')

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
TESS_CONFIG = "--oem 3 --psm 6"
EASY_LANGUAGES = ['en']

_easy_reader = None

def get_easy_reader():
    global _easy_reader
    if _easy_reader is None:
        _easy_reader = easyocr.Reader(EASY_LANGUAGES, gpu=False)
    return _easy_reader

def run_tesseract(img, config=TESS_CONFIG):
    text = pytesseract.image_to_string(img, config=config)

    conf_data = pytesseract.image_to_data(
        img,
        config=config,
        output_type=pytesseract.Output.DATAFRAME
    )

    valid = conf_data[
        (conf_data['conf'] > 0) &
        (conf_data['text'].str.strip() != '')
    ]

    avg_conf = float(valid['conf'].mean()) / 100 if not valid.empty else 0.0

    return text.strip(), conf_data, round(avg_conf, 4)

def run_easyocr(img):
    reader = get_easy_reader()
    results = reader.readtext(img)

    lines = []
    confs = []

    for (bbox, text, conf) in results:
        lines.append(text)
        confs.append(conf)

    full_text = "\n".join(lines)
    avg_conf = float(np.mean(confs)) if confs else 0.0

    return full_text.strip(), results, round(avg_conf, 4)


def pick_best_engine(tess_text, tess_conf, easy_text, easy_conf):
    if tess_conf > easy_conf + 0.05:
        return "tesseract", tess_text, tess_conf
    else:
        return "easyocr", easy_text, easy_conf

def run_ocr(image_path):
    image_path = Path(image_path)

    result = {
        "filename": image_path.name,
        "status": "failed",
        "engine": None,
        "text": None,
        "confidence": None,
        "tesseract": {"text": None, "confidence": None},
        "easyocr": {"text": None, "confidence": None},
        "edge_case_flags": [],
        "error": None
    }

    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        result["error"] = "load_failed"
        return result

    try:
        tess_text, _, tess_conf = run_tesseract(img)
        result["tesseract"] = {"text": tess_text, "confidence": tess_conf}
    except Exception as e:
        tess_text, tess_conf = "", 0.0
        result["tesseract"]["error"] = str(e)

    try:
        easy_text, _, easy_conf = run_easyocr(img)
        result["easyocr"] = {"text": easy_text, "confidence": easy_conf}
    except Exception as e:
        easy_text, easy_conf = "", 0.0
        result["easyocr"]["error"] = str(e)

    engine, best_text, best_conf = pick_best_engine(
        tess_text, tess_conf,
        easy_text, easy_conf
    )

    ocr_check = validate_ocr(best_text, best_conf)
    if not ocr_check["passed"]:
        result["error"] = ocr_check["reason"]
        result["edge_case_flags"] = ocr_check["flags"]
        return result

    result["engine"] = engine
    result["text"] = best_text
    result["confidence"] = best_conf
    result["edge_case_flags"] = ocr_check["flags"]
    result["status"] = "success"

    return result

def run_ocr_folder(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted([
        p for p in input_dir.iterdir()
        if p.suffix.lower() in SUPPORTED_EXTENSIONS
    ])

    all_results = {}
    success_count = 0

    for i, img_path in enumerate(image_paths, 1):
        print(f"[{i}/{len(image_paths)}] {img_path.name}")
        result = run_ocr(img_path)
        all_results[img_path.name] = result

        if result["status"] == "success":
            success_count += 1
            print(f"  Engine: {result['engine']} | Conf: {result['confidence']:.4f} | Words: {len(result['text'].split())}")
        else:
            print(f"  Failed: {result['error']}")

        if result["edge_case_flags"]:
            print(f"  Flags: {result['edge_case_flags']}")

    out_path = output_dir / "ocr_raw_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)

    avg_conf = np.mean([
        v["confidence"] for v in all_results.values()
        if v["confidence"] is not None
    ])

    return {
        "total": len(image_paths),
        "success": success_count,
        "failed": len(image_paths) - success_count,
        "avg_confidence": round(float(avg_conf), 4),
        "results": all_results
    }