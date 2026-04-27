import re
import json
import numpy as np
from pathlib import Path
from ocr_pipeline.edge_cases import validate_extraction

LOW_CONF_THRESHOLD = 0.7

def extract_store_name(text, ocr_conf):
    lines = [l.strip() for l in text.split("\n") if l.strip()]

    if not lines:
        return {"value": None, "confidence": 0.0, "flagged": True}

    store_name = lines[0]
    conf = ocr_conf

    if store_name.isupper():
        conf = min(1.0, conf + 0.05)
    if 3 <= len(store_name) <= 40:
        conf = min(1.0, conf + 0.05)
    else:
        conf = max(0.0, conf - 0.1)

    conf = round(conf, 4)
    return {"value": store_name, "confidence": conf, "flagged": conf < LOW_CONF_THRESHOLD}

def extract_date(text, ocr_conf):
    patterns = [
        r'\b(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})\b',
        r'\b(\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2})\b',
        r'\b(\d{1,2}\s(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s\d{2,4})\b',
        r'\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s\d{1,2},?\s\d{2,4})\b',
        r'\b(\d{1,2}\.\d{1,2}\.\d{2,4})\b',
        r'\b(\d{8})\b',
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            conf = round(min(1.0, ocr_conf + 0.1), 4)
            return {"value": match.group(1), "confidence": conf, "flagged": conf < LOW_CONF_THRESHOLD}

    return {"value": None, "confidence": 0.0, "flagged": True}

def extract_total(text, ocr_conf):
    patterns = [
        r'(?:grand\s*total|total\s*amount|net\s*total|total)[^\d]{0,10}([\$£€₹]?\s*\d+[\.,]\d{2})',
        r'(?:amount\s*due|amount\s*payable|balance\s*due)[^\d]{0,10}([\$£€₹]?\s*\d+[\.,]\d{2})',
        r'(?:total)[^\d]{0,5}([\$£€₹]?\s*\d+[\.,]\d{2})',
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            conf = round(min(1.0, ocr_conf + 0.15), 4)
            return {"value": match.group(1).strip(), "confidence": conf, "flagged": conf < LOW_CONF_THRESHOLD}

    all_amounts = re.findall(r'[\$£€₹]?\s*(\d+[\.,]\d{2})', text)
    if all_amounts:
        amounts_float = []
        for a in all_amounts:
            try:
                amounts_float.append(float(a.replace(',', '.')))
            except:
                pass
        if amounts_float:
            conf = round(max(0.0, ocr_conf - 0.1), 4)
            return {"value": str(max(amounts_float)), "confidence": conf, "flagged": conf < LOW_CONF_THRESHOLD}

    return {"value": None, "confidence": 0.0, "flagged": True}

def extract_items(text, ocr_conf):
    skip_keywords = [
        'total', 'tax', 'vat', 'gst', 'subtotal', 'cash',
        'change', 'thank', 'welcome', 'receipt', 'invoice',
        'date', 'time', 'phone', 'address', 'www', 'http'
    ]

    item_pattern = re.compile(
        r'^(.{2,30}?)\s+([\$£€₹]?\s*\d+[\.,]\d{2})\s*$',
        re.IGNORECASE
    )

    items = []

    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if any(kw in line.lower() for kw in skip_keywords):
            continue
        match = item_pattern.match(line)
        if match:
            item_name = match.group(1).strip()
            item_price = match.group(2).strip()
            if len(item_name) < 2:
                continue
            items.append({"name": item_name, "price": item_price})

    conf = round(ocr_conf * (0.9 if items else 0.4), 4)
    return {"value": items, "confidence": conf, "flagged": conf < LOW_CONF_THRESHOLD or len(items) == 0}

def extract_fields(ocr_result):
    text = ocr_result.get("text", "") or ""
    ocr_conf = ocr_result.get("confidence", 0.5)
    filename = ocr_result.get("filename", "")

    if not text.strip():
        return {
            "filename": filename,
            "overall_confidence": 0.0,
            "flagged_fields": ["store_name", "date", "items", "total_amount"],
            "edge_case_warnings": ["empty_text"],
            "edge_case_passed": False,
            "store_name": {"value": None, "confidence": 0.0, "flagged": True},
            "date": {"value": None, "confidence": 0.0, "flagged": True},
            "items": {"value": [], "confidence": 0.0, "flagged": True},
            "total_amount": {"value": None, "confidence": 0.0, "flagged": True}
        }

    store = extract_store_name(text, ocr_conf)
    date = extract_date(text, ocr_conf)
    total = extract_total(text, ocr_conf)
    items = extract_items(text, ocr_conf)

    field_confs = [store["confidence"], date["confidence"], total["confidence"]]
    overall_conf = round(float(np.mean(field_confs)), 4)

    flagged_fields = [
        field for field, val in {
            "store_name": store,
            "date": date,
            "total_amount": total,
            "items": items
        }.items() if val["flagged"]
    ]

    extracted = {
        "filename": filename,
        "overall_confidence": overall_conf,
        "flagged_fields": flagged_fields,
        "store_name": store,
        "date": date,
        "items": items,
        "total_amount": total
    }

    validation = validate_extraction(extracted)
    extracted["edge_case_warnings"] = validation["warnings"]
    extracted["edge_case_passed"] = validation["passed"]

    return extracted

def extract_all(ocr_results, output_dir=None):
    output_dir = Path(output_dir) if output_dir else None
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    all_extracted = {}

    for filename, ocr_result in ocr_results.items():
        print(f"Extracting: {filename}")

        extracted = extract_fields(ocr_result)
        all_extracted[filename] = extracted

        print(f"  Store : {extracted['store_name']['value']} ({extracted['store_name']['confidence']})")
        print(f"  Date  : {extracted['date']['value']} ({extracted['date']['confidence']})")
        print(f"  Total : {extracted['total_amount']['value']} ({extracted['total_amount']['confidence']})")
        print(f"  Items : {len(extracted['items']['value'])} found")

        if extracted["flagged_fields"]:
            print(f"  Flagged: {extracted['flagged_fields']}")
        if extracted["edge_case_warnings"]:
            print(f"  Warnings: {extracted['edge_case_warnings']}")

        if output_dir:
            stem = Path(filename).stem
            out_path = output_dir / f"{stem}_extracted.json"
            with open(out_path, "w") as f:
                json.dump(extracted, f, indent=2)

    if output_dir:
        combined_path = output_dir / "all_extracted.json"
        with open(combined_path, "w") as f:
            json.dump(all_extracted, f, indent=2)

    return all_extracted