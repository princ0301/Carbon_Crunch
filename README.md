# Carbon Crunch — Receipt OCR Pipeline

## Approach

The pipeline is split into four stages that run sequentially.

**Stage 1 — Image Preprocessing**
Each receipt image is resized, converted to grayscale, denoised using Gaussian and median blur, contrast-enhanced using CLAHE, deskewed using Hough Line Transform, and binarized using adaptive thresholding. This prepares noisy real-world receipt photos for accurate OCR.

**Stage 2 — OCR**
Two OCR engines run on each preprocessed image — Tesseract (v5.5) with LSTM mode and EasyOCR. The engine with higher average word-level confidence is automatically selected as the final output for that receipt.

**Stage 3 — Field Extraction**
Regex patterns and heuristics extract four fields from raw OCR text — store name, date, line items with prices, and total amount. Each field is assigned a confidence score based on OCR confidence, pattern match strength, and keyword detection. Fields below 0.7 confidence are flagged.

**Stage 4 — Financial Summary**
Extracted totals are aggregated across all receipts to produce total spend, average transaction value, highest and lowest transaction, transaction count, and spend broken down per store.

---

## Tools Used

| Tool | Purpose |
|---|---|---|
| OpenCV | Image preprocessing |
| Tesseract | OCR engine |
| pytesseract | Tesseract Python wrapper |
| EasyOCR | OCR engine |
| imutils | Skew correction |
| NumPy | Array operations |
| Pandas | Confidence data handling |
| Matplotlib | Visualizations |

---

## Project Structure

```
Carbon_Crunch/
├── notebook/
│   ├── preprocessor.ipynb      ← image preprocessing demo
│   ├── ocr.ipynb               ← OCR engine demo
│   ├── extractor.ipynb         ← field extraction demo
│   └── evaluation.ipynb        ← pipeline evaluation and charts
├── ocr_pipeline/
│   ├── preprocess.py           ← image cleaning module
│   ├── ocr.py                  ← OCR engine wrapper
│   ├── extractor.py            ← field extraction + confidence
│   ├── summarizer.py           ← financial summary
│   └── edge_cases.py           ← edge case validation
├── outputs/
│   ├── ocr_raw_results.json    ← raw OCR output per receipt
│   ├── all_extracted.json      ← extracted fields per receipt
│   └── financial_summary.json  ← aggregated financial summary
├── data/
│   ├── raw/                    ← original receipt images
│   └── preprocessed/           ← cleaned images
├── run_pipeline.py             ← end-to-end pipeline runner
├── download_data.py            ← dataset downloader
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Download dataset
python download_data.py

# Run full pipeline
python run_pipeline.py

# Skip preprocessing and OCR if already done
python run_pipeline.py --skip-preprocess --skip-ocr
```

---

## Results

| Metric | Value |
|---|---|
| Total receipts | 371 |
| Store name found | 371/371 (100%) |
| Total amount found | 366/371 (98.6%) |
| Date found | 217/371 (58.5%) |
| Items found | 132/371 (35.6%) |
| Avg OCR confidence | 0.6357 |

---

## Confidence Scoring

Each extracted field is assigned a confidence score between 0 and 1 based on three factors.

**OCR confidence** — word-level confidence scores provided by Tesseract and EasyOCR are averaged to produce a base score for each receipt.

**Pattern validation** — fields matched by strong regex patterns (date formats, currency symbols, total keywords) receive a confidence boost of 0.1 to 0.15. Fields extracted via fallback heuristics receive a penalty.

**Keyword heuristics** — presence of keywords like TOTAL, AMOUNT DUE, GRAND TOTAL near a value increases confidence. Store names in all-caps or within expected length ranges are boosted.

Fields with confidence below 0.7 are flagged in the output JSON for review.

---

## Edge Case Handling

The pipeline handles the following edge cases gracefully without crashing.

**Missing or corrupted files** — files that do not exist, are zero bytes, or cannot be loaded are skipped with an error reason logged in the output.

**Blank or overexposed images** — images where more than 98% of pixels are white are detected as blank and skipped before OCR runs.

**Blurry images** — blur is detected using Laplacian variance. Images below the blur threshold are flagged in the output but still processed.

**Empty OCR output** — receipts where OCR returns empty or near-empty text are flagged as unreadable and all fields are returned as null with zero confidence.

**Missing fields** — receipts where no total, date, or store name can be found still produce a valid JSON output with null values and flagged fields rather than crashing.

**Unusual layouts** — when keyword-based total extraction fails, the pipeline falls back to finding the largest currency value in the text.

---

## Challenges Faced

**Low OCR confidence on noisy images**
Many receipts had poor lighting, blur, or crumpling which reduced OCR accuracy significantly. CLAHE contrast enhancement and adaptive thresholding helped but could not fully recover heavily degraded images.

**Date format variety**
Receipts used many different date formats across regions and vendors. The regex patterns cover the most common formats but some locale-specific formats were missed, resulting in dates found for only 58% of receipts.

**Item extraction**
Line item extraction depends on consistent formatting — item name followed by price on the same line. Many receipts used multi-line item descriptions, columns, or non-standard layouts that the current regex approach could not handle, limiting item extraction to 35% of receipts.

**Store name ambiguity**
The heuristic of using the first non-empty line works well for most receipts but fails when receipts start with addresses, phone numbers, or decorative text instead of the store name.

---

## Improvements

**Short term**
- Add more date regex patterns to cover locale-specific formats and improve date extraction beyond 58%
- Use positional OCR data (bounding boxes) from EasyOCR to detect item rows by alignment rather than regex alone
- Add a post-processing spell checker to fix common OCR character errors such as 0 vs O and 1 vs I

**Long term**
- Fine-tune a document understanding model such as LayoutLM or Donut on labeled receipt data for end-to-end extraction without regex
- Train a custom Tesseract model on receipt-specific fonts to improve base OCR accuracy
- Add a feedback loop where low-confidence extractions are flagged for human review and used to improve the model over time