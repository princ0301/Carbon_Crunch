import argparse
import json
import time
from pathlib import Path

from ocr_pipeline.preprocess import process_folder
from ocr_pipeline.ocr import run_ocr_folder
from ocr_pipeline.extractor import extract_all
from ocr_pipeline.summarizer import generate_summary

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_PREPROCESSED_DIR = Path("data/preprocessed")
DEFAULT_OUTPUT_DIR = Path("outputs")

def run_pipeline(raw_dir, preprocessed_dir, output_dir, skip_preprocess=False, skip_ocr=False, max_width=1200):
    total_start = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not skip_preprocess:
        process_folder(input_dir=raw_dir, output_dir=preprocessed_dir, max_width=max_width)

    if not skip_ocr:
        ocr_summary = run_ocr_folder(input_dir=preprocessed_dir, output_dir=output_dir)
        ocr_results = ocr_summary["results"]
    else:
        ocr_path = output_dir / "ocr_raw_results.json"
        with open(ocr_path, "r") as f:
            ocr_results = json.load(f)

    all_extracted = extract_all(ocr_results=ocr_results, output_dir=output_dir)

    summary = generate_summary(all_extracted=all_extracted, output_dir=output_dir)

    print(f"Done in {round(time.time() - total_start, 1)}s")
    print(f"Receipts: {summary['total_transactions']}")
    print(f"Total spend: {summary['total_spend']}")
    print(f"Unique stores: {summary['unique_stores']}")

    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--output", "-o", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--preprocessed", default=str(DEFAULT_PREPROCESSED_DIR))
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--max-width", type=int, default=1200)
    return parser.parse_args()


def main():
    args = parse_args()
    run_pipeline(
        raw_dir=Path(args.input),
        preprocessed_dir=Path(args.preprocessed),
        output_dir=Path(args.output),
        skip_preprocess=args.skip_preprocess,
        skip_ocr=args.skip_ocr,
        max_width=args.max_width
    )


if __name__ == "__main__":
    main()