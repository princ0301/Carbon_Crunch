import json
import re
from pathlib import Path
from collections import defaultdict
 
def parse_amount(value: str) -> float:
    if not value:
        return 0.0
    try:
        cleaned = re.sub(r'[£$€₹\s]', '', str(value))
        cleaned = cleaned.replace(',', '.')
        parts = cleaned.split('.')
        if len(parts) > 2:
            cleaned = ''.join(parts[:-1]) + '.' + parts[-1]
        return float(cleaned)
    except:
        return 0.0

def normalize_store_name(name: str) -> str:
    if not name:
        return "unknown"
    name = name.lower().strip()
    name = re.sub(r'[^\w\s]', '', name)
    name = re.sub(r'\s+', ' ', name)
    return name.strip()
 
def generate_summary(all_extracted: dict, output_dir=None) -> dict:
    total_spend = 0.0
    total_transaction = 0
    successful = 0
    spend_per_store = defaultdict(float)
    count_per_store = defaultdict(int)
    all_amounts = []
    flagged_receipts = []
    low_conf_count = 0
    dates_found = 0
    items_found = 0
 
    print(f"  Financial Summary Generator")

    for filename, data in all_extracted.items():
        total_transaction += 1
 
        overall_conf = data.get("overall_confidence", 0)
        if overall_conf < 0.7:
            low_conf_count += 1
 
        if data.get("flagged_fields"):
            flagged_receipts.append({
                "filename" : filename,
                "confidence": overall_conf,
                "flagged" : data["flagged_fields"]
            })
 
        total_field = data.get("total_amount", {})
        total_value = total_field.get("value")
        total_conf = total_field.get("confidence", 0)

        amount = parse_amount(total_value)

        if amount > 0 and total_conf >= 0.5:
            total_spend += amount
            all_amounts.append(amount)
            successful += 1
 
            store_field = data.get("store_name", {})
            store_name = store_field.get("value") or "Unknown"
            store_key = normalize_store_name(store_name)

            spend_per_store[store_key] += amount
            count_per_store[store_key] += 1
 
        if data.get("date", {}).get("value"):
            dates_found += 1
 
        if data.get("items", {}).get("value"):
            items_found += 1
 
    avg_transaction = total_spend / successful if successful > 0 else 0.0
    highest = max(all_amounts) if all_amounts else 0.0
    lowest = min(all_amounts) if all_amounts else 0.0
    unique_stores = len(spend_per_store)
 
    spend_per_store_sorted = dict(
        sorted(spend_per_store.items(), key=lambda x: x[1], reverse=True)
    )
 
    store_details = {
        store: {
            "total_spend" : round(spend_per_store[store], 2),
            "transaction_count": count_per_store[store],
            "avg_transaction" : round(spend_per_store[store] / count_per_store[store], 2)
        }
        for store in spend_per_store_sorted
    }

    summary = {
        "total_transactions" : total_transaction,
        "successful_extractions" : successful,
        "failed_extractions" : total_transaction - successful,
        "total_spend" : round(total_spend, 2),
        "average_transaction" : round(avg_transaction, 2),
        "highest_transaction" : round(highest, 2),
        "lowest_transaction" : round(lowest, 2),
        "unique_stores" : unique_stores,
        "dates_extracted" : dates_found,
        "receipts_with_items" : items_found,
        "low_confidence_count" : low_conf_count,
        "flagged_receipts" : flagged_receipts,
        "spend_per_store" : store_details
    }
 
    print(f"Total transactions : {total_transaction}")
    print(f"Successful extractions : {successful}/{total_transaction}")
    print(f"Total spend : {total_spend:.2f}")
    print(f"Average transaction : {avg_transaction:.2f}")
    print(f"Highest transaction : {highest:.2f}")
    print(f"Lowest transaction : {lowest:.2f}")
    print(f"Unique stores : {unique_stores}")
    print(f"Dates extracted : {dates_found}/{total_transaction}")
    print(f"Receipts with items : {items_found}/{total_transaction}")
    print(f"Low confidence count : {low_conf_count}")
    print()

    if store_details:
        print(f"Spend per store:")
        for store, details in store_details.items():
            print(f"{store:<30} "
                  f"total={details['total_spend']:.2f}  "
                  f"txns={details['transaction_count']}  "
                  f"avg={details['avg_transaction']:.2f}")
 
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "financial_summary.json"
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\n  Summary saved → {out_path}")

    return summary