import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from carbon_utils import CarbonMeasurement, save_json
from data.casp16_utils import align_query_to_target, contact_pairs, pair_classification, read_pdb_chains, remap_contacts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/raw/contact_prediction_binary_casp16/casp16-00000-of-00001.parquet")
    parser.add_argument("--native-dir", default="data/raw/casp16/native")
    parser.add_argument("--output", default="results/raw/v3_casp16_label_validation.json")
    parser.add_argument("--threshold", type=float, default=8.0)
    args = parser.parse_args()
    rows = pq.read_table(args.dataset).to_pylist()
    with CarbonMeasurement("v3_casp16_label_validation") as measurement:
        native = []
        for path in sorted(Path(args.native_dir).glob("*.pdb")):
            for chain in read_pdb_chains(path):
                native.append({
                    "target": path.stem,
                    "model": chain["model"],
                    "chain": chain["chain"],
                    "sequence": chain["sequence"],
                    "contacts": contact_pairs(chain["coordinates"], args.threshold),
                    "length": len(chain["sequence"]),
                })
        results = []
        for index, row in enumerate(rows):
            reference = {tuple(pair) for pair in row["label"]}
            candidates = []
            for chain in native:
                alignment = align_query_to_target(row["seq"], chain["sequence"])
                if alignment["identity"] < 0.5 or not alignment["mapping"]:
                    continue
                predicted = remap_contacts(chain["contacts"], alignment["mapping"])
                classification = pair_classification(reference, predicted)
                candidates.append({
                    "target": chain["target"],
                    "model": chain["model"],
                    "chain": chain["chain"],
                    "native_length": chain["length"],
                    "identity": alignment["identity"],
                    "edit_distance": alignment["edit_distance"],
                    "locations": alignment["locations"],
                    "cigar": alignment["cigar"],
                    "mapped_residues": len(alignment["mapping"]),
                    **classification,
                })
            candidates.sort(key=lambda item: (item["f1"], item["identity"]), reverse=True)
            best = candidates[0] if candidates else None
            results.append({"row": index, "length": len(row["seq"]), "label_count": len(reference), "best": best, "alternatives": candidates[1:4]})
            if best:
                print(index, best["target"], best["model"], best["chain"], f"identity={best['identity']:.4f}", f"F1={best['f1']:.4f}", f"P={best['precision']:.4f}", f"R={best['recall']:.4f}")
            else:
                print(index, "NO MATCH")
        verified = [result for result in results if result["best"] and result["best"]["identity"] >= 0.9 and result["best"]["f1"] >= 0.9]
    summary = {
        "rows": len(rows),
        "native_chains": len(native),
        "verified_rows": len(verified),
        "verified_row_ids": [result["row"] for result in verified],
        "mean_best_f1": sum(result["best"]["f1"] for result in results if result["best"]) / max(1, sum(result["best"] is not None for result in results)),
        "threshold": args.threshold,
        "carbon": measurement.summary(),
    }
    save_json(args.output, {"summary": summary, "results": results})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
