import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from carbon_utils import CarbonMeasurement, save_json, sha256_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/raw/contact_prediction_binary_casp16/casp16-00000-of-00001.parquet")
    parser.add_argument("--validation", default="results/raw/v3_casp16_label_validation.json")
    parser.add_argument("--native-dir", default="data/raw/casp16/native")
    parser.add_argument("--output-dir", default="data/casp16_holdout")
    parser.add_argument("--canonical-comparison", default="results/raw/v3_canonical_dataset_comparison.json")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    with CarbonMeasurement("v3_casp16_holdout_preparation") as measurement:
        rows = pq.read_table(args.dataset).to_pylist()
        validation = json.loads(Path(args.validation).read_text(encoding="utf-8"))
        verified_ids = set(validation["summary"]["verified_row_ids"])
        output_dir.mkdir(parents=True, exist_ok=True)
        native_output = output_dir / "native"
        native_output.mkdir(exist_ok=True)
        records = []
        native_hashes = {}
        for result in validation["results"]:
            index = result["row"]
            if index not in verified_ids:
                continue
            best = result["best"]
            source = Path(args.native_dir) / f"{best['target']}.pdb"
            destination = native_output / source.name
            if not destination.exists():
                shutil.copyfile(source, destination)
            native_hashes[source.name] = sha256_file(destination)
            records.append({
                "row": index,
                "target": best["target"],
                "model": best["model"],
                "chain": best["chain"],
                "sequence": rows[index]["seq"],
                "contacts": rows[index]["label"],
                "native_sequence_identity": best["identity"],
                "native_contact_f1": best["f1"],
                "native_contact_precision": best["precision"],
                "native_contact_recall": best["recall"],
                "native_sha256": native_hashes[source.name],
            })
        targets = sorted({record["target"] for record in records})
        canonical = json.loads(Path(args.canonical_comparison).read_text(encoding="utf-8"))
        manifest = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "sealed_before_prediction_metrics",
            "prediction_metrics_computed": False,
            "source_dataset": "davidhd/contact_prediction_binary_casp16",
            "source_dataset_sha256": sha256_file(args.dataset),
            "canonical_training_comparison": {split: canonical[split] for split in ["train", "valid", "test"]},
            "native_validation": validation["summary"],
            "row_count": len(records),
            "unique_sequence_count": len({record["sequence"] for record in records}),
            "target_count": len(targets),
            "targets": targets,
            "native_sha256": native_hashes,
            "primary_aggregation": "Macro average over unique native targets; row-level metrics secondary",
            "excluded_row_ids": sorted(set(range(len(rows))) - verified_ids),
            "exclusion_reason": "No accessible native PDB or insufficient independent label validation",
        }
    manifest["carbon"] = measurement.summary()
    save_json(output_dir / "proteins.json", {"schema_version": 1, "records": records})
    save_json(output_dir / "manifest.json", manifest)
    print(json.dumps({key: value for key, value in manifest.items() if key not in ["native_sha256", "canonical_training_comparison", "native_validation"]}, indent=2))


if __name__ == "__main__":
    main()
