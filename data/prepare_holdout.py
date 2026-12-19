import argparse
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import edlib
import numpy as np

from carbon_utils import CarbonMeasurement, save_json
from data import load_records
from data.prepare_dataset import length_stats, parse_candidates


def sequence_identity(first, second, threshold=0.3):
    longest = max(len(first), len(second))
    shortest = min(len(first), len(second))
    if shortest / longest < threshold:
        return 0.0
    distance = edlib.align(first, second, mode="NW", task="distance")["editDistance"]
    return max(0.0, 1.0 - distance / longest)


def save_holdout(output_dir, records, reference_maxima, internal_identity):
    max_length = max(record["length"] for record in records)
    coordinates = np.zeros((len(records), max_length, 3), dtype=np.float32)
    for index, record in enumerate(records):
        coordinates[index, :record["length"]] = record["coordinates"]
    ids = [record["id"] for record in records]
    np.savez_compressed(
        output_dir / "proteins.npz",
        coordinates=coordinates,
        lengths=np.asarray([record["length"] for record in records], dtype=np.int64),
        ids=np.asarray(ids),
        reference_max_identity=np.asarray(reference_maxima, dtype=np.float32),
        internal_identity=internal_identity.astype(np.float32),
    )
    public_records = [{key: value for key, value in record.items() if key != "coordinates"} for record in records]
    save_json(output_dir / "proteins.json", {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": "RCSB PDB independent holdout",
        "packages": {name: version(name) for name in ["biopython", "edlib", "numpy"]},
        "records": public_records,
    })
    internal_max = float(np.max(internal_identity - np.eye(len(records))))
    reference_max = float(max(reference_maxima))
    clusters = [{
        "cluster_id": record["cluster_id"],
        "split": "test",
        "size": 1,
        "members": [record["id"]],
        "mean_length": float(record["length"]),
    } for record in records]
    save_json(output_dir / "splits.json", {
        "method": "Fresh PDB entries with edlib global identity < 0.30 to every development protein and every other holdout protein",
        "identity_threshold": 0.3,
        "reference_max_identity": reference_max,
        "internal_max_identity": internal_max,
        "counts": {"test": len(records)},
        "targets": {"test": len(records)},
        "clusters": clusters,
        "splits": {
            "test": {
                "ids": ids,
                "length_stats": length_stats(records),
            }
        },
    })
    return reference_max, internal_max


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="data/holdout")
    parser.add_argument("--results-dir", default="results/raw")
    parser.add_argument("--target", type=int, default=48)
    parser.add_argument("--resolution", type=float, default=2.0)
    parser.add_argument("--min-length", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    carbon = CarbonMeasurement("holdout_preparation")
    try:
        with carbon:
            development = load_records(data_dir=data_dir)
            development_ids = {record["id"] for record in development}
            response = json.loads((data_dir / "raw" / "rcsb_response.json").read_text(encoding="utf-8"))
            identifiers = [item["identifier"].upper() for item in response["result_set"]]
            candidates = parse_candidates(data_dir, identifiers, None, args.resolution, args.min_length, args.max_length)
            selected = []
            reference_maxima = []
            for record in candidates:
                if record["id"] in development_ids:
                    continue
                reference_max = max(sequence_identity(record["sequence"], other["sequence"]) for other in development)
                if reference_max >= 0.3:
                    continue
                if any(sequence_identity(record["sequence"], other["sequence"]) >= 0.3 for other in selected):
                    continue
                record["split"] = "test"
                record["cluster_id"] = f"holdout_{len(selected):04d}"
                record["reference_max_identity"] = reference_max
                selected.append(record)
                reference_maxima.append(reference_max)
                if len(selected) == args.target:
                    break
            if len(selected) < args.target:
                raise RuntimeError(f"Only {len(selected)} independent holdout proteins available")
            internal_identity = np.eye(len(selected), dtype=np.float64)
            for first in range(len(selected)):
                for second in range(first + 1, len(selected)):
                    identity = sequence_identity(selected[first]["sequence"], selected[second]["sequence"])
                    internal_identity[first, second] = identity
                    internal_identity[second, first] = identity
            output_dir.mkdir(parents=True, exist_ok=True)
            reference_max, internal_max = save_holdout(output_dir, selected, reference_maxima, internal_identity)
    except Exception as error:
        save_json(Path(args.results_dir) / "holdout_preparation_failed.json", {
            "error": f"{type(error).__name__}: {error}",
            "carbon": carbon.summary(),
        })
        raise
    result = {
        "development_proteins": len(development),
        "holdout_proteins": len(selected),
        "reference_max_identity": reference_max,
        "internal_max_identity": internal_max,
        "length_stats": length_stats(selected),
        "carbon": carbon.summary(),
    }
    save_json(Path(args.results_dir) / "holdout_preparation.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
