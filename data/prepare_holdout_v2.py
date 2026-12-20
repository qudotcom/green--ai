import argparse
import json
from pathlib import Path

from carbon_utils import CarbonMeasurement, save_json
from data import load_records
from data.prepare_dataset import length_stats, parse_candidates
from data.prepare_holdout import save_holdout, sequence_identity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--previous-holdout-dir", default="data/holdout")
    parser.add_argument("--output-dir", default="data/holdout_v2")
    parser.add_argument("--results-dir", default="results/raw")
    parser.add_argument("--target", type=int, default=96)
    parser.add_argument("--resolution", type=float, default=2.0)
    parser.add_argument("--min-length", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    carbon = CarbonMeasurement("holdout_v2_preparation")
    try:
        with carbon:
            development = load_records(data_dir=data_dir) + load_records(data_dir=args.previous_holdout_dir, split="test")
            development_ids = {record["id"] for record in development}
            response_paths = [data_dir / "raw" / "rcsb_response.json"] + sorted((data_dir / "raw").glob("rcsb_response_page_*.json"))
            identifiers = []
            for response_path in response_paths:
                response = json.loads(response_path.read_text(encoding="utf-8"))
                identifiers.extend(item["identifier"].upper() for item in response["result_set"])
            identifiers = list(dict.fromkeys(identifiers))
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
                record["cluster_id"] = f"holdout_v2_{len(selected):04d}"
                record["reference_max_identity"] = reference_max
                selected.append(record)
                reference_maxima.append(reference_max)
                if len(selected) == args.target:
                    break
            if len(selected) < args.target:
                raise RuntimeError(f"Only {len(selected)} independent V2 holdout proteins available")
            import numpy as np
            internal_identity = np.eye(len(selected), dtype=np.float64)
            for first in range(len(selected)):
                for second in range(first + 1, len(selected)):
                    identity = sequence_identity(selected[first]["sequence"], selected[second]["sequence"])
                    internal_identity[first, second] = identity
                    internal_identity[second, first] = identity
            output_dir.mkdir(parents=True, exist_ok=True)
            reference_max, internal_max = save_holdout(output_dir, selected, reference_maxima, internal_identity)
    except Exception as error:
        save_json(Path(args.results_dir) / "holdout_v2_preparation_failed.json", {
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
    save_json(Path(args.results_dir) / "holdout_v2_preparation.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
