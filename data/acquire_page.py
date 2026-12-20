import argparse
import json
import time
from pathlib import Path

import requests

from carbon_utils import CarbonMeasurement, save_json
from data.prepare_dataset import build_query


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--results-dir", default="results/raw")
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--limit", type=int, default=600)
    parser.add_argument("--resolution", type=float, default=2.0)
    parser.add_argument("--min-length", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    raw_dir = data_dir / "raw"
    pdb_dir = raw_dir / "pdb"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    carbon = CarbonMeasurement(f"rcsb_acquisition_page_{args.start}")
    try:
        with carbon:
            query = build_query(args.limit, args.resolution, args.min_length, args.max_length)
            query["request_options"]["paginate"]["start"] = args.start
            response = requests.post("https://search.rcsb.org/rcsbsearch/v2/query", json=query, timeout=60)
            response.raise_for_status()
            payload = response.json()
            identifiers = [item["identifier"].upper() for item in payload["result_set"]]
            save_json(raw_dir / f"rcsb_query_page_{args.start}.json", query)
            save_json(raw_dir / f"rcsb_response_page_{args.start}.json", payload)
            session = requests.Session()
            session.headers["User-Agent"] = "green-ai-protein-research/2.0"
            failures = []
            for index, pdb_id in enumerate(identifiers):
                destination = pdb_dir / f"{pdb_id}.pdb"
                if destination.exists():
                    continue
                for attempt in range(3):
                    try:
                        download = session.get(f"https://files.rcsb.org/download/{pdb_id}.pdb", timeout=60)
                        download.raise_for_status()
                        if not download.content.startswith(b"HEADER"):
                            raise ValueError(f"Invalid PDB payload for {pdb_id}")
                        destination.write_bytes(download.content)
                        break
                    except Exception as error:
                        if attempt == 2:
                            failures.append({"pdb_id": pdb_id, "error": f"{type(error).__name__}: {error}"})
                            break
                        time.sleep(2.0**attempt)
                if index % 100 == 0:
                    print(f"Page {args.start}: {index}/{len(identifiers)}", flush=True)
                time.sleep(0.05)
    except Exception as error:
        save_json(Path(args.results_dir) / f"acquisition_page_{args.start}_failed.json", {
            "error": f"{type(error).__name__}: {error}",
            "carbon": carbon.summary(),
        })
        raise
    result = {
        "start": args.start,
        "requested": len(identifiers),
        "total_count": payload.get("total_count"),
        "downloaded": len(list(pdb_dir.glob("*.pdb"))),
        "failures": failures,
        "carbon": carbon.summary(),
    }
    save_json(Path(args.results_dir) / f"acquisition_page_{args.start}.json", result)
    save_json(raw_dir / f"download_failures_page_{args.start}.json", failures)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
