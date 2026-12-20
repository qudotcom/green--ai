import argparse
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
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    raw_dir = data_dir / "raw"
    pdb_dir = raw_dir / "pdb"
    cif_dir = raw_dir / "cif"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    cif_dir.mkdir(parents=True, exist_ok=True)
    carbon = CarbonMeasurement(f"rcsb_acquisition_v4_page_{args.start}")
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
            session.headers["User-Agent"] = "green-ai-protein-research/4.0"
            failures = []
            cif_downloaded = []
            pdb_downloaded = []
            for index, pdb_id in enumerate(identifiers):
                pdb_path = pdb_dir / f"{pdb_id}.pdb"
                cif_path = cif_dir / f"{pdb_id}.cif"
                if pdb_path.exists() or cif_path.exists():
                    continue
                for attempt in range(3):
                    try:
                        download = session.get(f"https://files.rcsb.org/download/{pdb_id}.pdb", timeout=60)
                        if download.status_code == 404:
                            cif = session.get(f"https://files.rcsb.org/download/{pdb_id}.cif", timeout=60)
                            cif.raise_for_status()
                            if not cif.content.lstrip().startswith(b"data_"):
                                raise ValueError(f"Invalid mmCIF payload for {pdb_id}")
                            temporary = cif_path.with_suffix(".tmp")
                            temporary.write_bytes(cif.content)
                            temporary.replace(cif_path)
                            cif_downloaded.append(pdb_id)
                            break
                        download.raise_for_status()
                        if not download.content.startswith(b"HEADER"):
                            raise ValueError(f"Invalid PDB payload for {pdb_id}")
                        temporary = pdb_path.with_suffix(".tmp")
                        temporary.write_bytes(download.content)
                        temporary.replace(pdb_path)
                        pdb_downloaded.append(pdb_id)
                        break
                    except Exception as error:
                        if attempt == 2:
                            failures.append({"pdb_id": pdb_id, "error": f"{type(error).__name__}: {error}"})
                            break
                        time.sleep(2.0**attempt)
                if index % 100 == 0:
                    print(f"Page {args.start}: {index}/{len(identifiers)} PDB={len(pdb_downloaded)} CIF={len(cif_downloaded)} failures={len(failures)}", flush=True)
                time.sleep(0.05)
    except Exception as error:
        save_json(Path(args.results_dir) / f"acquisition_page_v4_{args.start}_failed.json", {
            "error": f"{type(error).__name__}: {error}",
            "carbon": carbon.summary(),
        })
        raise
    result = {
        "start": args.start,
        "requested": len(identifiers),
        "total_count": payload.get("total_count"),
        "pdb_downloaded": pdb_downloaded,
        "cif_downloaded": cif_downloaded,
        "pdb_download_count": len(pdb_downloaded),
        "cif_download_count": len(cif_downloaded),
        "available_source_count": sum((pdb_dir / f"{pdb_id}.pdb").exists() or (cif_dir / f"{pdb_id}.cif").exists() for pdb_id in identifiers),
        "failures": failures,
        "carbon": carbon.summary(),
    }
    save_json(Path(args.results_dir) / f"acquisition_page_{args.start}.json", result)
    save_json(raw_dir / f"download_failures_page_{args.start}.json", failures)
    print(result, flush=True)


if __name__ == "__main__":
    main()
