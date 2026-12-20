import argparse
import json
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import edlib
import numpy as np
import requests
from Bio.PDB import PDBParser

from carbon_utils import CarbonMeasurement, save_json

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
SPLITS = ("train", "validation", "smoke")


def build_query(limit, resolution, min_length, max_length):
    return {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.experimental_method", "operator": "exact_match", "value": "X-RAY"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": resolution}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.deposited_polymer_monomer_count", "operator": "greater_or_equal", "value": min_length}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.deposited_polymer_monomer_count", "operator": "less_or_equal", "value": max_length}},
            ],
        },
        "return_type": "entry",
        "request_options": {
            "paginate": {"start": 0, "rows": min(limit, 1000)},
            "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}],
        },
    }


def acquire_pdbs(output_dir, candidate_limit, resolution, min_length, max_length):
    raw_dir = output_dir / "raw"
    pdb_dir = raw_dir / "pdb"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    query = build_query(candidate_limit, resolution, min_length, max_length)
    response = requests.post("https://search.rcsb.org/rcsbsearch/v2/query", json=query, timeout=60)
    response.raise_for_status()
    payload = response.json()
    identifiers = [item["identifier"].upper() for item in payload["result_set"]]
    (raw_dir / "rcsb_query.json").write_text(json.dumps(query, indent=2) + "\n", encoding="utf-8")
    (raw_dir / "rcsb_response.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    session = requests.Session()
    session.headers["User-Agent"] = "green-ai-protein-research/1.0"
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
                    print(f"Skipping unavailable {pdb_id}: {error}", flush=True)
                    break
                time.sleep(2.0**attempt)
        if index % 50 == 0:
            print(f"Downloaded {index}/{len(identifiers)} candidates", flush=True)
        time.sleep(0.05)
    save_json(raw_dir / "download_failures.json", failures)
    return identifiers, payload.get("total_count"), failures


def structure_segments(structure):
    model = next(structure.get_models())
    for chain in model:
        current = []
        previous = None
        for residue in chain:
            standard = residue.id[0] == " " and residue.resname.upper() in AA3_TO_1 and "CA" in residue
            if not standard:
                if current:
                    yield chain.id, current
                    current = []
                previous = None
                continue
            coordinate = residue["CA"].coord
            consecutive = previous is not None and residue.id[1] == previous.id[1] + 1 and residue.id[2] == previous.id[2]
            close = previous is not None and float(np.linalg.norm(coordinate - previous["CA"].coord)) <= 4.5
            if previous is not None and (not consecutive or not close):
                yield chain.id, current
                current = []
            current.append(residue)
            previous = residue
        if current:
            yield chain.id, current


def parse_candidates(output_dir, identifiers, target, resolution, min_length, max_length):
    parser = PDBParser(QUIET=True)
    best_by_pdb = {}
    for pdb_id in identifiers:
        path = output_dir / "raw" / "pdb" / f"{pdb_id}.pdb"
        if not path.exists():
            continue
        structure = parser.get_structure(pdb_id, path)
        entry_resolution = structure.header.get("resolution")
        if entry_resolution is None or float(entry_resolution) > resolution:
            continue
        for chain_id, residues in structure_segments(structure):
            length = len(residues)
            if not min_length <= length <= max_length:
                continue
            sequence = "".join(AA3_TO_1[residue.resname.upper()] for residue in residues)
            record = {
                "id": f"{pdb_id}_{chain_id}_{residues[0].id[1]}_{residues[-1].id[1]}",
                "pdb_id": pdb_id,
                "chain": chain_id,
                "start": int(residues[0].id[1]),
                "end": int(residues[-1].id[1]),
                "resolution": float(entry_resolution),
                "sequence": sequence,
                "length": length,
                "coordinates": np.asarray([residue["CA"].coord for residue in residues], dtype=np.float32),
                "source_url": f"https://files.rcsb.org/download/{pdb_id}.pdb",
            }
            current = best_by_pdb.get(pdb_id)
            if current is None or (length, -float(entry_resolution)) > (current["length"], -current["resolution"]):
                best_by_pdb[pdb_id] = record
    records = sorted(best_by_pdb.values(), key=lambda item: (item["resolution"], item["pdb_id"]))
    save_json(output_dir / "raw" / "valid_records.json", [
        {key: value for key, value in record.items() if key != "coordinates"} for record in records
    ])
    if target is not None and len(records) < target:
        raise RuntimeError(f"Only {len(records)} valid proteins for target {target}")
    return records if target is None else records[:target]


def identity_matrix(records, threshold):
    count = len(records)
    identities = np.eye(count, dtype=np.float64)
    parent = list(range(count))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first, second):
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    for first in range(count):
        first_sequence = records[first]["sequence"]
        for second in range(first + 1, count):
            second_sequence = records[second]["sequence"]
            longest = max(len(first_sequence), len(second_sequence))
            shortest = min(len(first_sequence), len(second_sequence))
            if shortest / longest < threshold:
                identity = 0.0
            else:
                distance = edlib.align(first_sequence, second_sequence, mode="NW", task="distance")["editDistance"]
                identity = max(0.0, 1.0 - distance / longest)
            identities[first, second] = identity
            identities[second, first] = identity
            if identity >= threshold:
                union(first, second)
    groups = {}
    for index in range(count):
        groups.setdefault(find(index), []).append(index)
    return identities, list(groups.values()), find


def length_stats(records):
    lengths = np.asarray([record["length"] for record in records], dtype=np.float64)
    return {
        "count": int(len(lengths)),
        "mean": float(np.mean(lengths)),
        "std": float(np.std(lengths)),
        "min": int(np.min(lengths)),
        "max": int(np.max(lengths)),
    }


def assign_splits(records, groups, identities, seed):
    smoke_target = int(round(len(records) * 0.2))
    validation_target = int(round(len(records) * 0.1))
    targets = {
        "train": len(records) - smoke_target - validation_target,
        "validation": validation_target,
        "smoke": smoke_target,
    }
    counts = {split: 0 for split in SPLITS}
    rng = np.random.default_rng(seed)
    ordered_groups = sorted(groups, key=lambda group: (-len(group), records[group[0]]["id"]))
    cluster_by_index = {}
    clusters = []
    for cluster_index, group in enumerate(ordered_groups):
        jitter = {split: float(rng.random()) for split in SPLITS}
        split = min(SPLITS, key=lambda name: ((counts[name] + len(group)) / targets[name], jitter[name]))
        cluster_id = f"cl_{cluster_index:04d}"
        members = sorted((records[index]["id"] for index in group))
        for index in group:
            cluster_by_index[index] = (cluster_id, split)
        counts[split] += len(group)
        clusters.append({
            "cluster_id": cluster_id,
            "split": split,
            "size": len(group),
            "members": members,
            "mean_length": float(np.mean([records[index]["length"] for index in group])),
        })
    cross_split_max = 0.0
    for first in range(len(records)):
        for second in range(first + 1, len(records)):
            if cluster_by_index[first][1] != cluster_by_index[second][1]:
                cross_split_max = max(cross_split_max, float(identities[first, second]))
    if cross_split_max >= 0.3:
        raise RuntimeError(f"Sequence leakage across splits: {cross_split_max}")
    for index, record in enumerate(records):
        record["cluster_id"], record["split"] = cluster_by_index[index]
    split_payload = {}
    for split in SPLITS:
        members = [record for record in records if record["split"] == split]
        split_payload[split] = {
            "ids": [record["id"] for record in members],
            "length_stats": length_stats(members),
        }
    return clusters, split_payload, counts, targets, cross_split_max


def save_dataset(output_dir, records, identities, clusters, split_payload, counts, targets, cross_split_max, query_payload):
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
        identity=identities.astype(np.float32),
    )
    public_records = [{key: value for key, value in record.items() if key != "coordinates"} for record in records]
    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": "RCSB PDB",
        "selection": "X-RAY, resolution <= 2.0 Angstrom, longest observed standard-amino-acid segment per entry",
        "contact_definition": "Calpha-Calpha distance < 8 Angstrom",
        "packages": {name: version(name) for name in ["biopython", "edlib", "numpy", "requests"]},
        "query_response": query_payload,
        "records": public_records,
    }
    save_json(output_dir / "proteins.json", metadata)
    save_json(output_dir / "splits.json", {
        "method": "edlib global alignment identity >= 0.30, connected components kept in one split",
        "identity_threshold": 0.3,
        "cross_split_max_identity": cross_split_max,
        "targets": targets,
        "counts": counts,
        "clusters": clusters,
        "splits": split_payload,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--results-dir", default="results/raw")
    parser.add_argument("--target", type=int, default=240)
    parser.add_argument("--candidate-limit", type=int, default=600)
    parser.add_argument("--resolution", type=float, default=2.0)
    parser.add_argument("--min-length", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--identity-threshold", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    if (output_dir / "proteins.npz").exists() and not args.force:
        print(f"Dataset already exists in {output_dir}")
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    acquisition = CarbonMeasurement("pdb_acquisition")
    try:
        with acquisition:
            identifiers, total_count, failures = acquire_pdbs(output_dir, args.candidate_limit, args.resolution, args.min_length, args.max_length)
    except Exception as error:
        save_json(Path(args.results_dir) / "dataset_preparation_failed.json", {
            "phase": "acquisition",
            "error": f"{type(error).__name__}: {error}",
            "carbon": acquisition.summary(),
        })
        raise
    processing = CarbonMeasurement("pdb_processing")
    try:
        with processing:
            records = parse_candidates(output_dir, identifiers, args.target, args.resolution, args.min_length, args.max_length)
            identities, groups, _ = identity_matrix(records, args.identity_threshold)
            clusters, split_payload, counts, targets, cross_split_max = assign_splits(records, groups, identities, args.seed)
            query_payload = json.loads((output_dir / "raw" / "rcsb_response.json").read_text(encoding="utf-8"))
            save_dataset(output_dir, records, identities, clusters, split_payload, counts, targets, cross_split_max, query_payload)
    except Exception as error:
        save_json(Path(args.results_dir) / "dataset_preparation_failed.json", {
            "phase": "processing",
            "error": f"{type(error).__name__}: {error}",
            "carbon": processing.summary(),
        })
        raise
    report = {
        "candidates_total_at_rcsb": total_count,
        "candidates_downloaded": len(list((output_dir / "raw" / "pdb").glob("*.pdb"))),
        "download_failures": failures,
        "proteins_selected": len(records),
        "clusters": len(clusters),
        "counts": counts,
        "cross_split_max_identity": cross_split_max,
        "length_stats": {split: split_payload[split]["length_stats"] for split in SPLITS},
        "acquisition_carbon": acquisition.summary(),
        "processing_carbon": processing.summary(),
    }
    save_json(Path(args.results_dir) / "dataset_preparation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
