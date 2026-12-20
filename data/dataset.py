import json
from pathlib import Path

import numpy as np

DISTANCE_EDGES = np.asarray([0.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, np.inf])


def load_records(data_dir="data", split=None):
    root = Path(data_dir)
    metadata = json.loads((root / "proteins.json").read_text(encoding="utf-8"))
    splits = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    record_by_id = {record["id"]: record for record in metadata["records"]}
    with np.load(root / "proteins.npz", allow_pickle=False) as archive:
        coordinates = archive["coordinates"]
        lengths = archive["lengths"]
        ids = archive["ids"]
        records = []
        for index, raw_id in enumerate(ids):
            record_id = str(raw_id)
            source = record_by_id[record_id]
            if split is not None and source["split"] != split:
                continue
            length = int(lengths[index])
            records.append({
                **source,
                "coordinates": coordinates[index, :length].copy(),
                "length": length,
            })
    if split is not None:
        expected = set(splits["splits"][split]["ids"])
        observed = {record["id"] for record in records}
        if observed != expected:
            raise ValueError(f"Split mismatch for {split}")
    return records


def pair_indices(length, min_separation=6):
    return np.triu_indices(length, k=min_separation)


def pair_labels(coordinates, first, second):
    distances = np.linalg.norm(coordinates[first] - coordinates[second], axis=1)
    labels = np.digitize(distances, DISTANCE_EDGES[1:-1], right=False).astype(np.int64)
    return distances, labels
