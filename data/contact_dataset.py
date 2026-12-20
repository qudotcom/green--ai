import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def iter_parquet_records(path, start=0, limit=None):
    stop = None if limit is None else start + limit
    index = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
        for row in batch.to_pylist():
            if index >= start and (stop is None or index < stop):
                contacts = {tuple(sorted((int(first), int(second)))) for first, second in row["label"]}
                yield {
                    "index": index,
                    "id": f"{Path(path).stem}_{index:05d}",
                    "sequence": row["seq"],
                    "length": len(row["seq"]),
                    "contacts": contacts,
                }
            index += 1
            if stop is not None and index >= stop:
                return


def read_parquet_records(path, start=0, limit=None):
    return list(iter_parquet_records(path, start=start, limit=limit))


def read_casp16_records(path="data/casp16_holdout/proteins.json"):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    records = []
    for record in payload["records"]:
        records.append({
            "index": record["row"],
            "id": f"CASP16_{record['target']}_row{record['row']}",
            "target": record["target"],
            "sequence": record["sequence"],
            "length": len(record["sequence"]),
            "contacts": {tuple(sorted((int(first), int(second)))) for first, second in record["contacts"]},
            "native_sequence_identity": record["native_sequence_identity"],
            "native_contact_f1": record["native_contact_f1"],
        })
    return records


def contact_matrix(record):
    length = record["length"]
    matrix = np.zeros((length, length), dtype=np.bool_)
    if record["contacts"]:
        pairs = np.asarray(list(record["contacts"]), dtype=np.int64)
        matrix[pairs[:, 0], pairs[:, 1]] = True
        matrix[pairs[:, 1], pairs[:, 0]] = True
    return matrix


def sample_long_range_pairs(record, max_positive=64, max_negative=64, seed=42):
    length = record["length"]
    first, second = np.triu_indices(length, k=24)
    if not len(first):
        return {
            "first": np.asarray([], dtype=np.int64),
            "second": np.asarray([], dtype=np.int64),
            "labels": np.asarray([], dtype=np.float32),
        }
    labels = contact_matrix(record)[first, second]
    positive = np.flatnonzero(labels)
    negative = np.flatnonzero(~labels)
    rng = np.random.default_rng(seed)
    positive = rng.choice(positive, size=min(max_positive, len(positive)), replace=False)
    negative = rng.choice(negative, size=min(max_negative, len(negative)), replace=False)
    selected = np.concatenate([positive, negative])
    selected.sort()
    return {
        "first": first[selected].astype(np.int64),
        "second": second[selected].astype(np.int64),
        "labels": labels[selected].astype(np.float32),
    }


def select_benchmark_records(records, count):
    ordered = sorted(records, key=lambda record: (record["length"], record["id"]))
    if count >= len(ordered):
        return ordered
    indices = np.linspace(0, len(ordered) - 1, num=count, dtype=int)
    return [ordered[index] for index in indices]


def record_payload(record):
    return {
        "index": record["index"],
        "id": record["id"],
        "length": record["length"],
        "target": record.get("target"),
        "contact_count": len(record["contacts"]),
    }
