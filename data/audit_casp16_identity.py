import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import edlib
import numpy as np
import pyarrow.parquet as pq

from carbon_utils import CarbonMeasurement, save_json, sha256_file


CIGAR_PATTERN = re.compile(r"(\d+)([=XID])")


def alignment_identity(query, reference):
    alignment = edlib.align(query, reference, mode="NW", task="path")
    if alignment["editDistance"] < 0:
        raise RuntimeError("Global alignment failed")
    operations = [(int(length), operation) for length, operation in CIGAR_PATTERN.findall(alignment["cigar"])]
    matches = sum(length for length, operation in operations if operation == "=")
    mismatches = sum(length for length, operation in operations if operation == "X")
    insertions = sum(length for length, operation in operations if operation == "I")
    deletions = sum(length for length, operation in operations if operation == "D")
    columns = matches + mismatches + insertions + deletions
    if not columns:
        raise RuntimeError("Empty global alignment")
    return {
        "identity": matches / columns,
        "edit_distance": int(alignment["editDistance"]),
        "alignment_columns": int(columns),
        "matches": int(matches),
        "mismatches": int(mismatches),
        "gap_columns": int(insertions + deletions),
    }


def train_sequences(path):
    sequences = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["seq"]):
        sequences.extend(batch.column(0).to_pylist())
    return sequences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/raw/contact_prediction_binary_canonical/train-00000-of-00001.parquet")
    parser.add_argument("--casp16", default="data/casp16_holdout/proteins.json")
    parser.add_argument("--output", default="results/v3_casp16_identity_audit.json")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    measurement = CarbonMeasurement("v3_casp16_train_identity_audit")
    try:
        with measurement:
            references = train_sequences(args.train)
            casp = json.loads(Path(args.casp16).read_text(encoding="utf-8"))
            rows = casp["records"]
            unique_sequences = {}
            for row in rows:
                unique_sequences.setdefault(row["sequence"], []).append(row)
            audits = {}
            for query_index, (sequence, associated_rows) in enumerate(unique_sequences.items()):
                hits = []
                for reference_index, reference in enumerate(references):
                    result = alignment_identity(sequence, reference)
                    hits.append({"train_index": reference_index, "train_length": len(reference), **result})
                    if (reference_index + 1) % 1000 == 0:
                        best_so_far = max(hit["identity"] for hit in hits)
                        print(f"query={query_index + 1}/{len(unique_sequences)} references={reference_index + 1}/{len(references)} best={best_so_far:.6f}", flush=True)
                hits.sort(key=lambda hit: (hit["identity"], -hit["edit_distance"], -hit["train_index"]), reverse=True)
                best = hits[0]
                audits[sequence] = {
                    "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
                    "length": len(sequence),
                    "casp16_rows": [row["row"] for row in associated_rows],
                    "targets": sorted({row["target"] for row in associated_rows}),
                    "best_train_hit": best,
                    "top_hits": hits[:args.top_k],
                }
                print(f"query={query_index + 1}/{len(unique_sequences)} length={len(sequence)} best={best['identity']:.6f} train={best['train_index']}", flush=True)
            row_audits = []
            for row in rows:
                audit = audits[row["sequence"]]
                best = audit["best_train_hit"]
                row_audits.append({
                    "row": row["row"],
                    "target": row["target"],
                    "length": len(row["sequence"]),
                    "best_identity": best["identity"],
                    "best_train_index": best["train_index"],
                    "below_0_30": best["identity"] < 0.30,
                })
            by_target = defaultdict(list)
            for row in row_audits:
                by_target[row["target"]].append(row)
            target_audits = []
            for target, target_rows in sorted(by_target.items()):
                best_identity = max(row["best_identity"] for row in target_rows)
                target_audits.append({
                    "target": target,
                    "row_count": len(target_rows),
                    "best_identity": best_identity,
                    "below_0_30": best_identity < 0.30,
                })
            payload = {
                "status": "success",
                "identity_definition": "global Needleman-Wunsch matches / all alignment columns, including mismatches and gaps; maximum over every train protein",
                "aligner": "edlib NW task=path",
                "threshold": 0.30,
                "train_path": args.train,
                "train_sha256": sha256_file(args.train),
                "train_sequence_count": len(references),
                "casp16_path": args.casp16,
                "casp16_sha256": sha256_file(args.casp16),
                "casp16_row_count": len(rows),
                "unique_sequence_count": len(unique_sequences),
                "row_audits": row_audits,
                "target_audits": target_audits,
                "row_subgroup_below_0_30_count": sum(row["below_0_30"] for row in row_audits),
                "target_subgroup_below_0_30_count": sum(target["below_0_30"] for target in target_audits),
                "target_count": len(target_audits),
                "unique_sequence_audits": list(audits.values()),
                "limitation": "Sequence identity does not prove structural or evolutionary independence; the full CASP result remains primary.",
            }
        payload["carbon"] = measurement.summary()
    except Exception as error:
        save_json(args.output, {
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "carbon": measurement.summary(),
        })
        raise
    save_json(args.output, payload)
    print({
        "rows_below_0_30": payload["row_subgroup_below_0_30_count"],
        "targets_below_0_30": payload["target_subgroup_below_0_30_count"],
        "target_count": payload["target_count"],
    }, flush=True)


if __name__ == "__main__":
    main()
