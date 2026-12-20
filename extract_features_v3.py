import argparse
import time
from pathlib import Path

import numpy as np

from carbon_utils import CarbonMeasurement, save_json, sha256_file
from data.contact_dataset import (
    iter_parquet_records,
    read_casp16_records,
    read_parquet_records,
    sample_long_range_pairs,
    select_benchmark_records,
)
from model_v3 import (
    extract_sample_features,
    load_logistic_checkpoint,
    load_official_head,
    load_v3_encoder,
    official_sample_probabilities,
    predict_pair_scores,
)


DATASETS = {
    "train": "data/raw/contact_prediction_binary_canonical/train-00000-of-00001.parquet",
    "valid": "data/raw/contact_prediction_binary_canonical/valid-00000-of-00001.parquet",
    "test": "data/raw/contact_prediction_binary_canonical/test-00000-of-00001.parquet",
}


def records_for_split(split, start, limit, benchmark_selection=None):
    if split == "casp16" or benchmark_selection is not None:
        if split == "casp16":
            records = read_casp16_records()
        else:
            records = read_parquet_records(DATASETS[split])
        if benchmark_selection is not None:
            records = select_benchmark_records(records, benchmark_selection)
        stop = None if limit is None else start + limit
        return iter(records[start:stop])
    return iter_parquet_records(DATASETS[split], start=start, limit=limit)


def cache_path(args, record):
    if args.mode == "predict":
        directory = Path(args.output_root) / args.model_key / args.split / f"predict_{args.cache_tag}"
    else:
        directory = Path(args.output_root) / args.model_key / args.split / args.mode
    return directory / f"{record['index']:05d}.npz"


def save_array(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    temporary.replace(path)


def validate_cache(path, record, mode, names=None):
    with np.load(path, allow_pickle=False) as payload:
        if int(payload["index"]) != record["index"] or int(payload["length"]) != record["length"]:
            raise ValueError(f"Cache identity mismatch: {path}")
        if str(payload["id"]) != record["id"]:
            raise ValueError(f"Cache ID mismatch: {path}")
        if mode == "predict" and list(payload["names"]) != names:
            raise ValueError(f"Cache output mismatch: {path}")
        return int(len(payload["first"]))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True, choices=["esm2_8M", "esm2_35M", "esm2_150M", "esm2_650M"])
    parser.add_argument("--split", required=True, choices=["train", "valid", "test", "casp16"])
    parser.add_argument("--mode", required=True, choices=["sample", "teacher", "predict"])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--benchmark-selection", type=int)
    parser.add_argument("--stage", choices=["selection", "final"], default="selection")
    parser.add_argument("--output-root", default="data/cache_v3")
    parser.add_argument("--cache-tag")
    parser.add_argument("--candidates", nargs="*", default=[])
    parser.add_argument("--include-official", action="store_true")
    parser.add_argument("--result-path", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.split in {"test", "casp16"} and args.stage != "final":
        raise ValueError("Test and CASP16 extraction require --stage final after candidate selection")
    if args.stage == "selection" and args.split == "valid" and args.mode == "predict" and args.benchmark_selection is None:
        raise ValueError("Validation prediction during selection requires --benchmark-selection")
    if args.mode == "predict" and not args.cache_tag:
        raise ValueError("predict mode requires --cache-tag")
    if args.mode != "predict" and args.candidates:
        raise ValueError("Candidates are only valid in predict mode")
    measurement = CarbonMeasurement(f"v3_{args.mode}_{args.model_key}_{args.split}_{args.start}")
    started = time.perf_counter()
    processed = 0
    skipped = 0
    pair_count = 0
    try:
        with measurement:
            tokenizer, model, encoder_metadata = load_v3_encoder(args.model_key)
            official = load_official_head(args.model_key) if args.mode == "teacher" or (args.mode == "predict" and args.include_official) else None
            candidate_names = []
            candidates = {}
            for path in args.candidates:
                candidate = load_logistic_checkpoint(path)
                name = f"epoch_{candidate['epoch']}"
                if name in candidates:
                    raise ValueError(f"Duplicate candidate name: {name}")
                candidates[name] = candidate
                candidate_names.append(name)
            names = (["official"] if official is not None and args.mode == "predict" else []) + candidate_names
            if args.mode == "predict" and not names:
                raise ValueError("predict mode requires the official head or at least one candidate")
            for record in records_for_split(args.split, args.start, args.limit, args.benchmark_selection):
                destination = cache_path(args, record)
                if destination.exists():
                    pair_count += validate_cache(destination, record, args.mode, names)
                    skipped += 1
                    continue
                length = record["length"]
                if args.mode in {"sample", "teacher"}:
                    sampled = sample_long_range_pairs(record, seed=42 + record["index"])
                    first, second = sampled["first"], sampled["second"]
                    arrays = {
                        "index": np.asarray(record["index"]),
                        "id": np.asarray(record["id"]),
                        "length": np.asarray(length),
                        "first": first.astype(np.int32),
                        "second": second.astype(np.int32),
                        "labels": sampled["labels"],
                    }
                    if len(first):
                        if args.mode == "sample":
                            arrays["features"] = extract_sample_features(
                                tokenizer, model, record["sequence"], first, second
                            )
                        else:
                            arrays["official_probabilities"] = official_sample_probabilities(
                                tokenizer, model, record["sequence"], first, second, *official
                            )
                    elif args.mode == "sample":
                        channels = encoder_metadata["layers"] * encoder_metadata["heads_per_layer"]
                        arrays["features"] = np.empty((0, channels), dtype=np.float32)
                    else:
                        arrays["official_probabilities"] = np.empty((0,), dtype=np.float32)
                else:
                    first, second = np.triu_indices(length, k=24)
                    scores = predict_pair_scores(
                        tokenizer,
                        model,
                        record["sequence"],
                        first,
                        second,
                        official=official,
                        candidates=candidates,
                    )
                    arrays = {
                        "index": np.asarray(record["index"]),
                        "id": np.asarray(record["id"]),
                        "length": np.asarray(length),
                        "first": first.astype(np.int32),
                        "second": second.astype(np.int32),
                        "names": np.asarray(names),
                        "scores": np.stack([scores[name] for name in names], axis=1),
                    }
                save_array(destination, **arrays)
                pair_count += len(first)
                processed += 1
                if processed % 10 == 0:
                    print(f"processed={processed} skipped={skipped} index={record['index']} length={length}", flush=True)
        payload = {
            "status": "success",
            "mode": args.mode,
            "model_key": args.model_key,
            "split": args.split,
            "start": args.start,
            "limit": args.limit,
            "benchmark_selection": args.benchmark_selection,
            "stage": args.stage,
            "cache_tag": args.cache_tag,
            "candidates": args.candidates,
            "include_official": args.include_official,
            "candidate_sha256": {path: sha256_file(path) for path in args.candidates},
            "encoder": encoder_metadata,
            "records_processed": processed,
            "records_skipped": skipped,
            "pair_count": pair_count,
            "wall_seconds": time.perf_counter() - started,
            "script_sha256": sha256_file(__file__),
            "carbon": measurement.summary(),
        }
    except Exception as error:
        save_json(args.result_path, {
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "mode": args.mode,
            "model_key": args.model_key,
            "split": args.split,
            "start": args.start,
            "limit": args.limit,
            "records_processed": processed,
            "records_skipped": skipped,
            "carbon": measurement.summary(),
        })
        raise
    save_json(args.result_path, payload)
    print(payload, flush=True)


if __name__ == "__main__":
    main()
