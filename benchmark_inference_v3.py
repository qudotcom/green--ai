import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from carbon_utils import CarbonMeasurement, save_json, sha256_file
from data.contact_dataset import read_parquet_records, select_benchmark_records
from extract_features_v3 import DATASETS
from model_v3 import load_logistic_checkpoint, load_official_head, load_v3_encoder, predict_pair_scores


def benchmark_records():
    direct = select_benchmark_records(read_parquet_records(DATASETS["test"]), 256)
    ordered = sorted(direct, key=lambda record: (record["length"], record["id"]))
    indices = np.linspace(0, len(ordered) - 1, num=12, dtype=int)
    return [ordered[index] for index in indices]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True, choices=["esm2_8M", "esm2_35M", "esm2_150M", "esm2_650M"])
    parser.add_argument("--candidate")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    measurement = CarbonMeasurement(f"v3_inference_{args.model_key}_{'candidate' if args.candidate else 'official'}")
    repeats = []
    try:
        torch.set_num_threads(5)
        tokenizer, model, encoder_metadata = load_v3_encoder(args.model_key)
        records = benchmark_records()
        if args.candidate:
            candidate = load_logistic_checkpoint(args.candidate)
            if candidate["metadata"]["model_key"] != args.model_key:
                raise ValueError("Candidate and encoder model keys do not match")
            official = None
            candidates = {"candidate": candidate}
        else:
            official = load_official_head(args.model_key)
            candidates = {}
        with measurement:
            for repeat in range(3):
                started = time.perf_counter()
                pair_count = 0
                for record in records:
                    first, second = np.triu_indices(record["length"], k=24)
                    scores = predict_pair_scores(
                        tokenizer,
                        model,
                        record["sequence"],
                        first,
                        second,
                        official=official,
                        candidates=candidates,
                    )
                    for values in scores.values():
                        if values.shape != (len(first),) or not np.isfinite(values).all():
                            raise RuntimeError(f"Invalid scores for {record['id']}")
                    pair_count += len(first)
                repeats.append({
                    "repeat": repeat + 1,
                    "seconds": time.perf_counter() - started,
                    "protein_count": len(records),
                    "pair_count": int(pair_count),
                })
                print(repeats[-1], flush=True)
        carbon = measurement.summary()
        inference_count = len(records) * 3
        duration = sum(repeat["seconds"] for repeat in repeats)
        payload = {
            "status": "success",
            "stage": "final",
            "model_key": args.model_key,
            "candidate": args.candidate,
            "candidate_sha256": sha256_file(args.candidate) if args.candidate else None,
            "encoder": encoder_metadata,
            "selection": "12 proteins chosen by numpy.linspace over the length-sorted deterministic 256-test direct subset",
            "records": [{"id": record["id"], "index": record["index"], "length": record["length"]} for record in records],
            "repeats": repeats,
            "inference_count": inference_count,
            "duration_s": duration,
            "throughput_proteins_per_s": inference_count / duration,
            "emissions_g_per_1000": carbon["emissions_g"] / inference_count * 1000.0,
            "energy_kwh_per_1000": carbon["energy_kwh"] / inference_count * 1000.0,
            "carbon": carbon,
            "script_sha256": sha256_file(__file__),
        }
    except Exception as error:
        save_json(args.output, {
            "status": "failed",
            "stage": "final",
            "model_key": args.model_key,
            "candidate": args.candidate,
            "error": f"{type(error).__name__}: {error}",
            "repeats": repeats,
            "carbon": measurement.summary() if measurement._summary is not None else None,
        })
        raise
    save_json(args.output, payload)
    print(json.dumps({key: payload[key] for key in ("model_key", "candidate", "throughput_proteins_per_s", "emissions_g_per_1000")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
