import argparse
import time
from pathlib import Path

import numpy as np
import torch

from carbon_utils import CarbonMeasurement, combined_emissions, save_json, sha256_file
from contact_head import load_contact_regression
from data.contact_dataset import contact_matrix, read_parquet_records, select_benchmark_records
from eval_v3 import long_range_metrics, summarize_metrics
from model_v3 import predict_pair_scores
from quantization_v4 import VARIANTS, file_sha256, load_variant


VALID_PATH = "data/raw/contact_prediction_binary_canonical/valid-00000-of-00001.parquet"


def validation_records():
    return select_benchmark_records(read_parquet_records(VALID_PATH), 256)


def inference_records(records):
    ordered = sorted(records, key=lambda record: (record["length"], record["id"]))
    indices = np.linspace(0, len(ordered) - 1, num=12, dtype=int)
    return [ordered[index] for index in indices]


def cache_path(variant, record):
    return Path("data/cache_v4") / variant / "valid_selection" / f"{record['index']:05d}.npz"


def save_cache(path, record, first, second, scores):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez(
            handle,
            index=np.asarray(record["index"]),
            id=np.asarray(record["id"]),
            length=np.asarray(record["length"]),
            first=first.astype(np.int32),
            second=second.astype(np.int32),
            scores=scores.astype(np.float32),
        )
    temporary.replace(path)


def load_cache(path, record):
    with np.load(path, allow_pickle=False) as payload:
        if int(payload["index"]) != record["index"] or str(payload["id"]) != record["id"] or int(payload["length"]) != record["length"]:
            raise ValueError(f"Cache identity mismatch: {path}")
        return payload["first"], payload["second"], payload["scores"]


def predict_validation(variant, tokenizer, model, weight, bias, records):
    per_protein = []
    processed = 0
    skipped = 0
    for record in records:
        path = cache_path(variant, record)
        if path.exists():
            first, second, scores = load_cache(path, record)
            skipped += 1
        else:
            first, second = np.triu_indices(record["length"], k=24)
            scores = predict_pair_scores(
                tokenizer,
                model,
                record["sequence"],
                first,
                second,
                official=(weight, bias),
            )["official"]
            save_cache(path, record, first, second, scores)
            processed += 1
        labels = contact_matrix(record)[first, second].astype(np.int64)
        metrics = long_range_metrics(scores, labels, record["length"])
        per_protein.append({
            "id": record["id"],
            "index": record["index"],
            "length": record["length"],
            "metrics": metrics,
        })
        if (processed + skipped) % 25 == 0:
            print(f"variant={variant} evaluated={processed + skipped}/{len(records)}", flush=True)
    return per_protein, processed, skipped


def benchmark_inference(variant, tokenizer, model, weight, bias, records, project_name=None):
    measurement = CarbonMeasurement(project_name or "v4_inference_" + variant)
    repeats = []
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
                    official=(weight, bias),
                )["official"]
                if not np.isfinite(scores).all():
                    raise RuntimeError(f"Invalid scores for {record['id']}")
                pair_count += len(first)
            repeats.append({
                "repeat": repeat + 1,
                "seconds": time.perf_counter() - started,
                "pair_count": int(pair_count),
            })
            print(f"variant={variant} benchmark={repeats[-1]}", flush=True)
    carbon = measurement.summary()
    duration = sum(repeat["seconds"] for repeat in repeats)
    return {
        "records": [{"id": record["id"], "index": record["index"], "length": record["length"]} for record in records],
        "repeats": repeats,
        "inference_count": 36,
        "duration_s": duration,
        "throughput_proteins_per_s": 36 / duration,
        "emissions_g_per_1000": carbon["emissions_g"] / 36 * 1000,
        "energy_kwh_per_1000": carbon["energy_kwh"] / 36 * 1000,
        "carbon": carbon,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    evaluation_measurement = CarbonMeasurement(f"v4_selection_{args.variant}")
    inference = None
    try:
        with evaluation_measurement:
            torch.set_num_threads(5)
            records = validation_records()
            tokenizer, model, encoder_metadata = load_variant(args.variant)
            weight, bias = load_contact_regression("artifacts/contact_regression/esm2_650M.pt")
            per_protein, processed, skipped = predict_validation(
                args.variant, tokenizer, model, weight, bias, records
            )
            summary = summarize_metrics(per_protein)
        inference = benchmark_inference(
            args.variant,
            tokenizer,
            model,
            weight,
            bias,
            inference_records(records),
        )
        total_carbon = combined_emissions([evaluation_measurement.summary(), inference["carbon"]])
        preparation_path = Path(f"results/raw/v4_prepare_{args.variant}.json")
        payload = {
            "status": "success",
            "stage": "selection_validation_only",
            "variant": args.variant,
            "record_count": len(records),
            "record_ids": [record["id"] for record in records],
            "metrics": summary,
            "per_protein": per_protein,
            "processed": processed,
            "skipped": skipped,
            "encoder": encoder_metadata,
            "preparation_path": str(preparation_path),
            "preparation_sha256": sha256_file(preparation_path),
            "protocol_sha256": sha256_file("PROTOCOL_V4.md"),
            "script_sha256": sha256_file(__file__),
            "evaluation_carbon": evaluation_measurement.summary(),
            "inference": inference,
            "total_carbon": total_carbon,
        }
    except Exception as error:
        save_json(args.output, {
            "status": "failed",
            "stage": "selection_validation_only",
            "variant": args.variant,
            "error": f"{type(error).__name__}: {error}",
            "evaluation_carbon": evaluation_measurement.summary() if evaluation_measurement._summary is not None else None,
            "inference": inference,
        })
        raise
    save_json(args.output, payload)
    print({
        "variant": args.variant,
        "metrics": summary,
        "emissions_g_per_1000": inference["emissions_g_per_1000"],
        "throughput_proteins_per_s": inference["throughput_proteins_per_s"],
        "total_carbon": total_carbon,
    }, flush=True)


if __name__ == "__main__":
    main()
