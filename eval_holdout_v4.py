import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from carbon_utils import CarbonMeasurement, combined_emissions, save_json, sha256_file
from contact_head import load_contact_regression
from data import load_records, pair_labels
from eval_quantization_v4 import benchmark_inference, inference_records, load_cache, save_cache
from eval_v3 import long_range_metrics, summarize_metrics
from model_v3 import predict_pair_scores
from quantization_v4 import VARIANTS, load_variant


HOLDOUT_DIR = Path("data/holdout_v4")
SELECTION_PATH = Path("results/v4_selection.json")


def committed(path):
    return subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", str(path)], text=True
    ).strip()


def holdout_records():
    records = load_records(data_dir=str(HOLDOUT_DIR), split="test")
    for index, record in enumerate(records):
        record["index"] = index
    return records


def cache_path(variant, record):
    return Path("data/cache_v4") / variant / "holdout_v4" / f"{record['index']:05d}.npz"


def predict_holdout(variant, tokenizer, model, weight, bias, records):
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
        _, distance_bins = pair_labels(record["coordinates"], first, second)
        labels = (distance_bins < 3).astype(np.int64)
        metrics = long_range_metrics(scores, labels, record["length"])
        per_protein.append({
            "id": record["id"],
            "index": record["index"],
            "length": record["length"],
            "metrics": metrics,
        })
        if (processed + skipped) % 25 == 0:
            print(f"variant={variant} final_evaluated={processed + skipped}/{len(records)}", flush=True)
    return per_protein, processed, skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    selected = selection.get("selected")
    if not selected:
        raise RuntimeError("No V4 candidate was selected")
    if args.variant not in {"FP32", selected["variant"]}:
        raise ValueError("Final evaluation is restricted to FP32 and the selected candidate")
    selection_commit = committed(SELECTION_PATH)
    manifest_commit = committed(HOLDOUT_DIR / "manifest.json")
    if not selection_commit or not manifest_commit:
        raise RuntimeError("Selection and sealed holdout must be committed before final metrics")
    manifest = json.loads((HOLDOUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "sealed_before_prediction_metrics" or manifest.get("row_count") != 256:
        raise RuntimeError("Invalid V4 holdout manifest")
    for name, key in (
        ("proteins_npz_sha256", "proteins.npz"),
        ("proteins_json_sha256", "proteins.json"),
        ("splits_json_sha256", "splits.json"),
    ):
        if manifest[name] != sha256_file(HOLDOUT_DIR / key):
            raise RuntimeError(f"Holdout hash mismatch: {key}")
    evaluation_measurement = CarbonMeasurement(f"v4_final_{args.variant}")
    inference = None
    try:
        with evaluation_measurement:
            torch.set_num_threads(5)
            records = holdout_records()
            if len(records) != 256:
                raise RuntimeError("Final holdout must contain 256 proteins")
            tokenizer, model, encoder_metadata = load_variant(args.variant)
            weight, bias = load_contact_regression("artifacts/contact_regression/esm2_650M.pt")
            per_protein, processed, skipped = predict_holdout(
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
            project_name=f"v4_final_inference_{args.variant}",
        )
        total_carbon = combined_emissions([evaluation_measurement.summary(), inference["carbon"]])
        payload = {
            "status": "success",
            "stage": "final",
            "variant": args.variant,
            "record_count": len(records),
            "record_ids": [record["id"] for record in records],
            "metrics": summary,
            "per_protein": per_protein,
            "processed": processed,
            "skipped": skipped,
            "encoder": encoder_metadata,
            "dataset": {
                "data_dir": str(HOLDOUT_DIR),
                "manifest_sha256": sha256_file(HOLDOUT_DIR / "manifest.json"),
                "proteins_npz_sha256": sha256_file(HOLDOUT_DIR / "proteins.npz"),
                "proteins_json_sha256": sha256_file(HOLDOUT_DIR / "proteins.json"),
                "splits_json_sha256": sha256_file(HOLDOUT_DIR / "splits.json"),
                "manifest_commit": manifest_commit,
            },
            "selection": {
                "path": str(SELECTION_PATH),
                "sha256": sha256_file(SELECTION_PATH),
                "commit": selection_commit,
                "selected_variant": selected["variant"],
            },
            "protocol_sha256": sha256_file("PROTOCOL_V4.md"),
            "script_sha256": sha256_file(__file__),
            "evaluation_carbon": evaluation_measurement.summary(),
            "inference": inference,
            "total_carbon": total_carbon,
        }
    except Exception as error:
        save_json(args.output, {
            "status": "failed",
            "stage": "final",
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
