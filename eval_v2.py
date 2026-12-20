import argparse
import json
from pathlib import Path

import numpy as np
import torch

from carbon_utils import CarbonMeasurement, combined_emissions, save_json, sha256_file
from data import load_records, pair_indices, pair_labels
from esm_utils import embed_batch, load_encoder
from eval import evaluate_predictions, select_benchmark_records
from model_v2 import load_head_v2


def prediction_for_record_v2(head, record, embedding):
    first, second = pair_indices(record["length"], 6)
    _, labels = pair_labels(record["coordinates"], first, second)
    with torch.inference_mode():
        logits_map = head(torch.from_numpy(embedding))
        logits = logits_map[:, first, second].transpose(0, 1).cpu().numpy()
    return {
        "id": record["id"],
        "length": record["length"],
        "first": first,
        "second": second,
        "labels": labels,
        "logits": logits,
    }


def evaluate_head_on_records_v2(head, records, embeddings):
    predictions = [prediction_for_record_v2(head, record, embedding) for record, embedding in zip(records, embeddings)]
    return evaluate_predictions(predictions), predictions


def evaluate_v2(args):
    with CarbonMeasurement("eval_v2_setup") as setup:
        head, head_metadata = load_head_v2(args.head)
        if head_metadata["model_key"] != args.model_key:
            raise ValueError("Head and encoder model keys do not match")
        tokenizer, encoder, encoder_metadata = load_encoder(args.model_key)
        records = load_records(data_dir=args.data_dir, split=args.split)
        benchmark_records = select_benchmark_records(records, args.benchmark_proteins)
        benchmark_pairs = {record["id"]: pair_indices(record["length"], 6) for record in benchmark_records}
    predictions = []
    with CarbonMeasurement("eval_v2_accuracy_inference") as accuracy:
        for record in records:
            embedding = embed_batch(tokenizer, encoder, [record["sequence"]])[0]
            predictions.append(prediction_for_record_v2(head, record, embedding))
    with CarbonMeasurement("eval_v2_metrics") as metrics_measurement:
        evaluation = evaluate_predictions(predictions)
    inference_count = 0
    with CarbonMeasurement("eval_v2_inference_benchmark") as benchmark:
        for _ in range(args.benchmark_repeats):
            for record in benchmark_records:
                embedding = embed_batch(tokenizer, encoder, [record["sequence"]])[0]
                first, second = benchmark_pairs[record["id"]]
                with torch.inference_mode():
                    logits_map = head(torch.from_numpy(embedding))
                    logits_map[:, first, second]
                inference_count += 1
    setup_summary = setup.summary()
    accuracy_summary = accuracy.summary()
    metrics_summary = metrics_measurement.summary()
    benchmark_summary = benchmark.summary()
    total = combined_emissions([setup_summary, accuracy_summary, metrics_summary, benchmark_summary])
    emissions_per_1000 = None
    energy_per_1000 = None
    if benchmark_summary["emissions_g"] is not None:
        emissions_per_1000 = float(benchmark_summary["emissions_g"] / inference_count * 1000.0)
    if benchmark_summary["energy_kwh"] is not None:
        energy_per_1000 = float(benchmark_summary["energy_kwh"] / inference_count * 1000.0)
    return {
        "pipeline_version": 2,
        "model_key": args.model_key,
        "head_path": str(args.head),
        "head_sha256": sha256_file(args.head),
        "eval_v2_sha256": sha256_file(__file__),
        "model_v2_sha256": sha256_file("model_v2.py"),
        "metric_eval_sha256": sha256_file("eval.py"),
        "encoder": encoder_metadata,
        "head_metadata": head_metadata,
        "dataset": {
            "data_dir": args.data_dir,
            "split": args.split,
            "protein_count": len(records),
            "proteins_sha256": sha256_file(Path(args.data_dir) / "proteins.npz"),
            "splits_sha256": sha256_file(Path(args.data_dir) / "splits.json"),
        },
        "metrics": evaluation["summary"],
        "per_protein": evaluation["per_protein"],
        "confusion_matrix": evaluation["confusion_matrix"],
        "per_class": evaluation["per_class"],
        "inference": {
            "benchmark_proteins": len(benchmark_records),
            "benchmark_protein_ids": [record["id"] for record in benchmark_records],
            "repeats": args.benchmark_repeats,
            "inference_count": inference_count,
            "emissions_g_per_1000": emissions_per_1000,
            "energy_kwh_per_1000": energy_per_1000,
            "throughput_proteins_per_s": float(inference_count / benchmark_summary["duration_s"]),
            "measurement": benchmark_summary,
            "normalization": "Measured subset mean normalized linearly to 1000 complete encoder+PairCNN protein inferences",
        },
        "evaluation_total": {
            **total,
            "setup": setup_summary,
            "accuracy_inference": accuracy_summary,
            "metrics": metrics_summary,
            "inference_benchmark": benchmark_summary,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-dir", default="data/holdout_v2")
    parser.add_argument("--split", default="test")
    parser.add_argument("--benchmark-proteins", type=int, default=12)
    parser.add_argument("--benchmark-repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    if args.benchmark_proteins < 1 or args.benchmark_repeats < 1:
        parser.error("Benchmark counts must be positive")
    torch.set_num_threads(args.threads)
    result = evaluate_v2(args)
    save_json(args.output, result)
    print(json.dumps({
        "output": args.output,
        "model_key": args.model_key,
        "metrics": {key: result["metrics"][key] for key in ["top_l_5_long", "top_l_long", "roc_auc_long", "average_precision_long", "macro_f1"]},
        "emissions_g_per_1000": result["inference"]["emissions_g_per_1000"],
        "throughput_proteins_per_s": result["inference"]["throughput_proteins_per_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
