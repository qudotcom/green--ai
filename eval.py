import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from carbon_utils import CarbonMeasurement, combined_emissions, save_json, sha256_file
from data import load_records, pair_indices, pair_labels
from esm_utils import embed_batch, load_encoder
from model import load_head

RANKING_KEYS = [
    "top_l_medium", "top_l_2_medium", "top_l_5_medium",
    "top_l_long", "top_l_2_long", "top_l_5_long",
    "roc_auc_long", "average_precision_long",
]


def contact_probabilities(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return np.clip(np.sum(exponentials[:, :3], axis=1) / np.sum(exponentials, axis=1), 0.0, 1.0)


def binary_ranking_metrics(scores, labels):
    labels = np.asarray(labels, dtype=np.int64)
    positives = int(np.sum(labels))
    negatives = int(len(labels) - positives)
    if positives == 0 or negatives == 0:
        return {"roc_auc": None, "average_precision": None}
    ranks = rankdata(scores, method="average")
    rank_sum = float(np.sum(ranks[labels == 1]))
    roc_auc = (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    sorted_scores = np.asarray(scores)[order]
    sorted_labels = labels[order]
    distinct = np.where(np.diff(sorted_scores))[0]
    threshold_indices = np.r_[distinct, len(sorted_scores) - 1]
    true_positives = np.cumsum(sorted_labels)[threshold_indices]
    precision = true_positives / (threshold_indices + 1)
    recall = true_positives / positives
    average_precision = float(np.sum((recall - np.r_[0.0, recall[:-1]]) * precision))
    return {"roc_auc": float(roc_auc), "average_precision": average_precision}


def top_l_metrics(scores, labels, first, second, length):
    result = {}
    separation = second - first
    for name, minimum in (("medium", 6), ("long", 24)):
        candidates = np.where(separation >= minimum)[0]
        for suffix, fraction in (("top_l", 1.0), ("top_l_2", 0.5), ("top_l_5", 0.2)):
            key = f"{suffix}_{name}"
            if len(candidates) == 0:
                result[key] = None
                continue
            count = min(len(candidates), max(1, int(length * fraction)))
            ordered = candidates[np.argsort(-scores[candidates], kind="mergesort")[:count]]
            result[key] = float(np.mean(labels[ordered]))
    return result


def confusion_metrics(confusion):
    confusion = np.asarray(confusion, dtype=np.int64)
    support = np.sum(confusion, axis=1)
    predicted = np.sum(confusion, axis=0)
    true_positives = np.diag(confusion)
    per_class = []
    for class_index in range(confusion.shape[0]):
        precision = None if predicted[class_index] == 0 else float(true_positives[class_index] / predicted[class_index])
        recall = None if support[class_index] == 0 else float(true_positives[class_index] / support[class_index])
        f1 = None
        if precision is not None and recall is not None and precision + recall > 0.0:
            f1 = float(2.0 * precision * recall / (precision + recall))
        elif support[class_index] > 0 or predicted[class_index] > 0:
            f1 = 0.0
        per_class.append({
            "class_index": class_index,
            "support": int(support[class_index]),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })
    valid_f1 = [item["f1"] for item in per_class if item["f1"] is not None]
    total = int(np.sum(confusion))
    weighted_f1 = None
    if total > 0:
        weighted_f1 = float(sum(item["f1"] * item["support"] for item in per_class if item["f1"] is not None) / total)
    return {
        "macro_f1": float(np.mean(valid_f1)) if valid_f1 else None,
        "weighted_f1": weighted_f1,
        "accuracy": float(np.trace(confusion) / total) if total > 0 else None,
        "per_class": per_class,
    }


def distogram_metrics(logits, labels):
    predictions = np.argmax(logits, axis=1)
    confusion = np.zeros((8, 8), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    return confusion, confusion_metrics(confusion)


def metric_aggregate(per_protein, key):
    values = [entry["metrics"][key] for entry in per_protein if entry["metrics"].get(key) is not None]
    if not values:
        return {"value": None, "std": None, "count": 0}
    return {
        "value": float(np.mean(values)),
        "std": float(np.std(values)),
        "count": int(len(values)),
    }


def evaluate_predictions(predictions):
    per_protein = []
    total_confusion = np.zeros((8, 8), dtype=np.int64)
    for prediction in predictions:
        logits = prediction["logits"]
        labels = prediction["labels"]
        first = prediction["first"]
        second = prediction["second"]
        scores = contact_probabilities(logits)
        metrics = top_l_metrics(scores, labels < 3, first, second, prediction["length"])
        long_mask = (second - first) >= 24
        ranking = binary_ranking_metrics(scores[long_mask], (labels[long_mask] < 3).astype(np.int64))
        metrics["roc_auc_long"] = ranking["roc_auc"]
        metrics["average_precision_long"] = ranking["average_precision"]
        confusion, distogram = distogram_metrics(logits, labels)
        total_confusion += confusion
        per_protein.append({
            "id": prediction["id"],
            "length": int(prediction["length"]),
            "metrics": metrics,
            "distogram": distogram,
        })
    summary = {}
    for key in RANKING_KEYS:
        aggregate = metric_aggregate(per_protein, key)
        summary[key] = aggregate["value"]
        summary[f"{key}_std"] = aggregate["std"]
        summary[f"{key}_count"] = aggregate["count"]
    aggregate_distogram = confusion_metrics(total_confusion)
    summary["macro_f1"] = aggregate_distogram["macro_f1"]
    summary["weighted_f1"] = aggregate_distogram["weighted_f1"]
    summary["accuracy"] = aggregate_distogram["accuracy"]
    summary["protein_count"] = len(predictions)
    return {
        "summary": summary,
        "per_protein": per_protein,
        "confusion_matrix": total_confusion.tolist(),
        "per_class": aggregate_distogram["per_class"],
    }


def prediction_for_record(head, record, embedding):
    first, second = pair_indices(record["length"], 6)
    _, labels = pair_labels(record["coordinates"], first, second)
    with torch.inference_mode():
        logits = head(
            torch.from_numpy(embedding),
            torch.from_numpy(first),
            torch.from_numpy(second),
        ).cpu().numpy()
    return {
        "id": record["id"],
        "length": record["length"],
        "first": first,
        "second": second,
        "labels": labels,
        "logits": logits,
    }


def evaluate_head_on_records(head, records, embeddings):
    predictions = [prediction_for_record(head, record, embedding) for record, embedding in zip(records, embeddings)]
    return evaluate_predictions(predictions), predictions


def select_benchmark_records(records, count):
    ordered = sorted(records, key=lambda record: (record["length"], record["id"]))
    if count >= len(ordered):
        return ordered
    indices = np.linspace(0, len(ordered) - 1, num=count, dtype=int)
    return [ordered[index] for index in indices]


def save_example(path, record, prediction):
    length = record["length"]
    scores = np.full((length, length), np.nan, dtype=np.float32)
    labels = np.full((length, length), 255, dtype=np.uint8)
    probabilities = contact_probabilities(prediction["logits"])
    first = prediction["first"]
    second = prediction["second"]
    scores[first, second] = probabilities
    scores[second, first] = probabilities
    labels[first, second] = prediction["labels"]
    labels[second, first] = prediction["labels"]
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        id=np.asarray(record["id"]),
        sequence=np.asarray(record["sequence"]),
        scores=scores,
        labels=labels,
        length=np.asarray(length),
    )


def evaluate(args):
    setup = CarbonMeasurement("eval_setup")
    with setup:
        head, head_metadata = load_head(args.head)
        if head_metadata["model_key"] != args.model_key:
            raise ValueError("Head and encoder model keys do not match")
        tokenizer, encoder, encoder_metadata = load_encoder(args.model_key)
        records = load_records(data_dir=args.data_dir, split=args.split)
        benchmark_records = select_benchmark_records(records, args.benchmark_proteins)
        benchmark_pairs = {record["id"]: pair_indices(record["length"], 6) for record in benchmark_records}
    predictions = []
    accuracy = CarbonMeasurement("eval_accuracy_inference")
    with accuracy:
        for record in records:
            embedding = embed_batch(tokenizer, encoder, [record["sequence"]])[0]
            predictions.append(prediction_for_record(head, record, embedding))
    metrics_measurement = CarbonMeasurement("eval_metrics")
    with metrics_measurement:
        evaluation = evaluate_predictions(predictions)
    inference_count = 0
    benchmark = CarbonMeasurement("eval_inference_benchmark")
    with benchmark:
        for _ in range(args.benchmark_repeats):
            for record in benchmark_records:
                embedding = embed_batch(tokenizer, encoder, [record["sequence"]])[0]
                first, second = benchmark_pairs[record["id"]]
                with torch.inference_mode():
                    head(torch.from_numpy(embedding), torch.from_numpy(first), torch.from_numpy(second))
                inference_count += 1
    if args.example_output:
        save_example(args.example_output, records[0], predictions[0])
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
        "model_key": args.model_key,
        "head_path": str(args.head),
        "head_sha256": sha256_file(args.head),
        "eval_sha256": sha256_file(__file__),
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
            "normalization": "Measured subset mean normalized linearly to 1000 complete encoder+head protein inferences",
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
    parser.add_argument("--data-dir", default="data/holdout")
    parser.add_argument("--split", default="test")
    parser.add_argument("--benchmark-proteins", type=int, default=12)
    parser.add_argument("--benchmark-repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--example-output")
    args = parser.parse_args()
    if args.benchmark_proteins < 1 or args.benchmark_repeats < 1:
        parser.error("Benchmark counts must be positive")
    torch.set_num_threads(args.threads)
    result = evaluate(args)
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
