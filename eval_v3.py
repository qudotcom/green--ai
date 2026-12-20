import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from carbon_utils import CarbonMeasurement, save_json, sha256_file
from data.contact_dataset import contact_matrix, read_casp16_records, read_parquet_records, select_benchmark_records
from eval import binary_ranking_metrics, metric_aggregate
from extract_features_v3 import DATASETS
from model_v3 import load_logistic_checkpoint


METRIC_KEYS = [
    "top_l_long",
    "top_l_2_long",
    "top_l_5_long",
    "roc_auc_long",
    "average_precision_long",
]


def long_range_metrics(scores, labels, length):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    order = np.argsort(-scores, kind="mergesort")
    result = {}
    for name, fraction in (("top_l_long", 1.0), ("top_l_2_long", 0.5), ("top_l_5_long", 0.2)):
        count = min(len(scores), max(1, int(length * fraction)))
        result[name] = float(np.mean(labels[order[:count]])) if count else None
    ranking = binary_ranking_metrics(scores, labels)
    result["roc_auc_long"] = ranking["roc_auc"]
    result["average_precision_long"] = ranking["average_precision"]
    return result


def records_for_evaluation(split, benchmark_selection=None):
    if split == "casp16":
        records = read_casp16_records()
    else:
        records = read_parquet_records(DATASETS[split])
    if benchmark_selection is not None:
        records = select_benchmark_records(records, benchmark_selection)
    return records


def summarize_metrics(per_protein):
    summary = {}
    for key in METRIC_KEYS:
        aggregate = metric_aggregate(per_protein, key)
        summary[key] = aggregate["value"]
        summary[f"{key}_std"] = aggregate["std"]
        summary[f"{key}_count"] = aggregate["count"]
    summary["protein_count"] = len(per_protein)
    return summary


def target_macro_metrics(per_protein):
    targets = sorted({entry["target"] for entry in per_protein})
    target_entries = []
    for target in targets:
        rows = [entry for entry in per_protein if entry["target"] == target]
        metrics = {}
        for key in METRIC_KEYS:
            values = [entry["metrics"][key] for entry in rows if entry["metrics"].get(key) is not None]
            metrics[key] = float(np.mean(values)) if values else None
        target_entries.append({"target": target, "row_count": len(rows), "metrics": metrics})
    summary = {}
    for key in METRIC_KEYS:
        values = [entry["metrics"][key] for entry in target_entries if entry["metrics"][key] is not None]
        summary[key] = float(np.mean(values)) if values else None
        summary[f"{key}_std"] = float(np.std(values)) if values else None
        summary[f"{key}_count"] = len(values)
    summary["protein_count"] = len(target_entries)
    summary["row_count"] = len(per_protein)
    return summary, target_entries


def evaluate_cache(records, cache_dir):
    outputs = {}
    for record in records:
        path = Path(cache_dir) / f"{record['index']:05d}.npz"
        with np.load(path, allow_pickle=False) as payload:
            if int(payload["index"]) != record["index"] or str(payload["id"]) != record["id"]:
                raise ValueError(f"Cache identity mismatch: {path}")
            if int(payload["length"]) != record["length"]:
                raise ValueError(f"Cache length mismatch: {path}")
            first, second = payload["first"], payload["second"]
            if len(first) and np.any(second - first < 24):
                raise ValueError(f"Non-long-range pair in {path}")
            labels = contact_matrix(record)[first, second].astype(np.int64)
            names = list(payload["names"])
            scores = payload["scores"]
            if scores.shape != (len(first), len(names)):
                raise ValueError(f"Score shape mismatch in {path}")
            for column, name in enumerate(names):
                name = str(name)
                metrics = long_range_metrics(scores[:, column], labels, record["length"])
                entry = {
                    "id": record["id"],
                    "index": record["index"],
                    "target": record.get("target"),
                    "length": record["length"],
                    "metrics": metrics,
                }
                outputs.setdefault(name, []).append(entry)
    results = {}
    for name, per_protein in outputs.items():
        summary = summarize_metrics(per_protein)
        result = {
            "summary": summary,
            "primary_summary": summary,
            "primary_aggregation": "macro_per_protein",
            "per_protein": per_protein,
        }
        if per_protein and per_protein[0]["target"] is not None:
            primary, targets = target_macro_metrics(per_protein)
            result["primary_summary"] = primary
            result["primary_aggregation"] = "macro_per_unique_native_target"
            result["per_target"] = targets
            result["row_macro_summary"] = summary
        results[name] = result
    return results


def summarize(args):
    if args.stage == "selection" and args.split != "valid":
        raise ValueError("Selection metrics are restricted to validation")
    if args.stage == "selection" and args.benchmark_selection is None:
        raise ValueError("Selection requires the deterministic validation subset")
    measurement = CarbonMeasurement(f"v3_metrics_{args.stage}_{args.model_key}_{args.split}_{args.cache_tag}")
    try:
        with measurement:
            records = records_for_evaluation(args.split, args.benchmark_selection)
            cache_dir = Path(args.cache_root) / args.model_key / args.split / f"predict_{args.cache_tag}"
            outputs = evaluate_cache(records, cache_dir)
            extraction = json.loads(Path(args.extraction_result).read_text(encoding="utf-8"))
            if extraction.get("status") != "success":
                raise ValueError("Extraction result is not successful")
            expected = {
                "model_key": args.model_key,
                "split": args.split,
                "cache_tag": args.cache_tag,
                "benchmark_selection": args.benchmark_selection,
                "stage": args.stage,
            }
            for key, value in expected.items():
                if extraction.get(key) != value:
                    raise ValueError(f"Extraction {key} mismatch: {extraction.get(key)} != {value}")
        payload = {
            "status": "success",
            "stage": args.stage,
            "model_key": args.model_key,
            "split": args.split,
            "cache_tag": args.cache_tag,
            "benchmark_selection": args.benchmark_selection,
            "record_count": len(records),
            "record_ids": [record["id"] for record in records],
            "extraction_result": args.extraction_result,
            "extraction": extraction,
            "outputs": outputs,
            "eval_script_sha256": sha256_file(__file__),
            "carbon": measurement.summary(),
        }
    except Exception as error:
        save_json(args.output, {
            "status": "failed",
            "stage": args.stage,
            "error": f"{type(error).__name__}: {error}",
            "carbon": measurement.summary(),
        })
        raise
    save_json(args.output, payload)
    print({name: result["primary_summary"] for name, result in outputs.items()}, flush=True)


def select(args):
    measurement = CarbonMeasurement("v3_candidate_selection")
    with measurement:
        candidates = []
        official = []
        for input_path in args.inputs:
            payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
            if payload.get("status") != "success" or payload.get("stage") != "selection" or payload.get("split") != "valid":
                raise ValueError(f"Invalid selection input: {input_path}")
            extraction = payload["extraction"]
            checkpoint_by_epoch = {}
            for checkpoint_path in extraction.get("candidates", []):
                checkpoint = load_logistic_checkpoint(checkpoint_path)
                checkpoint_by_epoch[f"epoch_{checkpoint['epoch']}"] = (checkpoint_path, checkpoint)
            for name, result in payload["outputs"].items():
                summary = result["primary_summary"]
                row = {
                    "input": input_path,
                    "model_key": payload["model_key"],
                    "output": name,
                    "top_l_5_long": summary["top_l_5_long"],
                    "roc_auc_long": summary["roc_auc_long"],
                    "average_precision_long": summary["average_precision_long"],
                    "top_l_long": summary["top_l_long"],
                }
                if name == "official":
                    official.append(row)
                    continue
                if name not in checkpoint_by_epoch:
                    raise ValueError(f"No checkpoint mapping for {name} in {input_path}")
                checkpoint_path, checkpoint = checkpoint_by_epoch[name]
                row.update({
                    "experiment": checkpoint["metadata"]["experiment"],
                    "epoch": checkpoint["epoch"],
                    "checkpoint": checkpoint_path,
                    "checkpoint_sha256": sha256_file(checkpoint_path),
                    "train_record_count": checkpoint["metadata"]["train_record_count"],
                })
                candidates.append(row)
        if not candidates:
            raise ValueError("No trained candidates supplied")
        candidates.sort(
            key=lambda row: (
                row["top_l_5_long"] is not None,
                row["top_l_5_long"] if row["top_l_5_long"] is not None else -np.inf,
                row["roc_auc_long"] if row["roc_auc_long"] is not None else -np.inf,
            ),
            reverse=True,
        )
        selected = candidates[0]
        result = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "candidate_selected_before_holdout_opening",
            "selection_rule": "maximum macro top-L/5 long-range on deterministic 256 validation proteins; ties broken by ROC-AUC long-range",
            "validation_record_count": 256,
            "selected": selected,
            "candidates": candidates,
            "official_validation_reference": official,
            "test_prediction_metrics_computed": False,
            "casp16_prediction_metrics_computed": False,
        }
    result["carbon"] = measurement.summary()
    save_json(args.output, result)
    print(json.dumps(selected, indent=2), flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    summarize_parser = subparsers.add_parser("summarize")
    summarize_parser.add_argument("--stage", required=True, choices=["selection", "final"])
    summarize_parser.add_argument("--model-key", required=True)
    summarize_parser.add_argument("--split", required=True, choices=["valid", "test", "casp16"])
    summarize_parser.add_argument("--cache-tag", required=True)
    summarize_parser.add_argument("--cache-root", default="data/cache_v3")
    summarize_parser.add_argument("--benchmark-selection", type=int)
    summarize_parser.add_argument("--extraction-result", required=True)
    summarize_parser.add_argument("--output", required=True)
    summarize_parser.set_defaults(function=summarize)
    select_parser = subparsers.add_parser("select")
    select_parser.add_argument("--inputs", nargs="+", required=True)
    select_parser.add_argument("--output", required=True)
    select_parser.set_defaults(function=select)
    return parser.parse_args()


def main():
    args = parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
