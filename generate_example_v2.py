import argparse
import json
from pathlib import Path

import numpy as np
import torch

from carbon_utils import CarbonMeasurement, save_json, sha256_file
from data import load_records
from esm_utils import embed_batch, load_encoder
from eval import contact_probabilities, prediction_for_record
from eval_v2 import prediction_for_record_v2
from model import load_head
from model_v2 import load_head_v2


def score_matrix(prediction, length):
    scores = np.full((length, length), np.nan, dtype=np.float32)
    probabilities = contact_probabilities(prediction["logits"])
    first, second = prediction["first"], prediction["second"]
    scores[first, second] = probabilities
    scores[second, first] = probabilities
    return scores


def label_matrix(prediction, length):
    labels = np.full((length, length), 255, dtype=np.uint8)
    first, second = prediction["first"], prediction["second"]
    labels[first, second] = prediction["labels"]
    labels[second, first] = prediction["labels"]
    return labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="experiments_v2_log.json")
    parser.add_argument("--data-dir", default="data/holdout_v2")
    parser.add_argument("--heavy-head", default="artifacts/heavy_650M.pt")
    parser.add_argument("--best-head", default="artifacts/best_model_v2.pt")
    parser.add_argument("--output", default="results/v2_example_predictions.npz")
    parser.add_argument("--metadata", default="results/v2_example_selection.json")
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    log = json.loads(Path(args.log).read_text(encoding="utf-8"))
    evaluation = log["final_evaluations"]["v2_pairCNN_150M"]
    ranked = sorted(evaluation["per_protein"], key=lambda entry: (entry["metrics"]["top_l_5_long"], entry["id"]))
    selected_index = len(ranked) // 2
    selected_metrics = ranked[selected_index]
    records = load_records(data_dir=args.data_dir, split="test")
    record = next(record for record in records if record["id"] == selected_metrics["id"])
    predictions = {}
    carbon = {}
    specifications = [
        ("heavy", "esm2_650M", args.heavy_head, load_head, prediction_for_record),
        ("best", "esm2_150M", args.best_head, load_head_v2, prediction_for_record_v2),
    ]
    for name, model_key, head_path, loader, predictor in specifications:
        measurement = CarbonMeasurement(f"v2_example_{name}")
        with measurement:
            head, metadata = loader(head_path)
            if metadata["model_key"] != model_key:
                raise ValueError("Example head and encoder mismatch")
            tokenizer, encoder, _ = load_encoder(model_key)
            embedding = embed_batch(tokenizer, encoder, [record["sequence"]])[0]
            predictions[name] = predictor(head, record, embedding)
        carbon[name] = measurement.summary()
    length = record["length"]
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        id=np.asarray(record["id"]),
        sequence=np.asarray(record["sequence"]),
        length=np.asarray(length),
        labels=label_matrix(predictions["best"], length),
        heavy_scores=score_matrix(predictions["heavy"], length),
        best_scores=score_matrix(predictions["best"], length),
    )
    total_emissions = sum(item["emissions_g"] for item in carbon.values())
    metadata = {
        "selection_rule": "Upper median (index len/2 after ascending sort) of frozen holdout V2 PairCNN top_l_5_long, ties broken by protein id",
        "selected_index": selected_index,
        "protein_count": len(ranked),
        "record_id": record["id"],
        "selected_holdout_metrics": selected_metrics["metrics"],
        "purpose": "Illustration only; no model or hyperparameter changes after holdout opening",
        "heavy_head_sha256": sha256_file(args.heavy_head),
        "best_head_sha256": sha256_file(args.best_head),
        "carbon": carbon,
        "total_emissions_g": total_emissions,
    }
    save_json(args.metadata, metadata)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
