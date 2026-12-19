import argparse
import json
from pathlib import Path

import numpy as np
import torch

from carbon_utils import CarbonMeasurement, save_json
from data import load_records
from esm_utils import embed_batch, load_encoder
from eval import contact_probabilities, prediction_for_record
from model import load_head


def score_matrix(prediction, length):
    scores = np.full((length, length), np.nan, dtype=np.float32)
    probabilities = contact_probabilities(prediction["logits"])
    first = prediction["first"]
    second = prediction["second"]
    scores[first, second] = probabilities
    scores[second, first] = probabilities
    return scores


def label_matrix(prediction, length):
    labels = np.full((length, length), 255, dtype=np.uint8)
    first = prediction["first"]
    second = prediction["second"]
    labels[first, second] = prediction["labels"]
    labels[second, first] = prediction["labels"]
    return labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="results/raw/best_holdout.json")
    parser.add_argument("--data-dir", default="data/holdout")
    parser.add_argument("--heavy-head", default="artifacts/heavy_650M.pt")
    parser.add_argument("--best-head", default="artifacts/best_model.pt")
    parser.add_argument("--output", default="results/example_predictions.npz")
    parser.add_argument("--metadata", default="results/example_selection.json")
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    evaluation = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    ranked = sorted(evaluation["per_protein"], key=lambda entry: (entry["metrics"]["top_l_5_long"], entry["id"]))
    selected_index = len(ranked) // 2
    selected_metrics = ranked[selected_index]
    records = load_records(data_dir=args.data_dir, split="test")
    record = next(record for record in records if record["id"] == selected_metrics["id"])
    predictions = {}
    carbon = {}
    for name, model_key, head_path in [
        ("heavy", "esm2_650M", args.heavy_head),
        ("best", "esm2_8M", args.best_head),
    ]:
        measurement = CarbonMeasurement(f"example_{name}")
        with measurement:
            head, metadata = load_head(head_path)
            if metadata["model_key"] != model_key:
                raise ValueError("Example head and encoder mismatch")
            tokenizer, encoder, _ = load_encoder(model_key)
            embedding = embed_batch(tokenizer, encoder, [record["sequence"]])[0]
            predictions[name] = prediction_for_record(head, record, embedding)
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
        "selection_rule": "Upper median (index len/2 after ascending sort) of frozen holdout top_l_5_long, ties broken by protein id",
        "selected_index": selected_index,
        "protein_count": len(ranked),
        "record_id": record["id"],
        "selected_holdout_metrics": selected_metrics["metrics"],
        "purpose": "Illustration only; no model or hyperparameter changes after holdout",
        "carbon": carbon,
        "total_emissions_g": total_emissions,
    }
    save_json(args.metadata, metadata)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
