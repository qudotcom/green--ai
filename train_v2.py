import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from carbon_utils import CarbonMeasurement, save_json
from data import DISTANCE_EDGES, load_records, pair_indices
from esm_utils import MODELS, load_cached_embeddings
from eval_v2 import evaluate_head_on_records_v2
from model_v2 import PairCNNHead, load_head_v2, save_head_v2
from train import distillation_loss, sample_pair_indices


def full_label_matrix(record):
    coordinates = record["coordinates"]
    distances = np.linalg.norm(coordinates[:, None, :] - coordinates[None, :, :], axis=2)
    return np.digitize(distances, DISTANCE_EDGES[1:-1], right=False).astype(np.int64)


def parse_dilations(value):
    return tuple(int(item) for item in value.split(","))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True, choices=sorted(MODELS))
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--dilations", default="1,2,4")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-pairs", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--validation-every", type=int, default=2)
    parser.add_argument("--time-limit-s", type=float, default=540.0)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--flip-probability", type=float, default=0.5)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--teacher")
    parser.add_argument("--distillation-weight", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--project-name", default="pair_cnn_training")
    args = parser.parse_args()
    if args.epochs < 1 or args.max_pairs < 8 or args.validation_every < 1:
        parser.error("Invalid epochs, max-pairs or validation-every")
    if not 0.0 <= args.distillation_weight <= 1.0 or not 0.0 <= args.flip_probability <= 1.0:
        parser.error("Invalid distillation weight or flip probability")
    if args.teacher is None and args.distillation_weight != 0.0:
        parser.error("Distillation weight requires a teacher")
    if args.temperature <= 0.0 or args.noise_std < 0.0:
        parser.error("Invalid temperature or noise std")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    dilations = parse_dilations(args.dilations)
    config = {
        "pipeline_version": 2,
        "model_key": args.model_key,
        "epochs": args.epochs,
        "rank": args.rank,
        "channels": args.channels,
        "dilations": list(dilations),
        "dropout": args.dropout,
        "max_pairs": args.max_pairs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "validation_every": args.validation_every,
        "time_limit_s": args.time_limit_s,
        "threads": args.threads,
        "seed": args.seed,
        "flip_probability": args.flip_probability,
        "noise_std": args.noise_std,
        "teacher": args.teacher,
        "distillation_weight": args.distillation_weight,
        "temperature": args.temperature,
    }
    carbon = CarbonMeasurement(args.project_name)
    started = time.perf_counter()
    try:
        with carbon:
            train_records = load_records(split="train")
            validation_records = load_records(split="validation")
            train_embeddings = load_cached_embeddings(args.model_key, train_records)
            validation_embeddings = load_cached_embeddings(args.model_key, validation_records)
            head = PairCNNHead(
                MODELS[args.model_key]["dimension"],
                rank=args.rank,
                channels=args.channels,
                dropout=args.dropout,
                dilations=dilations,
            )
            teacher = None
            teacher_embeddings = None
            teacher_metadata = None
            if args.teacher:
                teacher, teacher_metadata = load_head_v2(args.teacher)
                teacher.requires_grad_(False)
                teacher_embeddings = load_cached_embeddings(teacher_metadata["model_key"], train_records)
            optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            best_score = -np.inf
            best_macro_f1 = -np.inf
            best_state = None
            best_metrics = None
            history = []
            time_limit_hit = False
            completed_epochs = 0
            for epoch in range(1, args.epochs + 1):
                head.train()
                rng = np.random.default_rng(args.seed + epoch)
                order = rng.permutation(len(train_records))
                running_loss = 0.0
                pair_count = 0
                for record_index in order:
                    record = train_records[record_index]
                    embeddings_numpy = train_embeddings[record_index]
                    labels_matrix = full_label_matrix(record)
                    teacher_numpy = None if teacher_embeddings is None else teacher_embeddings[record_index]
                    if rng.random() < args.flip_probability:
                        embeddings_numpy = embeddings_numpy[::-1].copy()
                        labels_matrix = labels_matrix[::-1, ::-1].copy()
                        if teacher_numpy is not None:
                            teacher_numpy = teacher_numpy[::-1].copy()
                    if args.noise_std > 0.0:
                        embeddings_numpy = embeddings_numpy + rng.normal(0.0, args.noise_std, embeddings_numpy.shape).astype(np.float32)
                    first_numpy, second_numpy = pair_indices(record["length"], 6)
                    labels_numpy = labels_matrix[first_numpy, second_numpy]
                    selected = sample_pair_indices(labels_numpy, rng, args.max_pairs)
                    first = torch.from_numpy(first_numpy[selected])
                    second = torch.from_numpy(second_numpy[selected])
                    labels = torch.from_numpy(labels_numpy[selected])
                    logits = head.forward_pairs(torch.from_numpy(embeddings_numpy), first, second)
                    loss = F.cross_entropy(logits, labels)
                    if teacher is not None:
                        with torch.no_grad():
                            teacher_logits = teacher.forward_pairs(torch.from_numpy(teacher_numpy), first, second)
                        distillation = distillation_loss(logits, teacher_logits, args.temperature)
                        loss = (1.0 - args.distillation_weight) * loss + args.distillation_weight * distillation
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
                    optimizer.step()
                    running_loss += float(loss.detach()) * len(selected)
                    pair_count += len(selected)
                completed_epochs = epoch
                epoch_result = {
                    "epoch": epoch,
                    "train_loss": float(running_loss / pair_count),
                    "elapsed_s": float(time.perf_counter() - started),
                }
                if epoch % args.validation_every == 0 or epoch == args.epochs:
                    head.eval()
                    validation, _ = evaluate_head_on_records_v2(head, validation_records, validation_embeddings)
                    metrics = validation["summary"]
                    score = float(metrics["top_l_5_long"])
                    macro_f1 = float(metrics["macro_f1"])
                    epoch_result["validation"] = metrics
                    if best_state is None or score > best_score or (score == best_score and macro_f1 > best_macro_f1):
                        best_score = score
                        best_macro_f1 = macro_f1
                        best_metrics = metrics
                        best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
                history.append(epoch_result)
                if time.perf_counter() - started >= args.time_limit_s:
                    time_limit_hit = True
                    break
            if best_state is None:
                raise RuntimeError("No validation checkpoint was produced")
            head.load_state_dict(best_state)
            metadata = {
                "pipeline_version": 2,
                "model_key": args.model_key,
                "encoder": MODELS[args.model_key],
                "head_parameter_count": head.count_parameters(),
                "training_config": config,
                "best_validation_metrics": best_metrics,
                "teacher_metadata": teacher_metadata,
                "completed_epochs": completed_epochs,
                "time_limit_hit": time_limit_hit,
            }
    except Exception as error:
        save_json(args.metrics, {
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "config": config,
            "carbon": carbon.summary(),
        })
        raise
    save_head_v2(head, metadata, args.output)
    result = {
        "status": "success",
        "pipeline_version": 2,
        "model_path": args.output,
        "model_key": args.model_key,
        "config": config,
        "head_config": head.config(),
        "head_parameter_count": head.count_parameters(),
        "best_validation_metrics": best_metrics,
        "validation_score": float(best_score),
        "history": history,
        "completed_epochs": completed_epochs,
        "time_limit_hit": time_limit_hit,
        "duration_s": float(time.perf_counter() - started),
        "carbon": carbon.summary(),
    }
    save_json(args.metrics, result)
    print(json.dumps({
        "output": args.output,
        "model_key": args.model_key,
        "head_parameter_count": head.count_parameters(),
        "completed_epochs": completed_epochs,
        "time_limit_hit": time_limit_hit,
        "best_validation_top_l_5_long": best_metrics["top_l_5_long"],
        "best_validation_macro_f1": best_metrics["macro_f1"],
        "duration_s": result["duration_s"],
        "training_emissions_g": result["carbon"]["emissions_g"],
    }, indent=2))


if __name__ == "__main__":
    main()
