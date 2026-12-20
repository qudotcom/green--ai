import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from carbon_utils import CarbonMeasurement, save_json, sha256_file
from model_v3 import AttentionLogisticRegressor


EXPERIMENTS = {
    "supervised_8M": {"model_key": "esm2_8M", "train_limit": 12041, "teacher": None},
    "supervised_35M": {"model_key": "esm2_35M", "train_limit": 12041, "teacher": None},
    "supervised_150M": {"model_key": "esm2_150M", "train_limit": 4096, "teacher": None},
    "distill_35M_from_650M": {
        "model_key": "esm2_35M",
        "train_limit": 12041,
        "teacher": {"model_key": "esm2_650M", "train_limit": 1024, "temperature": 2.0},
    },
}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dataset_paths(model_key, train_limit, root="data/cache_v3"):
    directory = Path(root) / model_key / "train"
    prefix = directory / f"dataset_{train_limit}"
    return {
        "features": prefix.with_suffix(".features.npy"),
        "labels": prefix.with_suffix(".labels.npy"),
        "offsets": prefix.with_suffix(".offsets.npy"),
        "indices": prefix.with_suffix(".indices.npy"),
        "standardization": prefix.with_suffix(".standardization.npz"),
        "metadata": prefix.with_suffix(".json"),
    }


def prepare_dataset(model_key, train_limit):
    paths = dataset_paths(model_key, train_limit)
    cache_paths = [Path("data/cache_v3") / model_key / "train" / "sample" / f"{index:05d}.npz" for index in range(train_limit)]
    missing = [str(path) for path in cache_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} feature caches; first: {missing[0]}")
    if all(path.exists() for path in paths.values()):
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        features = np.load(paths["features"], mmap_mode="r", allow_pickle=False)
        labels = np.load(paths["labels"], mmap_mode="r", allow_pickle=False)
        with np.load(paths["standardization"], allow_pickle=False) as payload:
            mean, scale = payload["mean"], payload["scale"]
        if features.shape != (metadata["pair_count"], metadata["feature_dim"]):
            raise ValueError("Cached dataset shape mismatch")
        return features, labels, mean, scale, metadata, paths
    row_counts = []
    record_indices = []
    feature_dim = None
    for expected_index, path in enumerate(cache_paths):
        with np.load(path, allow_pickle=False) as payload:
            if int(payload["index"]) != expected_index:
                raise ValueError(f"Unexpected record index in {path}")
            block = payload["features"]
            if block.ndim != 2 or len(block) != len(payload["labels"]):
                raise ValueError(f"Invalid feature block in {path}")
            if feature_dim is None:
                feature_dim = block.shape[1]
            if block.shape[1] != feature_dim:
                raise ValueError(f"Feature dimension mismatch in {path}")
            row_counts.append(len(block))
            record_indices.append(expected_index)
    offsets = np.concatenate([[0], np.cumsum(row_counts, dtype=np.int64)]).astype(np.int64)
    pair_count = int(offsets[-1])
    features = np.lib.format.open_memmap(paths["features"], mode="w+", dtype=np.float32, shape=(pair_count, feature_dim))
    labels = np.lib.format.open_memmap(paths["labels"], mode="w+", dtype=np.float32, shape=(pair_count,))
    sums = np.zeros(feature_dim, dtype=np.float64)
    square_sums = np.zeros(feature_dim, dtype=np.float64)
    for path, start, stop in zip(cache_paths, offsets[:-1], offsets[1:]):
        with np.load(path, allow_pickle=False) as payload:
            block = payload["features"]
            features[start:stop] = block
            labels[start:stop] = payload["labels"]
            sums += np.sum(block, axis=0, dtype=np.float64)
            square_sums += np.sum(np.square(block, dtype=np.float64), axis=0, dtype=np.float64)
    features.flush()
    labels.flush()
    mean = (sums / pair_count).astype(np.float32)
    variance = np.maximum(square_sums / pair_count - (sums / pair_count) ** 2, 0.0)
    scale = np.maximum(np.sqrt(variance), 1e-6).astype(np.float32)
    np.save(paths["offsets"], offsets, allow_pickle=False)
    np.save(paths["indices"], np.asarray(record_indices, dtype=np.int64), allow_pickle=False)
    np.savez(paths["standardization"], mean=mean, scale=scale)
    metadata = {
        "model_key": model_key,
        "train_limit": train_limit,
        "record_count": train_limit,
        "pair_count": pair_count,
        "feature_dim": feature_dim,
        "positive_count": int(labels.sum()),
        "negative_count": int(pair_count - labels.sum()),
        "standardization": "train_only_float64_moments_float32_storage_min_scale_1e-6",
        "feature_sha256": file_sha256(paths["features"]),
        "labels_sha256": file_sha256(paths["labels"]),
    }
    save_json(paths["metadata"], metadata)
    del features, labels
    features = np.load(paths["features"], mmap_mode="r", allow_pickle=False)
    labels = np.load(paths["labels"], mmap_mode="r", allow_pickle=False)
    return features, labels, mean, scale, metadata, paths


def prepare_soft_labels(model_key, train_limit, dataset_metadata, paths, teacher):
    pair_count = dataset_metadata["pair_count"]
    soft_labels = np.lib.format.open_memmap(
        paths["features"].with_suffix(".soft_labels.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(pair_count,),
    )
    soft_labels[:] = np.nan
    offsets = np.load(paths["offsets"], allow_pickle=False)
    teacher_limit = teacher["train_limit"]
    for index in range(teacher_limit):
        student_path = Path("data/cache_v3") / model_key / "train" / "sample" / f"{index:05d}.npz"
        teacher_path = Path("data/cache_v3") / teacher["model_key"] / "train" / "teacher" / f"{index:05d}.npz"
        with np.load(student_path, allow_pickle=False) as student, np.load(teacher_path, allow_pickle=False) as teacher_payload:
            for key in ("first", "second", "labels"):
                if not np.array_equal(student[key], teacher_payload[key]):
                    raise ValueError(f"Teacher/student pair mismatch at record {index}: {key}")
            start, stop = int(offsets[index]), int(offsets[index + 1])
            probabilities = teacher_payload["official_probabilities"]
            if len(probabilities) != stop - start:
                raise ValueError(f"Teacher probability count mismatch at record {index}")
            soft_labels[start:stop] = probabilities
    soft_labels.flush()
    return soft_labels


def mixed_distillation_loss(logits, labels, teacher_probability, temperature):
    hard_losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    distill_mask = torch.isfinite(teacher_probability)
    safe_probability = torch.where(distill_mask, teacher_probability, torch.full_like(teacher_probability, 0.5))
    safe_probability = safe_probability.clamp(1e-7, 1.0 - 1e-7)
    teacher_logits = torch.log(safe_probability / (1.0 - safe_probability))
    soft_targets = torch.sigmoid(teacher_logits / temperature)
    soft_losses = F.binary_cross_entropy_with_logits(logits / temperature, soft_targets, reduction="none")
    return torch.where(distill_mask, 0.5 * hard_losses + 0.5 * soft_losses, hard_losses)


def save_checkpoint(path, model, mean, scale, metadata, epoch):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({
        "state_dict": model.state_dict(),
        "feature_mean": torch.from_numpy(mean),
        "feature_scale": torch.from_numpy(scale),
        "metadata": metadata,
        "epoch": epoch,
    }, temporary)
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
    parser.add_argument("--result-path", required=True)
    parser.add_argument("--output-dir", default="artifacts/v3_candidates")
    return parser.parse_args()


def main():
    args = parse_args()
    spec = EXPERIMENTS[args.experiment]
    measurement = CarbonMeasurement(f"v3_train_{args.experiment}")
    started = time.perf_counter()
    epoch_history = []
    try:
        with measurement:
            torch.manual_seed(42)
            np.random.seed(42)
            torch.set_num_threads(5)
            features, labels, mean, scale, dataset_metadata, paths = prepare_dataset(
                spec["model_key"], spec["train_limit"]
            )
            soft_labels = None
            if spec["teacher"] is not None:
                soft_labels = prepare_soft_labels(
                    spec["model_key"], spec["train_limit"], dataset_metadata, paths, spec["teacher"]
                )
            model = AttentionLogisticRegressor(dataset_metadata["feature_dim"])
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
            generator = np.random.default_rng(42)
            pair_count = dataset_metadata["pair_count"]
            metadata = {
                "experiment": args.experiment,
                "model_key": spec["model_key"],
                "train_limit": spec["train_limit"],
                "train_record_count": dataset_metadata["record_count"],
                "train_pair_count": pair_count,
                "feature_dim": dataset_metadata["feature_dim"],
                "dataset_sha256": dataset_metadata["feature_sha256"],
                "labels_sha256": dataset_metadata["labels_sha256"],
                "optimizer": "AdamW",
                "learning_rate": 0.01,
                "weight_decay": 1e-4,
                "batch_size": 1024,
                "max_epochs": 20,
                "gradient_clip": 5.0,
                "seed": 42,
                "teacher": spec["teacher"],
                "teacher_probability_clip": 1e-7 if spec["teacher"] is not None else None,
                "training_script_sha256": sha256_file(__file__),
            }
            for epoch in range(1, 21):
                epoch_started = time.perf_counter()
                model.train()
                order = generator.permutation(pair_count)
                loss_sum = 0.0
                for start in range(0, pair_count, 1024):
                    indices = order[start:start + 1024]
                    batch = np.asarray(features[indices], dtype=np.float32)
                    batch = (batch - mean) / scale
                    batch_labels = np.asarray(labels[indices], dtype=np.float32)
                    features_tensor = torch.from_numpy(batch)
                    labels_tensor = torch.from_numpy(batch_labels)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(features_tensor)
                    if soft_labels is None:
                        losses = F.binary_cross_entropy_with_logits(logits, labels_tensor, reduction="none")
                    else:
                        teacher_probability = torch.from_numpy(
                            np.asarray(soft_labels[indices], dtype=np.float32)
                        )
                        losses = mixed_distillation_loss(
                            logits,
                            labels_tensor,
                            teacher_probability,
                            spec["teacher"]["temperature"],
                        )
                    loss = losses.mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
                    loss_sum += float(loss.detach()) * len(indices)
                record = {
                    "epoch": epoch,
                    "loss": loss_sum / pair_count,
                    "seconds": time.perf_counter() - epoch_started,
                }
                epoch_history.append(record)
                print(record, flush=True)
                if epoch in {5, 10, 20}:
                    checkpoint_metadata = dict(metadata)
                    checkpoint_metadata["epoch"] = epoch
                    checkpoint_metadata["loss"] = record["loss"]
                    save_checkpoint(
                        Path(args.output_dir) / args.experiment / f"epoch_{epoch}.pt",
                        model,
                        mean,
                        scale,
                        checkpoint_metadata,
                        epoch,
                    )
        payload = {
            "status": "success",
            "experiment": args.experiment,
            "spec": spec,
            "dataset": dataset_metadata,
            "epochs": epoch_history,
            "checkpoints": [
                str(Path(args.output_dir) / args.experiment / f"epoch_{epoch}.pt")
                for epoch in (5, 10, 20)
            ],
            "checkpoint_sha256": {
                str(Path(args.output_dir) / args.experiment / f"epoch_{epoch}.pt"): sha256_file(
                    Path(args.output_dir) / args.experiment / f"epoch_{epoch}.pt"
                )
                for epoch in (5, 10, 20)
            },
            "wall_seconds": time.perf_counter() - started,
            "carbon": measurement.summary(),
        }
    except Exception as error:
        save_json(args.result_path, {
            "status": "failed",
            "experiment": args.experiment,
            "error": f"{type(error).__name__}: {error}",
            "epochs": epoch_history,
            "carbon": measurement.summary(),
        })
        raise
    save_json(args.result_path, payload)
    print(payload, flush=True)


if __name__ == "__main__":
    main()
