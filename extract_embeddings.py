import argparse
import json
import time
from pathlib import Path

import torch

from carbon_utils import CarbonMeasurement, save_json
from data import load_records
from esm_utils import MODELS, embed_batch, embedding_path, load_encoder, save_embedding


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True, choices=sorted(MODELS))
    parser.add_argument("--split", default="all", choices=["all", "development", "train", "validation", "smoke", "test"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--embedding-root", default="embeddings")
    parser.add_argument("--results-dir", default="results/raw")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.start < 0 or args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid chunk arguments")
    torch.set_num_threads(args.threads)
    if args.split == "development":
        records = load_records(data_dir=args.data_dir, split="train") + load_records(data_dir=args.data_dir, split="validation")
    else:
        records = load_records(data_dir=args.data_dir, split=None if args.split == "all" else args.split)
    end = len(records) if args.limit is None else min(len(records), args.start + args.limit)
    selected = records[args.start:end]
    pending = [record for record in selected if args.force or not embedding_path(args.model_key, record["id"], args.embedding_root).exists()]
    stem = f"embeddings_{args.model_key}_{args.split}_{args.start}_{end}"
    if not pending:
        print(json.dumps({"status": "cached", "model_key": args.model_key, "records": len(selected)}, indent=2))
        return
    carbon = CarbonMeasurement(stem)
    started = time.perf_counter()
    try:
        with carbon:
            tokenizer, encoder, encoder_metadata = load_encoder(args.model_key)
            processed = []
            for start in range(0, len(pending), args.batch_size):
                batch = pending[start:start + args.batch_size]
                embeddings = embed_batch(tokenizer, encoder, [record["sequence"] for record in batch])
                for record, embedding in zip(batch, embeddings):
                    if embedding.shape != (record["length"], encoder_metadata["dimension"]):
                        raise ValueError(f"Invalid embedding for {record['id']}: {embedding.shape}")
                    destination = save_embedding(args.model_key, record["id"], embedding, args.embedding_root)
                    processed.append({
                        "id": record["id"],
                        "path": str(destination),
                        "shape": list(embedding.shape),
                        "bytes": int(destination.stat().st_size),
                    })
                print(f"{args.model_key}: {len(processed)}/{len(pending)} pending embeddings", flush=True)
    except Exception as error:
        save_json(Path(args.results_dir) / f"{stem}_failed.json", {
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "config": vars(args),
            "carbon": carbon.summary(),
        })
        raise
    result = {
        "status": "success",
        "model_key": args.model_key,
        "encoder": encoder_metadata,
        "split": args.split,
        "start": args.start,
        "end": end,
        "selected_records": len(selected),
        "processed_records": len(processed),
        "cached_records": len(selected) - len(pending),
        "batch_size": args.batch_size,
        "threads": args.threads,
        "duration_s": float(time.perf_counter() - started),
        "embeddings": processed,
        "carbon": carbon.summary(),
    }
    save_json(Path(args.results_dir) / f"{stem}.json", result)
    print(json.dumps({
        "status": result["status"],
        "model_key": args.model_key,
        "processed_records": len(processed),
        "cached_records": result["cached_records"],
        "duration_s": result["duration_s"],
        "emissions_g": result["carbon"]["emissions_g"],
        "encoder": encoder_metadata,
    }, indent=2))


if __name__ == "__main__":
    main()
