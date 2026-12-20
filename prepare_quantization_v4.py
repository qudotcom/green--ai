import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from carbon_utils import CarbonMeasurement, save_json, sha256_file
from contact_head import load_contact_regression, predict_contacts_streaming
from data.contact_dataset import read_parquet_records
from model_v3 import load_v3_encoder
from quantization_v4 import VARIANTS, apply_quantization, file_sha256, state_metrics, variant_path


def log_stage(stage):
    rss = psutil.Process().memory_info().rss
    print(f"stage={stage} rss_gib={rss / 1024**3:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--sequence-index", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    measurement = CarbonMeasurement(f"v4_prepare_{args.variant}")
    started = time.perf_counter()
    try:
        with measurement:
            torch.set_num_threads(5)
            record = read_parquet_records(
                "data/raw/contact_prediction_binary_canonical/valid-00000-of-00001.parquet",
                start=args.sequence_index,
                limit=1,
            )[0]
            tokenizer, model, encoder_metadata = load_v3_encoder("esm2_650M")
            log_stage("model_loaded")
            weight, bias = load_contact_regression("artifacts/contact_regression/esm2_650M.pt")
            baseline = predict_contacts_streaming(tokenizer, model, record["sequence"], weight, bias)
            log_stage("baseline_predicted")
            quantization_metadata = apply_quantization(model, args.variant)
            log_stage("quantization_applied")
            observed = predict_contacts_streaming(tokenizer, model, record["sequence"], weight, bias)
            log_stage("variant_predicted")
            difference = np.abs(baseline - observed)
            cache_dir = Path("data/cache_v4/smoke")
            cache_dir.mkdir(parents=True, exist_ok=True)
            baseline_path = cache_dir / f"{args.variant}_fp32.npy"
            observed_path = cache_dir / f"{args.variant}_observed.npy"
            np.save(baseline_path, baseline, allow_pickle=False)
            np.save(observed_path, observed, allow_pickle=False)
            artifact = variant_path(args.variant)
            if args.variant != "FP32":
                artifact.parent.mkdir(parents=True, exist_ok=True)
                temporary = artifact.with_suffix(".tmp")
                torch.save(model.state_dict(), temporary)
                temporary.replace(artifact)
                log_stage("artifact_saved")
            metrics = state_metrics(model)
        payload = {
            "status": "success",
            "variant": args.variant,
            "sequence": {
                "index": record["index"],
                "id": record["id"],
                "length": record["length"],
                "sha256": hashlib.sha256(record["sequence"].encode()).hexdigest(),
            },
            "encoder": encoder_metadata,
            "quantization": quantization_metadata,
            "state_metrics": metrics,
            "artifact_path": None if args.variant == "FP32" else str(artifact),
            "artifact_bytes": None if args.variant == "FP32" else artifact.stat().st_size,
            "artifact_sha256": None if args.variant == "FP32" else file_sha256(artifact),
            "prediction_comparison": {
                "shape": list(baseline.shape),
                "max_abs_difference": float(difference.max()),
                "mean_abs_difference": float(difference.mean()),
                "baseline_sha256": sha256_file(baseline_path),
                "observed_sha256": sha256_file(observed_path),
            },
            "wall_seconds": time.perf_counter() - started,
            "protocol_sha256": sha256_file("PROTOCOL_V4.md"),
            "script_sha256": sha256_file(__file__),
            "carbon": measurement.summary(),
        }
    except Exception as error:
        save_json(args.output, {
            "status": "failed",
            "variant": args.variant,
            "error": f"{type(error).__name__}: {error}",
            "carbon": measurement.summary() if measurement._summary is not None else None,
        })
        raise
    save_json(args.output, payload)
    print(payload, flush=True)


if __name__ == "__main__":
    main()
