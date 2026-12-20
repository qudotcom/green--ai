import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from carbon_utils import CarbonMeasurement, save_json, sha256_file


EVALUATED_VARIANTS = ["FP32", "INT8-ALL", "INT8-ALL-PC"]


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/v4_selection.json")
    args = parser.parse_args()
    measurement = CarbonMeasurement("v4_candidate_selection")
    with measurement:
        payloads = {
            variant: load_json(f"results/raw/v4_selection_{variant}.json")
            for variant in EVALUATED_VARIANTS
        }
        for variant, payload in payloads.items():
            if payload.get("status") != "success" or payload.get("stage") != "selection_validation_only":
                raise ValueError(f"Invalid selection payload for {variant}")
            if payload.get("record_count") != 256:
                raise ValueError(f"Invalid selection count for {variant}")
        baseline = payloads["FP32"]
        baseline_top = baseline["metrics"]["top_l_5_long"]
        baseline_e = baseline["inference"]["emissions_g_per_1000"]
        candidates = []
        for variant in EVALUATED_VARIANTS[1:]:
            payload = payloads[variant]
            top = payload["metrics"]["top_l_5_long"]
            emissions = payload["inference"]["emissions_g_per_1000"]
            drop = baseline_top - top
            eligible = drop <= 0.02 and emissions < baseline_e
            candidates.append({
                "variant": variant,
                "top_l_5_long": top,
                "top_l_long": payload["metrics"]["top_l_long"],
                "roc_auc_long": payload["metrics"]["roc_auc_long"],
                "average_precision_long": payload["metrics"]["average_precision_long"],
                "top_l_5_drop_vs_FP32": drop,
                "emissions_g_per_1000": emissions,
                "emissions_reduction_vs_FP32_percent": (baseline_e - emissions) / baseline_e * 100,
                "throughput_proteins_per_s": payload["inference"]["throughput_proteins_per_s"],
                "throughput_speedup_vs_FP32": payload["inference"]["throughput_proteins_per_s"] / baseline["inference"]["throughput_proteins_per_s"],
                "eligible": eligible,
                "artifact_path": payload["encoder"]["artifact_path"],
                "artifact_sha256": payload["encoder"]["artifact_sha256"],
                "selection_payload": f"results/raw/v4_selection_{variant}.json",
                "selection_payload_sha256": sha256_file(f"results/raw/v4_selection_{variant}.json"),
            })
        eligible = [candidate for candidate in candidates if candidate["eligible"]]
        eligible.sort(
            key=lambda candidate: (
                candidate["top_l_5_long"],
                candidate["roc_auc_long"],
                -candidate["emissions_g_per_1000"],
            ),
            reverse=True,
        )
        status = "candidate_selected_before_holdout_opening" if eligible else "revert_required"
        result = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "selection_rule": "top-L/5 drop <= 0.02 and lower E_inf; rank by top-L/5, ROC-AUC, then lower E_inf",
            "validation_record_count": 256,
            "baseline": {
                "variant": "FP32",
                "metrics": baseline["metrics"],
                "inference": baseline["inference"],
                "selection_payload": "results/raw/v4_selection_FP32.json",
                "selection_payload_sha256": sha256_file("results/raw/v4_selection_FP32.json"),
            },
            "selected": eligible[0] if eligible else None,
            "candidates": candidates,
            "abandoned_variants": [
                {
                    "variant": "INT8-FFN",
                    "reason": "Abandoned after three attempts: two OS OOM kills on the 1836-residue validation protein; third attempt invalidated and stopped because its proposed fix touched frozen shared V3 modules",
                    "attempt_paths": [
                        "results/raw/v4_selection_INT8-FFN_attempt1_oom.json",
                        "results/raw/v4_selection_INT8-FFN_attempt2_oom.json",
                        "results/raw/v4_selection_INT8-FFN_attempt3_invalidated.json",
                    ],
                    "metrics_used_for_selection": False,
                    "eligible_for_selection": False,
                },
                {
                    "variant": "FP16-WEIGHTS",
                    "reason": "Three attempts failed; final attempt predicted successfully but was killed during artifact serialization",
                    "attempt_paths": [
                        "results/raw/v4_prepare_FP16-WEIGHTS_oom_attempt1.json",
                        "results/raw/v4_prepare_FP16-WEIGHTS_oom_attempt2.json",
                        "results/raw/v4_prepare_FP16-WEIGHTS_oom_attempt3.json",
                    ],
                    "last_prediction_max_abs_difference": 7.569789886474609e-06,
                    "eligible_for_selection": False,
                },
            ],
            "execution_incidents": [
                "A short holdout acquisition accidentally overlapped the first INT8-FFN attempt; it was terminated, both attempts were marked unquantified, and no overlapping measurement is used for E_inf",
                "Shared V3 files contact_head.py and model_v3.py were restored; no V1/V2/V3 code, logs, checkpoints or metrics are changed by V4",
            ],
            "fresh_holdout_prediction_metrics_computed": False,
            "historical_V3_tests_used_for_selection": False,
            "protocol_sha256": sha256_file("PROTOCOL_V4.md"),
            "quantization_script_sha256": sha256_file("quantization_v4.py"),
        }
    result["carbon"] = measurement.summary()
    save_json(args.output, result)
    print(json.dumps(result, indent=2), flush=True)
    if not eligible:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
