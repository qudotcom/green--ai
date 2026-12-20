import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from carbon_utils import carbon_roi_metrics, save_json


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def category_for(path, payload):
    if payload.get("category"):
        return payload["category"]
    if payload.get("inference_count") is not None:
        return "inference_benchmark"
    if payload.get("identity_definition"):
        return "identity_audit"
    if payload.get("status") == "candidate_selected_before_holdout_opening":
        return "candidate_selection"
    if payload.get("outputs") is not None:
        return "metrics"
    if payload.get("epochs") is not None and payload.get("experiment"):
        return "training"
    if payload.get("mode") in {"sample", "teacher", "predict"}:
        return "feature_extraction"
    return "other"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="experiments_v3_log.json")
    args = parser.parse_args()
    path = Path(args.log)
    log = load_json(path)
    initial_sources = {entry["source"] for entry in log.get("initialization_checks", [])}
    measurements = []
    fingerprints = set()
    paths = sorted(Path("results/raw").glob("v3_*.json")) + sorted(Path("results").glob("v3_*.json"))
    for source in paths:
        source_string = str(source)
        if source_string in initial_sources or source_string == args.log:
            continue
        try:
            payload = load_json(source)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        carbon = payload.get("carbon")
        if not isinstance(carbon, dict) or not isinstance(carbon.get("emissions_g"), (int, float)):
            continue
        fingerprint = (
            carbon.get("project_name"),
            carbon.get("emissions_g"),
            carbon.get("duration_s"),
        )
        if fingerprint in fingerprints:
            continue
        fingerprints.add(fingerprint)
        measurements.append({
            "source": source_string,
            "category": category_for(source, payload),
            "status": payload.get("status"),
            "emissions_g": float(carbon["emissions_g"]),
            "carbon": carbon,
        })
    measurements.sort(key=lambda entry: entry["source"])
    initialization = sum(entry["emissions_g"] for entry in log.get("initialization_checks", []))
    development = sum(entry["emissions_g"] for entry in measurements)
    log["development_measurements"] = measurements
    log["v3_dev_emissions_g"] = initialization + development
    log["cumulative_dev_emissions_g"] = log["prior_v1_v2_dev_emissions_g"] + log["v3_dev_emissions_g"]
    log["carbon_accounting"] = {
        "e_dev_includes": "All persisted measured acquisition, extraction, training, selection, evaluation, inference-benchmark, identity-audit and figure-generation costs",
        "e_inf": "Normalized separately from each 12x3 sequential complete-inference benchmark",
        "convention": "Conservative repository convention: benchmark carbon is included in E_dev and also normalized as E_inf; the two are not independent physical totals to add",
        "lower_bound": True,
    }
    unquantified = set(log.get("unquantified_costs", []))
    unquantified.update({
        "Post-refactor contact-head equivalence and short syntax/utility checks without a persisted tracker",
        "Administrative log updates and Git operations without a persisted tracker",
    })
    log["unquantified_costs"] = sorted(unquantified)
    report_path = Path("results/v3_final_report.json")
    if report_path.exists():
        report = load_json(report_path)
        final = dict(report["final_selection"])
        final["e_dev_v3_g"] = log["v3_dev_emissions_g"]
        final["e_dev_cumulative_g"] = log["cumulative_dev_emissions_g"]
        final["roi_v3"] = carbon_roi_metrics(
            log["v3_dev_emissions_g"],
            final["e_inf_g_per_1000"],
            final["e_inf_base_g_per_1000"],
        )
        final["roi_cumulative"] = carbon_roi_metrics(
            log["cumulative_dev_emissions_g"],
            final["e_inf_g_per_1000"],
            final["e_inf_base_g_per_1000"],
        )
        final["report_generation_e_dev_g"] = sum(
            entry["emissions_g"]
            for entry in measurements
            if entry["category"] == "report_generation"
        )
        log["final_selection"] = final
    if measurements and not log.get("final_selection"):
        log["status"] = "development_in_progress"
    selection_path = Path("results/v3_selection.json")
    if selection_path.exists():
        selection = load_json(selection_path)
        log["candidate_selection"] = selection
        selection_commit = subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", str(selection_path)],
            text=True,
        ).strip()
        if selection_commit:
            log["candidate_selection_commit"] = selection_commit
        log["status"] = "candidate_selected_holdout_sealed"
    final_metric_paths = sorted(Path("results/raw").glob("v3_final_metrics_*.json"))
    final_payloads = [load_json(path) for path in final_metric_paths]
    test_opened = any(payload.get("status") == "success" and payload.get("split") == "test" for payload in final_payloads)
    casp_opened = any(payload.get("status") == "success" and payload.get("split") == "casp16" for payload in final_payloads)
    log["holdout"]["prediction_metrics_computed"] = test_opened or casp_opened
    log["holdout"]["test_prediction_metrics_computed"] = test_opened
    log["holdout"]["casp16_prediction_metrics_computed"] = casp_opened
    if test_opened or casp_opened:
        log["status"] = "final_evaluation_in_progress"
    if log.get("final_selection"):
        log["status"] = "completed"
    log["updated_at"] = datetime.now(timezone.utc).isoformat()
    save_json(path, log)
    print(json.dumps({
        "initialization_g": initialization,
        "new_measurements": len(measurements),
        "development_g": development,
        "v3_dev_emissions_g": log["v3_dev_emissions_g"],
        "cumulative_dev_emissions_g": log["cumulative_dev_emissions_g"],
        "status": log["status"],
        "holdout": log["holdout"],
    }, indent=2))


if __name__ == "__main__":
    main()
