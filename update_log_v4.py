import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from carbon_utils import carbon_roi_metrics, save_json, sha256_file


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def carbon_payload(payload):
    if isinstance(payload.get("total_carbon"), dict):
        return payload["total_carbon"]
    if isinstance(payload.get("carbon"), dict):
        return payload["carbon"]
    return None


def category_for(path, payload):
    if payload.get("category"):
        return payload["category"]
    if path.name.startswith("acquisition_page_"):
        return "holdout_acquisition"
    if path.name == "manifest.json" and "holdout_v4" in str(path):
        return "holdout_preparation"
    if payload.get("status") == "candidate_selected_before_holdout_opening":
        return "candidate_selection"
    if payload.get("stage") == "final":
        return "final_evaluation"
    if payload.get("metrics") is not None and payload.get("inference") is not None:
        return "selection_evaluation"
    if payload.get("variant") is not None:
        return "quantization_preparation"
    return "other"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="experiments_v4_log.json")
    args = parser.parse_args()
    path = Path(args.log)
    log = load_json(path)
    if sha256_file(log["protocol"]) != log["protocol_sha256"]:
        raise RuntimeError("V4 protocol hash changed after pre-registration")
    paths = sorted(Path("results/raw").glob("v4_*.json"))
    paths += sorted(Path("results").glob("v4_*.json"))
    paths += [
        source
        for source in sorted(Path("results/raw").glob("acquisition_page_*.json"))
        if int(source.stem.rsplit("_", 1)[-1]) >= 1200
    ]
    manifest = Path("data/holdout_v4/manifest.json")
    if manifest.exists():
        paths.append(manifest)
    measurements = []
    unquantified = []
    fingerprints = set()
    for source in paths:
        try:
            payload = load_json(source)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        carbon = carbon_payload(payload)
        if carbon is None or not isinstance(carbon.get("emissions_g"), (int, float)):
            if payload.get("status") == "failed":
                unquantified.append({
                    "source": str(source),
                    "error": payload.get("error"),
                    "reason": "No finalized emissions tracker",
                })
            continue
        fingerprint = (carbon.get("project_name") or str(source), carbon.get("emissions_g"), carbon.get("duration_s"))
        if fingerprint in fingerprints:
            continue
        fingerprints.add(fingerprint)
        measurements.append({
            "source": str(source),
            "category": category_for(source, payload),
            "status": payload.get("status"),
            "emissions_g": float(carbon["emissions_g"]),
            "carbon": carbon,
        })
    measurements.sort(key=lambda entry: entry["source"])
    initialization = sum(entry["emissions_g"] for entry in log.get("initialization_checks", []))
    development = sum(entry["emissions_g"] for entry in measurements)
    log["development_measurements"] = measurements
    log["unquantified_measurements"] = unquantified
    log["v4_dev_emissions_g"] = initialization + development
    log["cumulative_dev_emissions_g"] = log["prior_v1_v2_v3_dev_emissions_g"] + log["v4_dev_emissions_g"]
    log["carbon_accounting"] = {
        "e_dev_includes": "All finalized measured V4 acquisition, preparation, selection, evaluation, holdout and report costs",
        "e_inf": "Normalized separately from sequential 12x3 complete-inference benchmarks",
        "convention": "Benchmarks are included in E_dev and normalized as E_inf; they are not independent physical totals to add",
        "lower_bound": True,
    }
    selection_path = Path("results/v4_selection.json")
    if selection_path.exists():
        log["candidate_selection"] = load_json(selection_path)
        commit = subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", str(selection_path)],
            text=True,
        ).strip()
        if commit:
            log["candidate_selection_commit"] = commit
        log["status"] = "candidate_selected_holdout_sealed" if manifest.exists() else "candidate_selected_awaiting_holdout"
    elif measurements:
        log["status"] = "development_in_progress"
    final_paths = sorted(Path("results/raw").glob("v4_final_*.json"))
    final_payloads = [load_json(source) for source in final_paths]
    if any(payload.get("status") == "success" for payload in final_payloads):
        log["status"] = "final_evaluation_in_progress"
        log["holdout"]["prediction_metrics_computed"] = True
    if manifest.exists():
        manifest_payload = load_json(manifest)
        log["holdout"].update({
            "status": manifest_payload["status"],
            "manifest_sha256": sha256_file(manifest),
            "row_count": manifest_payload["row_count"],
            "reference_max_identity": manifest_payload["reference_max_identity"],
            "internal_max_identity": manifest_payload["internal_max_identity"],
        })
    report_path = Path("results/v4_final_report.json")
    if report_path.exists():
        log["final_selection"] = load_json(report_path)["final_selection"]
        log["current_carbon_roi"] = {
            "e_dev_v4_g": log["v4_dev_emissions_g"],
            "e_dev_cumulative_g": log["cumulative_dev_emissions_g"],
            "roi_v4": carbon_roi_metrics(
                log["v4_dev_emissions_g"],
                log["final_selection"]["e_inf_g_per_1000"],
                log["final_selection"]["e_inf_base_g_per_1000"],
            ),
            "roi_cumulative": carbon_roi_metrics(
                log["cumulative_dev_emissions_g"],
                log["final_selection"]["e_inf_g_per_1000"],
                log["final_selection"]["e_inf_base_g_per_1000"],
            ),
        }
        log["status"] = "completed"
    log["updated_at"] = datetime.now(timezone.utc).isoformat()
    save_json(path, log)
    print(json.dumps({
        "measurements": len(measurements),
        "unquantified": len(unquantified),
        "v4_dev_emissions_g": log["v4_dev_emissions_g"],
        "cumulative_dev_emissions_g": log["cumulative_dev_emissions_g"],
        "status": log["status"],
    }, indent=2))


if __name__ == "__main__":
    main()
