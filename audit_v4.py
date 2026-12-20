import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from carbon_utils import CarbonMeasurement, carbon_roi_metrics, save_json, sha256_file
from eval_v3 import METRIC_KEYS, summarize_metrics


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="experiments_v4_log.json")
    parser.add_argument("--report", default="results/v4_final_report.json")
    parser.add_argument("--output", default="results/v4_audit.json")
    args = parser.parse_args()
    measurement = CarbonMeasurement("v4_audit")
    try:
        with measurement:
            log = load_json(args.log)
            log_hash = sha256_file(args.log)
            report = load_json(args.report)
            selection = load_json("results/v4_selection.json")
            final = report["final_selection"]
            checks = []

            def check(name, condition, details=None):
                checks.append({"name": name, "passed": bool(condition), "details": details})

            def close(name, actual, expected):
                if actual is None or expected is None:
                    valid = actual is None and expected is None
                else:
                    valid = math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15)
                check(name, valid, {"actual": actual, "expected": expected})

            def git_success(arguments):
                return subprocess.run(["git", *arguments], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0

            check("protocol_frozen_hash", sha256_file("PROTOCOL_V4.md") == log["protocol_sha256"] == final["protocol_sha256"])
            eval_lock = Path("eval.py.sha256").read_text(encoding="utf-8").split()[0]
            check("v1_eval_lock", sha256_file("eval.py") == eval_lock)
            v2_lock = load_json("eval_v2.lock.json")
            for name, expected in v2_lock["files"].items():
                check(f"v2_lock_{name}", sha256_file(name) == expected)
            frozen = [
                "eval.py", "model.py", "train.py", "eval_v2.py", "model_v2.py", "train_v2.py",
                "eval_v3.py", "model_v3.py", "train_v3.py", "contact_head.py",
                "experiments_log.json", "experiments_v2_log.json", "experiments_v3_log.json",
                "results/v3_final_report.json", "results/v3_selection.json",
            ]
            for name in frozen:
                check(f"frozen_worktree_{name}", git_success(["diff", "--quiet", "HEAD", "--", name]))
                check(f"frozen_index_{name}", git_success(["diff", "--cached", "--quiet", "HEAD", "--", name]))

            initialization = sum(entry["emissions_g"] for entry in log.get("initialization_checks", []))
            development = sum(entry["emissions_g"] for entry in log["development_measurements"])
            close("v4_carbon_sum", initialization + development, log["v4_dev_emissions_g"])
            close("cumulative_carbon_sum", log["prior_v1_v2_v3_dev_emissions_g"] + log["v4_dev_emissions_g"], log["cumulative_dev_emissions_g"])
            fingerprints = set()
            for entry in log["development_measurements"]:
                carbon = entry["carbon"]
                fingerprint = (carbon.get("project_name") or entry["source"], carbon.get("emissions_g"), carbon.get("duration_s"))
                check(f"carbon_dedup_{entry['source']}", fingerprint not in fingerprints)
                fingerprints.add(fingerprint)
                check(f"carbon_finite_{entry['source']}", math.isfinite(entry["emissions_g"]) and entry["emissions_g"] >= 0.0)
                check(f"carbon_source_{entry['source']}", Path(entry["source"]).exists())
            check("carbon_lower_bound_declared", log["carbon_accounting"]["lower_bound"] is True)
            check("unquantified_incidents_preserved", len(log.get("unquantified_measurements", [])) >= 5)

            check("selection_holdout_flags_false", selection["fresh_holdout_prediction_metrics_computed"] is False and selection["historical_V3_tests_used_for_selection"] is False)
            check("selection_256", selection["validation_record_count"] == 256)
            baseline = selection["baseline"]
            expected_eligible = []
            for row in selection["candidates"]:
                source = load_json(row["selection_payload"])
                check(f"selection_source_hash_{row['variant']}", sha256_file(row["selection_payload"]) == row["selection_payload_sha256"])
                close(f"selection_top_{row['variant']}", source["metrics"]["top_l_5_long"], row["top_l_5_long"])
                close(f"selection_e_inf_{row['variant']}", source["inference"]["emissions_g_per_1000"], row["emissions_g_per_1000"])
                drop = baseline["metrics"]["top_l_5_long"] - row["top_l_5_long"]
                eligible = drop <= 0.02 and row["emissions_g_per_1000"] < baseline["inference"]["emissions_g_per_1000"]
                check(f"selection_eligibility_{row['variant']}", eligible == row["eligible"])
                close(f"selection_drop_{row['variant']}", drop, row["top_l_5_drop_vs_FP32"])
                if eligible:
                    expected_eligible.append(row)
            expected_eligible.sort(key=lambda row: (row["top_l_5_long"], row["roc_auc_long"], -row["emissions_g_per_1000"]), reverse=True)
            check("selection_ranking_recomputed", bool(expected_eligible) and expected_eligible[0]["variant"] == selection["selected"]["variant"])
            check("selection_baseline_hash", sha256_file(baseline["selection_payload"]) == baseline["selection_payload_sha256"])
            abandoned = {row["variant"] for row in selection["abandoned_variants"]}
            check("abandoned_variants_complete", abandoned == {"INT8-FFN", "FP16-WEIGHTS"})
            for row in selection["abandoned_variants"]:
                for path in row["attempt_paths"]:
                    check(f"abandoned_attempt_exists_{path}", Path(path).exists())

            selection_commit = log.get("candidate_selection_commit")
            check("selection_commit_recorded", bool(selection_commit))
            selected_variant = selection["selected"]["variant"]
            final_paths = {
                "FP32": Path("results/raw/v4_final_FP32.json"),
                selected_variant: Path(f"results/raw/v4_final_{selected_variant}.json"),
            }
            final_payloads = {name: load_json(path) for name, path in final_paths.items()}
            holdout_commit = final_payloads[selected_variant]["dataset"]["manifest_commit"]
            check("selection_commit_ancestor_of_holdout", git_success(["merge-base", "--is-ancestor", selection_commit, holdout_commit]))
            check("holdout_commit_ancestor_of_HEAD", git_success(["merge-base", "--is-ancestor", holdout_commit, "HEAD"]))
            actual_selection_commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", "results/v4_selection.json"], text=True).strip()
            actual_holdout_commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", "data/holdout_v4/manifest.json"], text=True).strip()
            check("selection_file_commit_unchanged", actual_selection_commit == selection_commit)
            check("holdout_file_commit_unchanged", actual_holdout_commit == holdout_commit)

            manifest = load_json("data/holdout_v4/manifest.json")
            check("holdout_manifest_sealed", manifest["status"] == "sealed_before_prediction_metrics" and manifest["prediction_metrics_computed"] is False)
            for addendum in manifest.get("addenda", []):
                check(f"holdout_addendum_{addendum['path']}", sha256_file(addendum["path"]) == addendum["sha256"])
            check("holdout_manifest_hash", sha256_file("data/holdout_v4/manifest.json") == log["holdout"]["manifest_sha256"] == final_payloads[selected_variant]["dataset"]["manifest_sha256"])
            check("holdout_counts", manifest["row_count"] == 256 and manifest["reference_count"] == 15470)
            check("holdout_identity_thresholds", manifest["reference_max_identity"] < 0.30 and manifest["internal_max_identity"] < 0.30)
            check("holdout_lengths", manifest["length_stats"]["count"] == 256 and manifest["length_stats"]["min"] >= 64 and manifest["length_stats"]["max"] <= 512)
            for name, key in (("proteins_npz_sha256", "proteins.npz"), ("proteins_json_sha256", "proteins.json"), ("splits_json_sha256", "splits.json")):
                check(f"holdout_hash_{key}", sha256_file(Path("data/holdout_v4") / key) == manifest[name])
            valid_records_path = Path(manifest["valid_records_path"])
            check("holdout_valid_records_hash", sha256_file(valid_records_path) == manifest["valid_records_sha256"])
            audit_path = Path(manifest["candidate_audit_path"])
            identity = load_json(audit_path)
            check("holdout_audit_hash", sha256_file(audit_path) == manifest["candidate_audit_sha256"])
            check("holdout_audit_counts", identity["candidate_count"] == identity["reviewed_count"] == len(identity["audits"]) and identity["selected_count"] == 256)
            accepted = [row for row in identity["audits"] if row["accepted"]]
            check("holdout_accepted_count", len(accepted) == 256)
            check("holdout_accepted_eligible", all(row["eligible"] and row["reference_max_identity"] < 0.30 and row["internal_max_identity_at_review"] < 0.30 for row in accepted))
            close("holdout_reference_max_recomputed", max(row["reference_max_identity"] for row in accepted), manifest["reference_max_identity"])
            with np.load("data/holdout_v4/proteins.npz", allow_pickle=False) as archive:
                internal = archive["internal_identity"].astype(np.float64)
                internal_max = float(np.max(internal - np.eye(len(internal))))
                check("holdout_internal_npz_count", len(internal) == 256)
            check(
                "holdout_internal_max_recomputed",
                math.isclose(internal_max, manifest["internal_max_identity"], rel_tol=1e-6, abs_tol=1e-7),
                {"actual": internal_max, "expected": manifest["internal_max_identity"]},
            )
            proteins = load_json("data/holdout_v4/proteins.json")["records"]
            check("holdout_protein_json_count", len(proteins) == 256)
            for record in proteins:
                source = Path(record["source_file"])
                expected_suffix = ".pdb" if record["source_format"] == "PDB" else ".cif"
                check(
                    f"holdout_source_{record['pdb_id']}",
                    source.suffix == expected_suffix and source.exists() and sha256_file(source) == record["source_sha256"],
                )

            reference_ids = None
            reference_dataset = None
            benchmark_records = None
            for name, payload in final_payloads.items():
                check(f"final_success_{name}", payload["status"] == "success" and payload["stage"] == "final" and payload["record_count"] == 256)
                if reference_ids is None:
                    reference_ids = payload["record_ids"]
                    reference_dataset = payload["dataset"]
                    benchmark_records = payload["inference"]["records"]
                check(f"final_same_ids_{name}", payload["record_ids"] == reference_ids)
                check(f"final_same_dataset_{name}", payload["dataset"] == reference_dataset)
                check(f"final_same_benchmark_{name}", payload["inference"]["records"] == benchmark_records)
                check(f"final_selection_commit_{name}", payload["selection"]["commit"] == selection_commit)
                check(f"final_holdout_commit_{name}", payload["dataset"]["manifest_commit"] == holdout_commit)
                recomputed = summarize_metrics(payload["per_protein"])
                for key in METRIC_KEYS:
                    close(f"final_metric_{name}_{key}", payload["metrics"][key], recomputed[key])
                    close(f"final_metric_std_{name}_{key}", payload["metrics"][f"{key}_std"], recomputed[f"{key}_std"])
                inference = payload["inference"]
                check(f"final_benchmark_shape_{name}", inference["inference_count"] == 36 and len(inference["records"]) == 12 and len(inference["repeats"]) == 3)
                close(f"final_e_inf_formula_{name}", inference["carbon"]["emissions_g"] / 36 * 1000, inference["emissions_g_per_1000"])
                close(f"final_energy_formula_{name}", inference["carbon"]["energy_kwh"] / 36 * 1000, inference["energy_kwh_per_1000"])
                close(f"final_throughput_formula_{name}", 36 / inference["duration_s"], inference["throughput_proteins_per_s"])
                close(f"final_total_carbon_{name}", payload["evaluation_carbon"]["emissions_g"] + inference["carbon"]["emissions_g"], payload["total_carbon"]["emissions_g"])
                check(f"final_source_hash_{name}", report["source_sha256"][str(final_paths[name])] == sha256_file(final_paths[name]))

            baseline_payload = final_payloads["FP32"]
            candidate_payload = final_payloads[selected_variant]
            difference = candidate_payload["metrics"]["top_l_5_long"] - baseline_payload["metrics"]["top_l_5_long"]
            candidate_e = candidate_payload["inference"]["emissions_g_per_1000"]
            baseline_e = baseline_payload["inference"]["emissions_g_per_1000"]
            accuracy_ok = difference >= -0.02
            energy_ok = candidate_e < baseline_e
            primary = accuracy_ok and energy_ok
            extended = difference >= 0.0 and energy_ok
            close("final_difference_recomputed", difference, final["top_l_5_difference"])
            check("final_primary_recomputed", primary == final["primary_criterion_passed"])
            check("final_extended_recomputed", extended == final["extended_criterion_passed"])
            check("final_decision_recomputed", final["decision"] == ("KEEP" if primary else "REVERT"))
            close("final_candidate_e_inf", candidate_e, final["e_inf_g_per_1000"])
            close("final_baseline_e_inf", baseline_e, final["e_inf_base_g_per_1000"])
            for key, dev_key in (("roi_v4", "e_dev_v4_g"), ("roi_cumulative", "e_dev_cumulative_g")):
                expected_roi = carbon_roi_metrics(final[dev_key], candidate_e, baseline_e)
                for metric in ("delta_e_inf_g_per_1000", "break_even_inferences", "carbon_roi_1m_percent"):
                    close(f"{key}_{metric}", final[key][metric], expected_roi[metric])
            close("final_throughput_speedup", candidate_payload["inference"]["throughput_proteins_per_s"] / baseline_payload["inference"]["throughput_proteins_per_s"], final["throughput_speedup"])

            preparation = load_json(f"results/raw/v4_prepare_{selected_variant}.json")
            artifact = Path(preparation["artifact_path"])
            check("selected_artifact_hash", artifact.exists() and sha256_file(artifact) == preparation["artifact_sha256"] == final["artifact_sha256"] == selection["selected"]["artifact_sha256"])
            check("selected_artifact_bytes", artifact.stat().st_size == preparation["artifact_bytes"] == final["artifact_bytes"])
            for source, expected in report["source_sha256"].items():
                check(f"report_source_hash_{source}", sha256_file(source) == expected)
            generation = load_json("results/raw/v4_report_generation.json")
            check("report_generation_success", generation["status"] == "success")
            check("report_script_hash", generation["report_script_sha256"] == sha256_file("report_v4.py"))
            for path, expected in generation["output_sha256"].items():
                check(f"report_output_hash_{path}", sha256_file(path) == expected)
            for figure in generation["figure_sha256"].values():
                for suffix in ("png", "svg"):
                    item = figure[suffix]
                    check(f"figure_deterministic_{item['path']}", item["deterministic_duplicate_check"] is True and sha256_file(item["path"]) == item["sha256"])
            tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
            forbidden = [path for path in tracked if path.startswith(("data/raw/", "data/cache_v4/", "results/raw/", "embeddings/"))]
            check("no_raw_caches_tracked", not forbidden, forbidden)
            check("selected_artifact_not_tracked", str(artifact) not in tracked)
            secret_patterns = [path for path in tracked if path.endswith((".env", ".pem", ".key")) or "secret" in path.lower()]
            check("no_secret_files_tracked", not secret_patterns, secret_patterns)

            failures = [entry for entry in checks if not entry["passed"]]
            result = {
                "schema_version": 1,
                "category": "audit",
                "status": "passed" if not failures else "failed",
                "check_count": len(checks),
                "failure_count": len(failures),
                "log_sha256_at_audit_start": log_hash,
                "accounting_snapshot": "The final journal update adds this audit's own measured carbon after these checks",
                "computed": {
                    "v4_dev_emissions_g": initialization + development,
                    "cumulative_dev_emissions_g": log["cumulative_dev_emissions_g"],
                    "primary_criterion_passed": primary,
                    "extended_criterion_passed": extended,
                    "decision": final["decision"],
                    "roi_v4": final["roi_v4"],
                },
                "checks": checks,
            }
        result["carbon"] = measurement.summary()
    except Exception as error:
        save_json(args.output, {
            "category": "audit",
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "carbon": measurement.summary() if measurement._summary is not None else None,
        })
        raise
    save_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != "checks"}, indent=2))
    if failures:
        print(json.dumps(failures, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
