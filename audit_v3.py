import argparse
import json
import math
from pathlib import Path
import subprocess

from carbon_utils import carbon_roi_metrics, save_json, sha256_file
from model_v3 import load_logistic_checkpoint
from report_v3 import MODEL_KEYS, candidate_output, evaluation_path, inference_path


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="experiments_v3_log.json")
    parser.add_argument("--report", default="results/v3_final_report.json")
    parser.add_argument("--output", default="results/v3_audit.json")
    args = parser.parse_args()
    log = load_json(args.log)
    report = load_json(args.report)
    selection = load_json("results/v3_selection.json")
    final = log["final_selection"]
    checks = []

    def check(name, condition, details=None):
        checks.append({"name": name, "passed": bool(condition), "details": details})

    def close(name, actual, expected):
        if actual is None or expected is None:
            valid = actual is None and expected is None
        else:
            valid = math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15)
        check(name, valid, {"actual": actual, "expected": expected})

    check("protocol_frozen_hash", sha256_file("PROTOCOL_V3.md") == log["protocol_sha256"] == final["protocol_sha256"])
    eval_lock = Path("eval.py.sha256").read_text(encoding="utf-8").split()[0]
    check("v1_eval_lock", sha256_file("eval.py") == eval_lock)
    v2_lock = load_json("eval_v2.lock.json")
    for name, expected in v2_lock["files"].items():
        check(f"v2_lock_{name}", sha256_file(name) == expected)
    initialization = sum(entry["emissions_g"] for entry in log["initialization_checks"])
    development = sum(entry["emissions_g"] for entry in log["development_measurements"])
    close("v3_carbon_sum", initialization + development, log["v3_dev_emissions_g"])
    close("cumulative_carbon_sum", log["prior_v1_v2_dev_emissions_g"] + log["v3_dev_emissions_g"], log["cumulative_dev_emissions_g"])
    fingerprints = set()
    for entry in log["development_measurements"]:
        carbon = entry["carbon"]
        fingerprint = (carbon.get("project_name"), carbon.get("emissions_g"), carbon.get("duration_s"))
        check(f"carbon_dedup_{entry['source']}", fingerprint not in fingerprints)
        fingerprints.add(fingerprint)
        check(f"carbon_finite_{entry['source']}", math.isfinite(entry["emissions_g"]) and entry["emissions_g"] >= 0.0)
        check(f"carbon_source_{entry['source']}", Path(entry["source"]).exists())
    check("carbon_lower_bound_declared", log["carbon_accounting"]["lower_bound"] is True and len(log["unquantified_costs"]) > 0)

    check("selection_holdout_flags_false", selection["test_prediction_metrics_computed"] is False and selection["casp16_prediction_metrics_computed"] is False)
    check("selection_256", selection["validation_record_count"] == 256)
    check("selection_12_candidates", len(selection["candidates"]) == 12)
    expected = sorted(
        selection["candidates"],
        key=lambda row: (
            row["top_l_5_long"] is not None,
            row["top_l_5_long"] if row["top_l_5_long"] is not None else -math.inf,
            row["roc_auc_long"] if row["roc_auc_long"] is not None else -math.inf,
        ),
        reverse=True,
    )[0]
    check("selection_ranking_recomputed", expected["checkpoint_sha256"] == selection["selected"]["checkpoint_sha256"])
    for row in selection["candidates"]:
        checkpoint = load_logistic_checkpoint(row["checkpoint"])
        metadata = checkpoint["metadata"]
        check(f"checkpoint_hash_{row['experiment']}_{row['epoch']}", sha256_file(row["checkpoint"]) == row["checkpoint_sha256"])
        check(f"checkpoint_optimizer_{row['experiment']}_{row['epoch']}", metadata["optimizer"] == "AdamW" and metadata["learning_rate"] == 0.01 and metadata["weight_decay"] == 1e-4 and metadata["batch_size"] == 1024 and metadata["max_epochs"] == 20 and metadata["gradient_clip"] == 5.0 and metadata["seed"] == 42)
        expected_records = 4096 if row["experiment"] == "supervised_150M" else 12041
        check(f"checkpoint_train_scope_{row['experiment']}_{row['epoch']}", metadata["train_record_count"] == expected_records)
        check(f"checkpoint_standardization_{row['experiment']}_{row['epoch']}", bool((checkpoint["scale"] > 0).all()) and bool(np_isfinite(checkpoint["mean"])) and bool(np_isfinite(checkpoint["scale"])))
        if row["experiment"] == "distill_35M_from_650M":
            check(f"checkpoint_teacher_{row['epoch']}", metadata["teacher"]["model_key"] == "esm2_650M" and metadata["teacher"]["train_limit"] == 1024 and metadata["teacher"]["temperature"] == 2.0)

    extraction_expectations = {
        "results/raw/v3_extract_sample_8M_train.json": 12041,
        "results/raw/v3_extract_sample_35M_train.json": 12041,
        "results/raw/v3_extract_sample_150M_train.json": 4096,
        "results/raw/v3_extract_teacher_650M_train.json": 1024,
    }
    for path, expected_count in extraction_expectations.items():
        payload = load_json(path)
        check(f"extraction_success_{path}", payload["status"] == "success")
        check(f"extraction_count_{path}", payload["records_processed"] + payload["records_skipped"] == expected_count)

    selection_commit = log.get("candidate_selection_commit")
    check("selection_commit_recorded", bool(selection_commit))
    if selection_commit:
        ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", selection_commit, "HEAD"]).returncode == 0
        check("selection_commit_ancestor", ancestor)
        actual_commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", "results/v3_selection.json"], text=True).strip()
        check("selection_file_commit_unchanged", actual_commit == selection_commit)
        model_path = selection["selected"]["checkpoint"]
        changes = subprocess.check_output(["git", "log", "--format=%H", f"{selection_commit}..HEAD", "--", model_path], text=True).strip()
        check("selected_checkpoint_unchanged_after_selection", not changes, changes)
    check("selected_hash_consistent", selection["selected"]["checkpoint_sha256"] == final["model_sha256"] == sha256_file(final["model_path"]))
    check("no_post_holdout_model_changes", final["model_changes_after_holdout_opening"] is False)

    manifest = load_json("data/casp16_holdout/manifest.json")
    check("casp_manifest_hash", sha256_file("data/casp16_holdout/manifest.json") == log["holdout"]["manifest_sha256"])
    check("casp_proteins_hash", sha256_file("data/casp16_holdout/proteins.json") == log["holdout"]["proteins_sha256"])
    check("casp_manifest_counts", manifest["row_count"] == 35 and manifest["unique_sequence_count"] == 22 and manifest["target_count"] == 16)
    for name, expected in manifest["native_sha256"].items():
        check(f"native_pdb_hash_{name}", sha256_file(Path("data/casp16_holdout/native") / name) == expected)
    identity = load_json("results/v3_casp16_identity_audit.json")
    check("identity_counts", identity["train_sequence_count"] == 12041 and identity["casp16_row_count"] == 35 and identity["unique_sequence_count"] == 22 and identity["target_count"] == 16)
    check("identity_hashes", identity["train_sha256"] == sha256_file(identity["train_path"]) and identity["casp16_sha256"] == sha256_file(identity["casp16_path"]))
    check("identity_subgroup_counts", identity["target_subgroup_below_0_30_count"] == sum(entry["below_0_30"] for entry in identity["target_audits"]) and identity["row_subgroup_below_0_30_count"] == sum(entry["below_0_30"] for entry in identity["row_audits"]))

    evaluations = {}
    for split, expected_count in (("test", 256), ("casp16", 35)):
        reference_ids = None
        for model_key in MODEL_KEYS:
            path = evaluation_path(split, model_key, "direct")
            payload = load_json(path)
            evaluations[(split, model_key)] = payload
            check(f"final_metrics_success_{split}_{model_key}", payload["status"] == "success" and payload["stage"] == "final")
            check(f"final_metrics_count_{split}_{model_key}", payload["record_count"] == expected_count)
            if reference_ids is None:
                reference_ids = payload["record_ids"]
            check(f"final_metrics_same_ids_{split}_{model_key}", payload["record_ids"] == reference_ids)
            check(f"final_source_hash_{split}_{model_key}", report["source_sha256"][str(path)] == sha256_file(path))
            if split == "casp16":
                for output in payload["outputs"].values():
                    check(f"casp_primary_aggregation_{model_key}_{output['primary_aggregation']}", output["primary_aggregation"] == "macro_per_unique_native_target" and output["primary_summary"]["protein_count"] == 16 and output["primary_summary"]["row_count"] == 35)
    selected_model = selection["selected"]["model_key"]
    selected_output = candidate_output(selection)
    for split in ("test", "valid"):
        path = evaluation_path(split, selected_model, "candidate_full")
        payload = load_json(path)
        check(f"full_{split}_count", payload["record_count"] == 1505 and payload["stage"] == "final")
        check(f"full_{split}_output", selected_output in payload["outputs"])
        check(f"full_{split}_hash", report["source_sha256"][str(path)] == sha256_file(path))

    benchmark_ids = None
    for model_key in MODEL_KEYS:
        for candidate in (False, True):
            if candidate and model_key != selected_model:
                continue
            path = inference_path(model_key, candidate)
            payload = load_json(path)
            check(f"inference_success_{model_key}_{candidate}", payload["status"] == "success" and payload["inference_count"] == 36 and len(payload["records"]) == 12 and len(payload["repeats"]) == 3)
            ids = [record["id"] for record in payload["records"]]
            if benchmark_ids is None:
                benchmark_ids = ids
            check(f"inference_same_proteins_{model_key}_{candidate}", ids == benchmark_ids)
            close(f"inference_emissions_formula_{model_key}_{candidate}", payload["carbon"]["emissions_g"] / 36 * 1000, payload["emissions_g_per_1000"])
            close(f"inference_throughput_formula_{model_key}_{candidate}", 36 / payload["duration_s"], payload["throughput_proteins_per_s"])
            check(f"inference_source_hash_{model_key}_{candidate}", report["source_sha256"][str(path)] == sha256_file(path))

    direct_candidate = next(row for row in report["direct_test_rows"] if row["model_key"] == selected_model and row["output"] == selected_output)
    direct_baseline = next(row for row in report["direct_test_rows"] if row["model_key"] == "esm2_650M" and row["output"] == "official")
    casp_candidate = next(row for row in report["casp16_rows"] if row["model_key"] == selected_model and row["output"] == selected_output)
    casp_baseline = next(row for row in report["casp16_rows"] if row["model_key"] == "esm2_650M" and row["output"] == "official")
    direct_difference = direct_candidate["metrics"]["top_l_5_long"] - direct_baseline["metrics"]["top_l_5_long"]
    casp_difference = casp_candidate["metrics"]["top_l_5_long"] - casp_baseline["metrics"]["top_l_5_long"]
    close("direct_difference_recomputed", direct_difference, final["primary_criterion_checks"]["direct_difference"])
    close("casp_difference_recomputed", casp_difference, final["primary_criterion_checks"]["casp16_difference"])
    primary = direct_difference >= -0.02 and casp_difference >= -0.02 and direct_candidate["e_inf_g_per_1000"] < direct_baseline["e_inf_g_per_1000"]
    extended = direct_difference >= 0.0 or casp_difference >= 0.0
    check("primary_criterion_recomputed", primary == final["primary_criterion_passed"])
    check("extended_criterion_recomputed", extended == final["extended_criterion_passed"])
    check("decision_recomputed", final["decision"] == ("KEEP" if primary else "REVERT"))
    close("candidate_e_inf", direct_candidate["e_inf_g_per_1000"], final["e_inf_g_per_1000"])
    close("baseline_e_inf", direct_baseline["e_inf_g_per_1000"], final["e_inf_base_g_per_1000"])
    for key, dev_key in (("roi_v3", "e_dev_v3_g"), ("roi_cumulative", "e_dev_cumulative_g")):
        expected_roi = carbon_roi_metrics(final[dev_key], final["e_inf_g_per_1000"], final["e_inf_base_g_per_1000"])
        for metric in ("delta_e_inf_g_per_1000", "break_even_inferences", "carbon_roi_1m_percent"):
            close(f"{key}_{metric}", final[key][metric], expected_roi[metric])
    close("throughput_speedup", final["throughput_proteins_per_s"] / final["baseline_throughput_proteins_per_s"], final["throughput_speedup_vs_650M"])

    generation = load_json("results/raw/v3_report_generation.json")
    check("report_generation_success", generation["status"] == "success")
    check("report_script_hash", generation["report_script_sha256"] == sha256_file("report_v3.py"))
    for path, expected in generation["output_sha256"].items():
        check(f"report_output_hash_{path}", sha256_file(path) == expected)
    for figure in generation["figure_sha256"].values():
        for suffix in ("png", "svg"):
            item = figure[suffix]
            check(f"figure_deterministic_{item['path']}", item["deterministic_duplicate_check"] is True and sha256_file(item["path"]) == item["sha256"])
    tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
    forbidden = [path for path in tracked if path.startswith(("data/raw/", "data/cache_v3/", "results/raw/", "embeddings/"))]
    check("no_raw_caches_tracked", not forbidden, forbidden)
    secret_patterns = [path for path in tracked if path.endswith((".env", ".pem", ".key")) or "secret" in path.lower()]
    check("no_secret_files_tracked", not secret_patterns, secret_patterns)

    failures = [entry for entry in checks if not entry["passed"]]
    result = {
        "status": "passed" if not failures else "failed",
        "check_count": len(checks),
        "failure_count": len(failures),
        "computed": {
            "v3_dev_emissions_g": initialization + development,
            "cumulative_dev_emissions_g": log["cumulative_dev_emissions_g"],
            "primary_criterion_passed": primary,
            "extended_criterion_passed": extended,
            "decision": final["decision"],
            "roi_v3": final["roi_v3"],
        },
        "checks": checks,
    }
    save_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != "checks"}, indent=2))
    if failures:
        print(json.dumps(failures, indent=2))
        raise SystemExit(1)


def np_isfinite(values):
    import numpy as np
    return bool(np.isfinite(values).all())


if __name__ == "__main__":
    main()
