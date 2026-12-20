import argparse
import json
import math
from pathlib import Path

from carbon_utils import save_json, sha256_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="experiments_v2_log.json")
    parser.add_argument("--output", default="results/v2_audit.json")
    args = parser.parse_args()
    log = json.loads(Path(args.log).read_text(encoding="utf-8"))
    checks = []

    def check(name, condition, details=None):
        checks.append({"name": name, "passed": bool(condition), "details": details})

    def close(name, actual, expected):
        check(name, math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15), {"actual": actual, "expected": expected})

    final = log["final_selection"]
    evaluations = log["final_evaluations"]
    heavy = evaluations["v1_heavy_650M"]
    best8 = evaluations["v1_best_8M"]
    candidate = evaluations["v2_pairCNN_150M"]
    preparation = log["holdout_v2_preparation"]
    initialization = sum(item["emissions_g"] for item in log["initialization_checks"])
    iterations = sum(item["v2_dev_increment_g"] for item in log["iterations"])
    close("pre_holdout_carbon_sum", initialization + iterations, log["iterations"][-1]["v2_dev_cumulative_g"])
    preparation_sum = sum(item["carbon"]["emissions_g"] for item in [preparation["acquisition"], preparation["failed_preparation"], preparation["successful_preparation"]])
    close("holdout_preparation_carbon_sum", preparation_sum, preparation["emissions_increment_g"])
    evaluation_sum = sum(item["evaluation_total"]["emissions_g"] for item in evaluations.values())
    close("final_evaluation_carbon_sum", evaluation_sum, final["holdout_evaluation_e_dev_increment_g"])
    example_sum = sum(item["emissions_g"] for item in log["example_generation"]["carbon"].values())
    close("example_carbon_sum", example_sum, log["example_generation"]["total_emissions_g"])
    report_sum = sum(item["carbon"]["emissions_g"] for item in log["report_generation"]["attempts"])
    close("report_carbon_sum", report_sum, log["report_generation"]["total_emissions_g"])
    expected_v2 = initialization + iterations + preparation_sum + evaluation_sum + example_sum + report_sum
    close("v2_dev_carbon_sum", expected_v2, log["v2_dev_emissions_g"])
    expected_total = log["prior_v1_dev_emissions_g"] + expected_v2
    close("cumulative_dev_carbon_sum", expected_total, log["cumulative_dev_emissions_g"])
    close("final_selection_dev_carbon", expected_total, final["e_dev_final_g"])
    v1_log = json.loads(Path("experiments_log.json").read_text(encoding="utf-8"))
    close("frozen_v1_carbon_reference", v1_log["cumulative_dev_emissions_g"], log["prior_v1_dev_emissions_g"])
    for name, value in [("initialization", initialization), ("iterations", iterations), ("preparation", preparation_sum), ("evaluation", evaluation_sum), ("example", example_sum), ("report", report_sum), ("V2 total", expected_v2), ("cumulative total", expected_total)]:
        check(f"carbon_nonnegative_finite_{name}", math.isfinite(value) and value >= 0.0, value)

    for label, baseline_key, roi_key in [("primary", "e_inf_base_g_per_1000", None), ("fresh", "holdout_e_inf_base_g_per_1000", "fresh_holdout_roi")]:
        baseline = final[baseline_key]
        delta = baseline - final["e_inf_g_per_1000"]
        break_even = expected_total / delta * 1000.0
        roi = ((1000.0 * delta) - expected_total) / expected_total * 100.0
        target = final if roi_key is None else final[roi_key]
        close(f"{label}_delta_e_inf", delta, target["delta_e_inf_g_per_1000"])
        close(f"{label}_break_even", break_even, target["break_even_inferences"])
        close(f"{label}_carbon_roi_1m", roi, target["carbon_roi_1m_percent"])

    candidate_metrics = candidate["metrics"]
    heavy_metrics = heavy["metrics"]
    best8_metrics = best8["metrics"]
    primary_checks = [
        candidate_metrics["top_l_5_long"] >= heavy_metrics["top_l_5_long"] - 0.02,
        candidate_metrics["top_l_long"] >= best8_metrics["top_l_long"],
        candidate_metrics["roc_auc_long"] >= best8_metrics["roc_auc_long"],
    ]
    check("primary_criterion_recomputed", all(primary_checks) and final["primary_criterion_passed"], primary_checks)
    extended_checks = [candidate_metrics["top_l_5_long"] >= heavy_metrics["top_l_5_long"], candidate_metrics["roc_auc_long"] >= heavy_metrics["roc_auc_long"]]
    check("extended_criterion_recomputed", any(extended_checks) and final["extended_criterion_passed"], extended_checks)
    metric_names = ["top_l_5_long", "top_l_long", "roc_auc_long", "average_precision_long", "macro_f1", "weighted_f1", "accuracy"]
    check("all_seven_metrics_exceed_fresh_650M", all(candidate_metrics[name] > heavy_metrics[name] for name in metric_names))
    close("throughput_speedup", candidate["inference"]["throughput_proteins_per_s"] / heavy["inference"]["throughput_proteins_per_s"], final["throughput_speedup_vs_fresh_650M"])

    manifest = json.loads(Path("eval_v2.lock.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        check(f"lock_hash_{name}", sha256_file(name) == expected, {"actual": sha256_file(name), "expected": expected})
    eval_lock = Path("eval.py.sha256").read_text(encoding="utf-8").split()[0]
    check("eval_py_separate_lock", sha256_file("eval.py") == eval_lock)
    model_paths = {
        "v1_heavy_650M": "artifacts/heavy_650M.pt",
        "v1_best_8M": "artifacts/best_model.pt",
        "v2_pairCNN_150M": "artifacts/best_model_v2.pt",
    }
    for name, path in model_paths.items():
        digest = sha256_file(path)
        check(f"model_hash_{name}", evaluations[name]["head_sha256"] == digest, digest)
    check("selected_model_hash", final["model_sha256"] == sha256_file(final["model_path"]))
    check("selected_model_byte_identical_to_iter0", Path("artifacts/best_model_v2.pt").read_bytes() == Path("artifacts/v2_iter0_150M.pt").read_bytes())
    check("no_post_holdout_model_changes_flag", final["model_changes_after_holdout_opening"] is False and log["selected_for_holdout_v2"]["holdout_opened"] is True)

    dataset = preparation["dataset"]
    check("holdout_proteins_npz_hash", sha256_file("data/holdout_v2/proteins.npz") == dataset["proteins_sha256"])
    check("holdout_proteins_json_hash", sha256_file("data/holdout_v2/proteins.json") == dataset["proteins_json_sha256"])
    check("holdout_splits_hash", sha256_file("data/holdout_v2/splits.json") == dataset["splits_sha256"])
    splits = json.loads(Path("data/holdout_v2/splits.json").read_text(encoding="utf-8"))
    proteins = json.loads(Path("data/holdout_v2/proteins.json").read_text(encoding="utf-8"))
    identifiers = [record["id"] for record in proteins["records"]]
    check("holdout_96_unique_proteins", len(identifiers) == len(set(identifiers)) == 96)
    check("holdout_split_ids_match", set(identifiers) == set(splits["splits"]["test"]["ids"]))
    check("holdout_identities_strictly_below_threshold", splits["reference_max_identity"] < 0.3 and splits["internal_max_identity"] < 0.3 and all(record["reference_max_identity"] < 0.3 for record in proteins["records"]))
    for name, evaluation in evaluations.items():
        check(f"evaluation_dataset_{name}", evaluation["dataset"]["proteins_sha256"] == dataset["proteins_sha256"] and evaluation["dataset"]["splits_sha256"] == dataset["splits_sha256"] and evaluation["metrics"]["protein_count"] == 96)
        inference = evaluation["inference"]
        check(f"evaluation_benchmark_12x3_{name}", inference["benchmark_proteins"] == 12 and inference["repeats"] == 3 and inference["inference_count"] == 36)

    report = log["report_generation"]
    check("report_script_hash", report["report_script_sha256"] == sha256_file("report_v2.py"))
    check("example_hash", report["example_sha256"] == sha256_file("results/v2_example_predictions.npz"))
    for figure_name, prefix in [("performance", "results/v2_protein_carbon_roi"), ("contact_map", "results/v2_contact_map")]:
        figure = report["figures"][figure_name]
        check(f"{figure_name}_png_hash", figure["png_sha256"] == sha256_file(prefix + ".png"))
        check(f"{figure_name}_svg_hash", figure["svg_sha256"] == sha256_file(prefix + ".svg"))
        check(f"{figure_name}_deterministic", figure["deterministic_duplicate_check"] is True)

    failures = [item for item in checks if not item["passed"]]
    result = {
        "status": "passed" if not failures else "failed",
        "check_count": len(checks),
        "failure_count": len(failures),
        "computed": {
            "v2_dev_emissions_g": expected_v2,
            "cumulative_dev_emissions_g": expected_total,
            "primary_break_even_inferences": final["break_even_inferences"],
            "primary_carbon_roi_1m_percent": final["carbon_roi_1m_percent"],
            "fresh_break_even_inferences": final["fresh_holdout_roi"]["break_even_inferences"],
            "fresh_carbon_roi_1m_percent": final["fresh_holdout_roi"]["carbon_roi_1m_percent"],
        },
        "checks": checks,
    }
    save_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != "checks"}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
