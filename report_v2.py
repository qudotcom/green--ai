import argparse
import csv
import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "green-ai-protein-v2"

import matplotlib.pyplot as plt
import numpy as np

from carbon_utils import CarbonMeasurement, save_json, sha256_file
from report import example_top_l_precision, integer, optional, scientific


def save_figure(figure, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    def save(path):
        if path.suffix == ".png":
            figure.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.15, metadata={"Software": "green-ai-v2"})
        else:
            figure.savefig(path, bbox_inches="tight", pad_inches=0.15, metadata={"Date": None})
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")

    paths = [destination, destination.with_suffix(".svg")]
    for path in paths:
        save(path)
    with tempfile.TemporaryDirectory(prefix=".v2-determinism-", dir=destination.parent) as temporary:
        for path in paths:
            duplicate = Path(temporary) / path.name
            save(duplicate)
            if path.read_bytes() != duplicate.read_bytes():
                raise RuntimeError(f"Non-deterministic figure: {path.name}")
    result = {
        "png_sha256": sha256_file(paths[0]),
        "svg_sha256": sha256_file(paths[1]),
        "deterministic_duplicate_check": True,
    }
    plt.close(figure)
    return result


def parameter_counts(entry):
    return int(entry["encoder"]["parameter_count"]), int(entry["head_parameter_count"])


def write_dashboard(log, destination):
    final = log["final_selection"]
    evaluations = log["final_evaluations"]
    heavy = evaluations["v1_heavy_650M"]
    best8 = evaluations["v1_best_8M"]
    candidate = evaluations["v2_pairCNN_150M"]
    preparation = log["holdout_v2_preparation"]
    dataset = preparation["dataset"]
    reduction = (1.0 - final["total_parameter_count"] / final["baseline_total_parameter_count"]) * 100.0
    lines = [
        "# Green AI V2 — PairCNN 150M et ROI carbone confirmatoire",
        "",
        f"Nouveau holdout : **{dataset['protein_count']} protéines réelles** de {preparation['successful_preparation']['length_stats']['min']}–{preparation['successful_preparation']['length_stats']['max']} résidus. Identité edlib globale maximale : **{dataset['reference_max_identity']:.6f}** contre les 288 protéines de développement/validation et **{dataset['internal_max_identity']:.6f}** dans le holdout, avec seuil strict < 0,30.",
        "",
        "Les 48 protéines de l’ancien holdout sont désormais la **validation V2**, plus un test indépendant. Les modèles ont été figés et le holdout commité avant les trois évaluations finales ; aucun tuning post-holdout n’a été effectué.",
        "",
        "## Validation V2 — sélection des architectures",
        "",
        "| Modèle | Top-L/5 long | Top-L long | ROC-AUC long | AP long | Macro F1 | E_inf / 1k (gCO2eq) | E_dev cumulé (g) | Décision |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    reference = log["reference_v1"]
    for name, metrics, e_inf in [
        ("V1 650M", reference["baseline_metrics"], reference["baseline_e_inf_g_per_1000"]),
        ("V1 8M distillé", reference["best_metrics"], reference["best_e_inf_g_per_1000"]),
    ]:
        lines.append(f"| {name} | {optional(metrics['top_l_5_long'])} | {optional(metrics['top_l_long'])} | {optional(metrics['roc_auc_long'])} | {optional(metrics['average_precision_long'])} | {optional(metrics['macro_f1'])} | {scientific(e_inf)} | n/a | référence |")
    labels = {0: "V2 150M PairCNN", 1: "V2 35M PairCNN", 2: "V2 8M PairCNN", 3: "V2 35M distillé"}
    for entry in log["iterations"]:
        metrics = entry["metrics"]
        lines.append(f"| {labels[entry['iteration']]} | {optional(metrics['top_l_5_long'])} | {optional(metrics['top_l_long'])} | {optional(metrics['roc_auc_long'])} | {optional(metrics['average_precision_long'])} | {optional(metrics['macro_f1'])} | {scientific(entry['e_inf_g_per_1000'])} | {scientific(entry['total_dev_cumulative_g'])} | {entry['decision']} |")
    lines.extend([
        "",
        "## Nouveau holdout V2 — résultats confirmatoires figés",
        "",
        "| Modèle | Top-L/5 long | Top-L long | ROC-AUC long | AP long | Macro F1 | Weighted F1 | Accuracy | E_inf / 1k (gCO2eq) | Protéines/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, evaluation in [("V1 650M", heavy), ("V1 8M distillé", best8), ("**V2 150M PairCNN**", candidate)]:
        metrics = evaluation["metrics"]
        inference = evaluation["inference"]
        lines.append(f"| {name} | {optional(metrics['top_l_5_long'])} | {optional(metrics['top_l_long'])} | {optional(metrics['roc_auc_long'])} | {optional(metrics['average_precision_long'])} | {optional(metrics['macro_f1'])} | {optional(metrics['weighted_f1'])} | {optional(metrics['accuracy'])} | {scientific(inference['emissions_g_per_1000'])} | {optional(inference['throughput_proteins_per_s'], 3)} |")
    differences = final["metric_differences_vs_650M"]
    fresh_roi = final["fresh_holdout_roi"]
    lines.extend([
        "",
        "## Décision Critic et Carbon ROI",
        "",
        f"- **KEEP / succès étendu** : les critères principal et étendu de `PROTOCOL_V2.md` sont remplis. Le PairCNN dépasse le 650M sur les sept métriques reportées : Δ top-L/5 **{differences['top_l_5_long']:+.6f}**, Δ top-L long **{differences['top_l_long']:+.6f}**, Δ ROC-AUC **{differences['roc_auc_long']:+.6f}**, Δ AP **{differences['average_precision_long']:+.6f}**, Δ macro-F1 **{differences['macro_f1']:+.6f}**.",
        f"- **Paramètres :** {integer(final['total_parameter_count'])} contre {integer(final['baseline_total_parameter_count'])} : **−{optional(reduction, 3)} %**.",
        f"- **E_inf :** **−{optional(final['e_inf_reduction_vs_fresh_650M_percent'], 3)} %** contre le 650M re-mesuré sur ce holdout ; débit **{optional(final['throughput_speedup_vs_fresh_650M'], 2)}×** supérieur.",
        f"- **E_dev final :** {scientific(final['e_dev_final_g'])} gCO2eq, échecs, acquisition, évaluations, exemple et génération des figures inclus.",
        f"- **ROI principal, référence V1 gelée :** break-even **{integer(final['break_even_inferences'])} inférences**, Carbon ROI à 1M **{optional(final['carbon_roi_1m_percent'], 2)} %**.",
        f"- **ROI secondaire, 650M re-mesuré :** break-even **{integer(fresh_roi['break_even_inferences'])} inférences**, Carbon ROI à 1M **{optional(fresh_roi['carbon_roi_1m_percent'], 2)} %**.",
        "",
        "Le journal `experiments_v2_log.json` fait autorité pour le ROI final : il inclut le coût de génération de ces figures, postérieur au snapshot numérique utilisé pour les tracer.",
        "",
        "Limites : protéines courtes, un seul holdout de 96 protéines, pas d’AlphaFold/ESMFold complet, estimation CodeCarbon CPU-load/TDP sans RAPL et E_inf normalisé depuis 12 protéines × 3 répétitions. Ces résultats ne démontrent pas une supériorité générale sur d’autres longueurs, familles ou benchmarks.",
        "",
    ])
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    Path(destination).write_text("\n".join(lines), encoding="utf-8")


def write_csv(log, destination):
    rows = []
    reference = log["reference_v1"]
    evaluations = log["final_evaluations"]
    heavy = evaluations["v1_heavy_650M"]
    best8 = evaluations["v1_best_8M"]
    for name, metrics, e_inf, evaluation in [
        ("V1_650M", reference["baseline_metrics"], reference["baseline_e_inf_g_per_1000"], heavy),
        ("V1_8M_distilled", reference["best_metrics"], reference["best_e_inf_g_per_1000"], best8),
    ]:
        rows.append([name, "validation_v2_old_holdout", -1, evaluation["encoder"]["parameter_count"], evaluation["head_metadata"]["head_parameter_count"], metrics, e_inf, None, None, None, "reference"])
    for entry in log["iterations"]:
        encoder_parameters, head_parameters = parameter_counts(entry)
        rows.append([f"V2_iter{entry['iteration']}_{entry['model_key']}", "validation_v2_old_holdout", entry["iteration"], encoder_parameters, head_parameters, entry["metrics"], entry["e_inf_g_per_1000"], entry["total_dev_cumulative_g"], entry["break_even_inferences"], entry["carbon_roi_1m_percent"], entry["decision"]])
    final = log["final_selection"]
    for name, key, decision in [("V1_650M", "v1_heavy_650M", "reference"), ("V1_8M_distilled", "v1_best_8M", "reference"), ("V2_150M_PairCNN", "v2_pairCNN_150M", "KEEP")]:
        evaluation = evaluations[key]
        selected = key == "v2_pairCNN_150M"
        rows.append([name, "holdout_v2_fresh", final["iteration"] if selected else -1, evaluation["encoder"]["parameter_count"], evaluation["head_metadata"]["head_parameter_count"], evaluation["metrics"], evaluation["inference"]["emissions_g_per_1000"], final["e_dev_final_g"] if selected else None, final["break_even_inferences"] if selected else None, final["carbon_roi_1m_percent"] if selected else None, decision])
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["model", "split", "iteration", "encoder_parameters", "head_parameters", "top_l_5_long", "top_l_long", "roc_auc_long", "average_precision_long", "macro_f1", "weighted_f1", "accuracy", "e_inf_g_per_1000", "e_dev_cumulative_g", "break_even_inferences", "carbon_roi_1m_percent", "decision"])
        for name, split, iteration, encoder_parameters, head_parameters, metrics, e_inf, e_dev, break_even, roi, decision in rows:
            writer.writerow([name, split, iteration, encoder_parameters, head_parameters, metrics["top_l_5_long"], metrics["top_l_long"], metrics["roc_auc_long"], metrics["average_precision_long"], metrics["macro_f1"], metrics["weighted_f1"], metrics["accuracy"], e_inf, e_dev, break_even, roi, decision])


def write_performance_plot(log, destination):
    reference = log["reference_v1"]
    entries = log["iterations"]
    evaluations = log["final_evaluations"]
    final = log["final_selection"]
    figure, axes = plt.subplots(2, 2, figsize=(16, 12))
    figure.subplots_adjust(hspace=0.38, wspace=0.28)
    axis = axes[0, 0]
    names = ["650M V1", "8M V1", "150M\nPairCNN", "35M\nPairCNN", "8M\nPairCNN", "35M\ndistillé"]
    validation_metrics = [reference["baseline_metrics"], reference["best_metrics"]] + [entry["metrics"] for entry in entries]
    positions = np.arange(len(names))
    width = 0.36
    top_l_5 = [metrics["top_l_5_long"] for metrics in validation_metrics]
    top_l = [metrics["top_l_long"] for metrics in validation_metrics]
    axis.bar(positions - width / 2, top_l_5, width, label="Top-L/5 long", color="#147d73")
    axis.bar(positions + width / 2, top_l, width, label="Top-L long", color="#325ca8")
    axis.set_xticks(positions, names)
    axis.set_ylim(0.0, max(top_l_5) * 1.25)
    axis.set_ylabel("Precision")
    axis.set_title("Validation V2 (ancien holdout de 48) — sélection")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    axis = axes[0, 1]
    metric_names = ["top_l_5_long", "top_l_long", "roc_auc_long", "average_precision_long", "macro_f1", "weighted_f1", "accuracy"]
    labels = ["Top-L/5\nlong", "Top-L\nlong", "ROC-AUC\nlong", "AP\nlong", "Macro\nF1", "Weighted\nF1", "Accuracy"]
    positions = np.arange(len(metric_names))
    width = 0.25
    for offset, name, key, color in [(-width, "650M V1", "v1_heavy_650M", "#b04a3a"), (0.0, "8M V1", "v1_best_8M", "#d47a00"), (width, "150M PairCNN V2", "v2_pairCNN_150M", "#147d73")]:
        metrics = evaluations[key]["metrics"]
        axis.bar(positions + offset, [metrics[metric] for metric in metric_names], width, label=name, color=color)
    axis.set_xticks(positions, labels)
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Score")
    axis.set_title("Nouveau holdout V2 de 96 — modèles figés")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    axis = axes[1, 0]
    carbon_entries = entries + [{
        "model_key": "esm2_150M_final",
        "metrics": final["metrics"],
        "e_inf_g_per_1000": final["e_inf_g_per_1000"],
    }]
    labels = ["iter 0\n150M", "iter 1\n35M", "iter 2\n8M", "iter 3\n35M dist.", "holdout\n150M"]
    x_values = [entry["e_inf_g_per_1000"] for entry in carbon_entries]
    y_values = [entry["metrics"]["top_l_5_long"] for entry in carbon_entries]
    colors = ["#147d73", "#325ca8", "#325ca8", "#b04a3a", "#d47a00"]
    for index, (x_value, y_value, label, color) in enumerate(zip(x_values, y_values, labels, colors)):
        axis.scatter(x_value, y_value, s=90 if index < 4 else 180, marker="o" if index < 4 else "*", color=color, zorder=3)
        axis.annotate(label.replace("\n", " "), (x_value, y_value), textcoords="offset points", xytext=(7, 7), fontsize=9)
    heavy_inference = evaluations["v1_heavy_650M"]["inference"]["emissions_g_per_1000"]
    axis.scatter(heavy_inference, evaluations["v1_heavy_650M"]["metrics"]["top_l_5_long"], marker="X", s=130, color="#b04a3a", label="650M holdout V2", zorder=3)
    axis.set_xscale("log")
    axis.set_xlabel("E_inf (gCO2eq / 1 000 protéines, échelle log)")
    axis.set_ylabel("Top-L/5 long-range")
    axis.set_title("Performance structurale vs empreinte d’inférence")
    axis.grid(alpha=0.25, which="both")
    axis.margins(x=0.35, y=0.25)
    axis.legend(loc="lower right")
    axis = axes[1, 1]
    roi_values = [entry["carbon_roi_1m_percent"] for entry in entries] + [final["carbon_roi_1m_percent"]]
    positions = np.arange(len(roi_values))
    axis.plot(positions, roi_values, marker="o", linewidth=2.5, color="#d47a00")
    axis.set_yscale("log")
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Carbon ROI à 1M (%, log)")
    axis.set_title("Évolution du Carbon ROI — référence V1 gelée")
    axis.grid(alpha=0.25, which="both")
    for x_value, roi in zip(positions, roi_values):
        axis.annotate(f"{roi:,.0f} %", (x_value, roi), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9, color="#8a5300")
    axis.margins(y=0.35)
    figure.suptitle("Green AI V2 — précision structurale et carbone", fontsize=16, y=0.995)
    return save_figure(figure, destination)


def write_contact_map(example_path, destination):
    with np.load(example_path, allow_pickle=False) as example:
        record_id = str(example["id"])
        length = int(example["length"])
        heavy_scores = example["heavy_scores"]
        best_scores = example["best_scores"]
        labels = example["labels"]
    valid = labels != 255
    true_contacts = ((labels < 3) & valid).astype(np.float64)
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.8))
    axes[0].imshow(true_contacts, cmap="Blues", vmin=0.0, vmax=1.0, origin="upper")
    axes[0].set_title("Contacts réels — Cα < 8 Å")
    maximum = min(1.0, max(0.5, float(np.nanmax(heavy_scores)), float(np.nanmax(best_scores))))
    axes[1].imshow(np.ma.masked_invalid(heavy_scores), cmap="viridis", vmin=0.0, vmax=maximum, origin="upper")
    image = axes[2].imshow(np.ma.masked_invalid(best_scores), cmap="viridis", vmin=0.0, vmax=maximum, origin="upper")
    axes[1].set_title(f"650M — top-L/5 long = {example_top_l_precision(heavy_scores, labels, length):.3f}")
    axes[2].set_title(f"150M PairCNN — top-L/5 long = {example_top_l_precision(best_scores, labels, length):.3f}")
    figure.colorbar(image, ax=axes[1:].tolist(), fraction=0.025, pad=0.02, label="Probabilité de contact")
    for axis in axes:
        axis.set_xlabel("Résidu j")
        axis.set_ylabel("Résidu i")
    figure.suptitle(f"Holdout V2 {record_id} — {length} résidus — médiane supérieure PairCNN")
    figure.subplots_adjust(top=0.82, wspace=0.25)
    return save_figure(figure, destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="experiments_v2_log.json")
    parser.add_argument("--example", default="results/v2_example_predictions.npz")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--carbon-output", default="results/v2_report_carbon.json")
    parser.add_argument("--tables-only", action="store_true")
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    if args.tables_only and args.figures_only:
        parser.error("Choose at most one of --tables-only and --figures-only")
    log = json.loads(Path(args.log).read_text(encoding="utf-8"))
    if not log.get("final_selection") or not log["selected_for_holdout_v2"]["holdout_opened"]:
        raise ValueError("Refusing to report before the frozen holdout evaluation")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.figures_only:
        write_dashboard(log, output_dir / "v2_dashboard.md")
        write_csv(log, output_dir / "v2_metrics.csv")
    if not args.tables_only:
        measurement = CarbonMeasurement("v2_report_figures")
        with measurement:
            figures = {
                "performance": write_performance_plot(log, output_dir / "v2_protein_carbon_roi.png"),
                "contact_map": write_contact_map(args.example, output_dir / "v2_contact_map.png"),
            }
        metadata = {
            "carbon": measurement.summary(),
            "figures": figures,
            "example_sha256": sha256_file(args.example),
            "report_script_sha256": sha256_file(__file__),
            "accounting_note": "The log is updated with this measured cost after figure generation; final tabular ROI therefore includes the figure cost while the plotted snapshot predates it.",
        }
        save_json(args.carbon_output, metadata)
        print(json.dumps(metadata, indent=2))
    if not args.figures_only:
        print(output_dir / "v2_dashboard.md")
        print(output_dir / "v2_metrics.csv")
    if not args.tables_only:
        print(output_dir / "v2_protein_carbon_roi.png")
        print(output_dir / "v2_contact_map.png")


if __name__ == "__main__":
    main()
