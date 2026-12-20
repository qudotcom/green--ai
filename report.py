import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "green-ai-protein"

import matplotlib.pyplot as plt
import numpy as np

from data import pair_indices


def optional(value, digits=4):
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def scientific(value):
    if value is None:
        return "n/a"
    return f"{value:.6e}"


def integer(value):
    if value is None:
        return "n/a"
    return f"{value:,.0f}".replace(",", " ")


def save_figure(figure, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180, bbox_inches="tight", pad_inches=0.15)
    svg_path = destination.with_suffix(".svg")
    figure.savefig(svg_path, bbox_inches="tight", pad_inches=0.15, metadata={"Date": None})
    lines = svg_path.read_text(encoding="utf-8").splitlines()
    svg_path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(figure)


def model_parameters(entry):
    return int(entry["encoder"]["parameter_count"]) + int(entry["head_parameter_count"])


def write_dashboard(log, destination):
    final = log["final_selection"]
    heavy = log["baseline_heavy"]
    lines = [
        "# ESM-2 / distogrammes PDB — tableau de bord",
        "",
        f"Dataset : **{log['dataset']['total_proteins']} protéines réelles** ({log['dataset']['development_proteins']} développement + {log['dataset']['holdout_proteins']} holdout). Identité maximale développement inter-splits : **{log['dataset']['development_cross_split_max_identity']:.6f}** ; holdout contre développement : **{log['dataset']['holdout_reference_max_identity']:.6f}**.",
        "",
        "## Validation — sélection des modèles",
        "",
        "| Modèle | Paramètres encodeur + tête | Top-L/5 long | Top-L long | ROC-AUC long | AP long | Macro F1 | E_inf / 1k (gCO2eq) | E_dev cumulé (g) | Break-even | ROI 1M |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    heavy_validation = heavy["validation_evaluation"]["metrics"]
    lines.append(
        f"| 650M | {model_parameters(heavy)} | {optional(heavy_validation['top_l_5_long'])} | {optional(heavy_validation['top_l_long'])} | {optional(heavy_validation['roc_auc_long'])} | {optional(heavy_validation['average_precision_long'])} | {optional(heavy_validation['macro_f1'])} | {scientific(heavy['e_inf_g_per_1000'])} | {scientific(heavy['e_dev_cumulative_g'])} | n/a | n/a |"
    )
    labels = {0: "35M", 1: "8M", 2: "8M distillé"}
    for entry in log["iterations"]:
        metrics = entry["metrics"]
        lines.append(
            f"| {labels[entry['iteration']]} | {model_parameters(entry)} | {optional(metrics['top_l_5_long'])} | {optional(metrics['top_l_long'])} | {optional(metrics['roc_auc_long'])} | {optional(metrics['average_precision_long'])} | {optional(metrics['macro_f1'])} | {scientific(entry['e_inf_g_per_1000'])} | {scientific(entry['e_dev_cumulative_g'])} | {integer(entry['break_even_inferences'])} | {optional(entry['carbon_roi_1m_percent'], 2)} % |"
        )
    lines.extend([
        "",
        "## Holdout confirmatoire — modèles figés",
        "",
        "| Modèle | Top-L/5 long | Top-L long | ROC-AUC long | AP long | Macro F1 | Weighted F1 | Accuracy | E_inf / 1k (gCO2eq) | Protéines/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, metrics, inference in [
        ("650M", final["baseline_metrics"], final["baseline_throughput_proteins_per_s"]),
        ("8M distillé", final["metrics"], final["throughput_proteins_per_s"]),
    ]:
        e_inf = final["e_inf_base_g_per_1000"] if name == "650M" else final["e_inf_g_per_1000"]
        lines.append(
            f"| {name} | {optional(metrics['top_l_5_long'])} | {optional(metrics['top_l_long'])} | {optional(metrics['roc_auc_long'])} | {optional(metrics['average_precision_long'])} | {optional(metrics['macro_f1'])} | {optional(metrics['weighted_f1'])} | {optional(metrics['accuracy'])} | {scientific(e_inf)} | {optional(inference, 3)} |"
        )
    lines.extend([
        "",
        "## Sélection finale et Carbon ROI",
        "",
        f"- **Paramètres :** {integer(final['total_parameter_count'])} contre {integer(final['baseline_total_parameter_count'])} : **−{optional(final['parameter_reduction_percent'], 3)} %**.",
        f"- **Top-L/5 long-range :** {optional(final['top_l_5_long_ratio_vs_baseline'] * 100, 2)} % de la baseline ; top-L long-range : {optional(final['top_l_long_ratio_vs_baseline'] * 100, 2)} %. La parité n’est pas atteinte.",
        f"- **E_inf :** **−{optional(final['e_inf_reduction_percent'], 3)} %** ; débit **{optional(final['throughput_speedup'], 2)}×** supérieur.",
        f"- **E_dev final :** {scientific(final['e_dev_final_g'])} gCO2eq, evaluations holdout incluses.",
        f"- **Break-even :** **{integer(final['break_even_inferences'])} protéines**.",
        f"- **Carbon ROI à 1M :** **{optional(final['carbon_roi_1m_percent'], 2)} %**, selon les estimations CodeCarbon et la normalisation documentée.",
        "",
        "Le 8M distillé obtient une accuracy plus élevée que le 650M sur ce holdout, mais un macro-F1 et une ROC-AUC inférieurs. Tous ces résultats sont conservés pour éviter une lecture sélective.",
        "",
        "Limites : protéines de 64–128 résidus, un seul holdout de 48 protéines, pas d’AlphaFold/ESMFold complet, estimation CPU-load/TDP sans RAPL, E_inf normalisé depuis un sous-ensemble 12×3. La première acquisition RCSB interrompue est non quantifiée : E_dev est une borne inférieure.",
        "",
    ])
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    Path(destination).write_text("\n".join(lines), encoding="utf-8")


def write_csv(log, destination):
    rows = []
    heavy = log["baseline_heavy"]
    rows.append(("650M", "validation", -1, heavy, heavy["validation_evaluation"]["metrics"], heavy["e_inf_g_per_1000"], heavy["e_dev_cumulative_g"], None, None))
    for entry in log["iterations"]:
        rows.append((f"iter{entry['iteration']}_{entry['model_key']}", "validation", entry["iteration"], entry, entry["metrics"], entry["e_inf_g_per_1000"], entry["e_dev_cumulative_g"], entry["break_even_inferences"], entry["carbon_roi_1m_percent"]))
    final = log["final_selection"]
    rows.append(("650M", "holdout", -1, heavy, final["baseline_metrics"], final["e_inf_base_g_per_1000"], None, None, None))
    rows.append(("8M_distilled_final", "holdout", 2, log["iterations"][2], final["metrics"], final["e_inf_g_per_1000"], final["e_dev_final_g"], final["break_even_inferences"], final["carbon_roi_1m_percent"]))
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    with Path(destination).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["model", "split", "iteration", "encoder_parameters", "head_parameters", "top_l_5_long", "top_l_long", "roc_auc_long", "average_precision_long", "macro_f1", "weighted_f1", "accuracy", "e_inf_g_per_1000", "e_dev_cumulative_g", "break_even_inferences", "carbon_roi_1m_percent"])
        for name, split, iteration, entry, metrics, e_inf, e_dev, break_even, roi in rows:
            writer.writerow([name, split, iteration, entry["encoder"]["parameter_count"], entry["head_parameter_count"], metrics["top_l_5_long"], metrics["top_l_long"], metrics["roc_auc_long"], metrics["average_precision_long"], metrics["macro_f1"], metrics["weighted_f1"], metrics["accuracy"], e_inf, e_dev, break_even, roi])


def write_performance_plot(log, destination):
    heavy = log["baseline_heavy"]
    entries = log["iterations"]
    final = log["final_selection"]
    figure = plt.figure(figsize=(14, 13))
    grid = figure.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 1.15], hspace=0.38)
    validation_axis = figure.add_subplot(grid[0])
    names = ["650M", "35M", "8M", "8M distillé"]
    validation_metrics = [heavy["validation_evaluation"]["metrics"]] + [entry["metrics"] for entry in entries]
    positions = np.arange(len(names))
    width = 0.36
    top_l_5 = [metrics["top_l_5_long"] for metrics in validation_metrics]
    top_l = [metrics["top_l_long"] for metrics in validation_metrics]
    validation_axis.bar(positions - width / 2, top_l_5, width, label="Top-L/5 long", color="#147d73")
    validation_axis.bar(positions + width / 2, top_l, width, label="Top-L long", color="#325ca8")
    validation_axis.set_xticks(positions, names)
    validation_axis.set_ylim(0.0, max(top_l_5) * 1.25)
    validation_axis.set_ylabel("Precision")
    validation_axis.set_title("Validation — qualité structurale par taille d’encodeur")
    validation_axis.grid(axis="y", alpha=0.25)
    validation_axis.legend()
    for index, value in enumerate(top_l_5):
        validation_axis.text(index - width / 2, value + 0.008, f"{value:.3f}", ha="center", fontsize=9)
    holdout_axis = figure.add_subplot(grid[1])
    metric_names = ["top_l_5_long", "top_l_long", "roc_auc_long", "average_precision_long", "macro_f1"]
    labels = ["Top-L/5\nlong", "Top-L\nlong", "ROC-AUC\nlong", "AP\nlong", "Macro\nF1"]
    positions = np.arange(len(metric_names))
    heavy_values = [final["baseline_metrics"][key] for key in metric_names]
    best_values = [final["metrics"][key] for key in metric_names]
    holdout_axis.bar(positions - width / 2, heavy_values, width, label="650M", color="#b04a3a")
    holdout_axis.bar(positions + width / 2, best_values, width, label="8M distillé", color="#147d73")
    holdout_axis.set_xticks(positions, labels)
    holdout_axis.set_ylim(0.0, 1.0)
    holdout_axis.set_ylabel("Score")
    holdout_axis.set_title("Holdout indépendant — résultats complets, pas seulement les métriques favorables")
    holdout_axis.grid(axis="y", alpha=0.25)
    holdout_axis.legend()
    carbon_axis = figure.add_subplot(grid[2])
    roi_axis = carbon_axis.twinx()
    x_positions = np.arange(4)
    labels = ["iter 0\n35M", "iter 1\n8M", "iter 2\n8M dist.", "holdout\n8M dist."]
    e_inf_values = [entries[0]["e_inf_g_per_1000"], entries[1]["e_inf_g_per_1000"], entries[2]["e_inf_g_per_1000"], final["e_inf_g_per_1000"]]
    roi_values = [entries[0]["carbon_roi_1m_percent"], entries[1]["carbon_roi_1m_percent"], entries[2]["carbon_roi_1m_percent"], final["carbon_roi_1m_percent"]]
    carbon_axis.plot(x_positions, e_inf_values, marker="o", linewidth=2.5, color="#325ca8", label="E_inf / 1k (échelle log)")
    carbon_axis.set_yscale("log")
    carbon_axis.set_ylabel("E_inf (gCO2eq / 1 000 protéines)", color="#325ca8")
    carbon_axis.axhline(final["e_inf_base_g_per_1000"], linestyle="--", color="#b04a3a", label="E_inf baseline 650M holdout")
    carbon_axis.set_xticks(x_positions, labels)
    carbon_axis.grid(alpha=0.25)
    roi_axis.plot(x_positions, roi_values, marker="s", linewidth=2.5, color="#d47a00", label="Carbon ROI à 1M")
    roi_axis.set_yscale("symlog", linthresh=1.0)
    roi_axis.set_ylabel("Carbon ROI (%)", color="#d47a00")
    roi_axis.axhline(0.0, color="#555555", linewidth=0.8, label="_nolegend_")
    roi_axis.margins(y=0.35)
    for x_value, roi in zip(x_positions, roi_values):
        roi_axis.annotate(f"{roi:,.0f} %", (x_value, roi), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9, color="#8a5300")
    lines = [line for line in carbon_axis.get_lines() + roi_axis.get_lines() if not line.get_label().startswith("_")]
    carbon_axis.legend(lines, [line.get_label() for line in lines], loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9)
    carbon_axis.set_title("Coût carbone : E_inf (bleu, log) et Carbon ROI (orange, symlog)")
    figure.suptitle("ESM-2 / distogrammes PDB — précision et carbone", fontsize=16, y=0.995)
    save_figure(figure, destination)


def example_top_l_precision(scores, labels, length):
    first, second = pair_indices(length, 24)
    count = min(len(first), max(1, int(length * 0.2)))
    ordered = np.argsort(-scores[first, second], kind="mergesort")[:count]
    return float(np.mean(labels[first[ordered], second[ordered]] < 3))


def write_contact_map(log, example_path, destination):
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
    axes[2].set_title(f"8M distillé — top-L/5 long = {example_top_l_precision(best_scores, labels, length):.3f}")
    figure.colorbar(image, ax=axes[1:].tolist(), fraction=0.025, pad=0.02, label="Probabilité de contact")
    for axis in axes:
        axis.set_xlabel("Résidu j")
        axis.set_ylabel("Résidu i")
    figure.suptitle(f"Holdout {record_id} — {length} résidus — exemple médian supérieur")
    figure.subplots_adjust(top=0.82, wspace=0.25)
    save_figure(figure, destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="experiments_log.json")
    parser.add_argument("--example", default="results/example_predictions.npz")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    log = json.loads(Path(args.log).read_text(encoding="utf-8"))
    if not log.get("final_selection") or not log["selected_for_holdout"]["holdout_opened"]:
        raise ValueError("Refusing to report before the frozen holdout evaluation")
    output_dir = Path(args.output_dir)
    write_dashboard(log, output_dir / "dashboard.md")
    write_csv(log, output_dir / "metrics.csv")
    write_performance_plot(log, output_dir / "protein_carbon_roi.png")
    write_contact_map(log, args.example, output_dir / "contact_map_example.png")
    print(output_dir / "protein_carbon_roi.png")
    print(output_dir / "contact_map_example.png")


if __name__ == "__main__":
    main()
