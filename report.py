import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "green-ai"

import matplotlib.pyplot as plt


def optional(value, digits=6):
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def scientific(value):
    if value is None:
        return "n/a"
    return f"{value:.6e}"


def integer_optional(value):
    if value is None:
        return "n/a"
    return f"{value:,.0f}".replace(",", " ")


def load_log(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_dashboard(log, destination):
    heavy = log.get("baseline_heavy")
    lines = [
        "# Tableau de bord Green AI",
        "",
        "Mesures CodeCarbon hors ligne, intensité France. `E_dev` inclut les entraînements et évaluations réalisés, y compris les hypothèses revertées. `E_inf` est normalisé pour 1 000 inférences.",
        "",
        "| Itération | Décision | SNR (dB) | Gain SNR (dB) | Paramètres | E_dev cumulé (gCO2eq) | E_inf / 1k (gCO2eq) | ΔE / 1k (gCO2eq) | Break-even (inférences) | Carbon ROI à 1M |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if heavy:
        lines.append(
            f"| Baseline lourde | RÉFÉRENCE | {optional(heavy['evaluation']['metrics']['snr_db'], 3)} | {optional(heavy['evaluation']['metrics']['snr_improvement_db'], 3)} | {heavy['training']['model']['parameter_count']} | n/a | {scientific(heavy['evaluation']['inference']['emissions_g_per_1000'])} | 0 | n/a | n/a |"
        )
    for entry in log["iterations"]:
        lines.append(
            f"| {entry['iteration']} | {entry['decision']} | {optional(entry['metrics']['snr_db'], 3)} | {optional(entry['metrics']['snr_improvement_db'], 3)} | {entry['parameter_count']} | {scientific(entry['e_dev_cumulative_g'])} | {scientific(entry['e_inf_g_per_1000'])} | {scientific(entry['delta_e_inf_g_per_1000'])} | {integer_optional(entry['break_even_inferences'])} | {optional(entry['carbon_roi_1m_percent'], 2)} % |"
        )
    final = log.get("final_selection")
    if final:
        lines.extend([
            "",
            "## Sélection finale — tous les coûts R&D imputés",
            "",
            f"- **Modèle :** itération {final['iteration']}, `{final['model_path']}`, {final['parameter_count']} paramètres.",
            f"- **SNR :** {optional(final['metrics']['snr_db'], 3)} dB ; gain : {optional(final['metrics']['snr_improvement_db'], 3)} dB.",
            f"- **E_dev final :** {scientific(final['e_dev_final_g'])} gCO2eq.",
            f"- **E_inf :** {scientific(final['e_inf_g_per_1000'])} ± {scientific(final.get('e_inf_std_g_per_1000'))} gCO2eq/1k (moyenne ± écart-type échantillon de trois évaluations à 1 000 répétitions).",
            f"- **Break-even final :** {integer_optional(final['break_even_inferences'])} inférences.",
            f"- **Carbon ROI final à 1M :** {optional(final['carbon_roi_1m_percent'], 2)} %. Une valeur négative signifie que les économies à 1M ne remboursent pas encore toute la R&D mesurée.",
            "",
        ])
    lines.extend([
        "",
        f"**Source d’énergie :** {log.get('power_source', 'non documentée')}. Les valeurs sont des estimations CodeCarbon en l’absence de RAPL, pas une mesure directe au wattmètre.",
        "",
        "Le ROI est calculé à 1 million d’inférences avec `((1000 × ΔE_inf) − E_dev) / E_dev × 100`. Il reste `n/a` si le modèle frugal ne réduit pas les émissions unitaires ou si le dénominateur est nul.",
        "",
    ])
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    Path(destination).write_text("\n".join(lines), encoding="utf-8")


def write_csv(log, destination):
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    with Path(destination).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow([
            "iteration",
            "decision",
            "snr_db",
            "snr_improvement_db",
            "parameter_count",
            "e_dev_cumulative_g",
            "e_inf_g_per_1000",
            "e_inf_std_g_per_1000",
            "delta_e_inf_g_per_1000",
            "break_even_inferences",
            "carbon_roi_1m_percent",
        ])
        for entry in log["iterations"]:
            writer.writerow([
                entry["iteration"],
                entry["decision"],
                entry["metrics"]["snr_db"],
                entry["metrics"]["snr_improvement_db"],
                entry["parameter_count"],
                entry["e_dev_cumulative_g"],
                entry["e_inf_g_per_1000"],
                entry.get("e_inf_std_g_per_1000"),
                entry["delta_e_inf_g_per_1000"],
                entry["break_even_inferences"],
                entry["carbon_roi_1m_percent"],
            ])


def write_plot(log, destination):
    entries = log["iterations"]
    if not entries:
        raise ValueError("No iterations to plot")
    iterations = [entry["iteration"] for entry in entries]
    snr = [entry["metrics"]["snr_db"] for entry in entries]
    roi = [entry["carbon_roi_1m_percent"] for entry in entries]
    figure, (performance_axis, carbon_axis) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    performance_axis.plot(iterations, snr, marker="o", linewidth=2, color="#147d73", label="Modèle frugal retenu ou testé")
    heavy = log.get("baseline_heavy")
    if heavy:
        heavy_snr = heavy["evaluation"]["metrics"]["snr_db"]
        performance_axis.axhline(heavy_snr, linestyle="--", color="#b04a3a", label=f"Baseline lourde ({heavy_snr:.2f} dB)")
    noisy_snr = entries[0]["metrics"].get("noisy_snr_db")
    if noisy_snr is not None:
        performance_axis.axhline(noisy_snr, linestyle=":", color="#666666", label=f"Audio bruité ({noisy_snr:.2f} dB)")
    performance_axis.set_ylabel("SNR de sortie (dB)")
    performance_axis.set_title("Performance audio vs évolution du Carbon ROI")
    performance_axis.grid(alpha=0.25)
    performance_axis.legend(loc="best")
    valid_roi = [(x, y) for x, y in zip(iterations, roi) if y is not None]
    if valid_roi:
        carbon_axis.plot([point[0] for point in valid_roi], [point[1] for point in valid_roi], marker="o", linewidth=2, color="#325ca8", label="Carbon ROI à 1M inférences")
    carbon_axis.axhline(0.0, linewidth=1, color="#333333")
    carbon_axis.set_ylabel("Carbon ROI (%)")
    carbon_axis.set_xlabel("Itération")
    carbon_axis.grid(alpha=0.25)
    for entry in entries:
        value = entry["carbon_roi_1m_percent"]
        if value is not None:
            carbon_axis.annotate(f"{value:.1f} %", (entry["iteration"], value), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    carbon_axis.set_xticks(iterations)
    carbon_axis.margins(y=0.28)
    carbon_axis.legend(loc="best")
    figure.tight_layout()
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    svg_path = Path(destination).with_suffix(".svg")
    figure.savefig(svg_path, bbox_inches="tight", metadata={"Date": None})
    svg_lines = svg_path.read_text(encoding="utf-8").splitlines()
    svg_path.write_text("\n".join(line.rstrip() for line in svg_lines) + "\n", encoding="utf-8")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="experiments_log.json")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    log = load_log(args.log)
    output_dir = Path(args.output_dir)
    write_dashboard(log, output_dir / "dashboard.md")
    write_csv(log, output_dir / "carbon_roi.csv")
    write_plot(log, output_dir / "carbon_roi.png")
    print(output_dir / "carbon_roi.png")


if __name__ == "__main__":
    main()
