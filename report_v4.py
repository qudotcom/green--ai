import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from carbon_utils import CarbonMeasurement, carbon_roi_metrics, save_json, sha256_file
from eval_v3 import METRIC_KEYS


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def optional(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def scientific(value):
    return "—" if value is None else f"{value:.6e}"


def integer(value):
    return "—" if value is None else f"{value:,.0f}".replace(",", " ")


def metric_row(payload, label):
    return {
        "variant": payload["variant"],
        "label": label,
        "metrics": {key: payload["metrics"].get(key) for key in METRIC_KEYS},
        "metric_std": {f"{key}_std": payload["metrics"].get(f"{key}_std") for key in METRIC_KEYS},
        "protein_count": payload["record_count"],
        "e_inf_g_per_1000": payload["inference"]["emissions_g_per_1000"],
        "energy_kwh_per_1000": payload["inference"]["energy_kwh_per_1000"],
        "throughput_proteins_per_s": payload["inference"]["throughput_proteins_per_s"],
        "inference_count": payload["inference"]["inference_count"],
        "encoder": payload["encoder"],
        "source": f"results/raw/v4_final_{payload['variant']}.json",
    }


def save_figure_deterministic(fig, prefix):
    metadata = {}
    for suffix in ("png", "svg"):
        path = Path(f"{prefix}.{suffix}")
        path.parent.mkdir(parents=True, exist_ok=True)
        options = {"bbox_inches": "tight", "facecolor": "white", "metadata": {"Date": None}}
        if suffix == "png":
            options["dpi"] = 170
        fig.savefig(path, **options)
        first = path.read_bytes()
        fig.savefig(path, **options)
        second = path.read_bytes()
        if first != second:
            raise RuntimeError(f"Non-deterministic figure: {path}")
        metadata[suffix] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "deterministic_duplicate_check": True,
        }
    plt.close(fig)
    return metadata


def make_figures(report, output_dir):
    plt.rcParams["svg.hashsalt"] = "green-ai-v4"
    final_rows = report["final_rows"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    colors = {"FP32": "#b04a3a"}
    for row in final_rows:
        variant = row["variant"]
        color = colors.get(variant, "#2a9d8f")
        axes[0].scatter(
            row["e_inf_g_per_1000"],
            row["metrics"]["top_l_5_long"],
            s=220 if variant != "FP32" else 90,
            marker="*" if variant != "FP32" else "o",
            color=color,
            edgecolor="black",
            linewidth=0.8,
            zorder=4,
        )
        axes[0].annotate(variant, (row["e_inf_g_per_1000"], row["metrics"]["top_l_5_long"]), xytext=(8, 8), textcoords="offset points")
    axes[0].set_xscale("log")
    axes[0].margins(x=0.35, y=0.30)
    axes[0].set_ylim(0, max(row["metrics"]["top_l_5_long"] for row in final_rows) + 0.10)
    axes[0].set_xlabel("E_inf (gCO2eq / 1 000 inférences, log)")
    axes[0].set_ylabel("Top-L/5 long-range")
    axes[0].set_title("Holdout RCSB inédit — 256 protéines")
    axes[0].grid(True, which="both", alpha=0.25)
    labels = [row["variant"] for row in final_rows]
    values = [row["metrics"]["top_l_5_long"] for row in final_rows]
    bars = axes[1].bar(labels, values, color=[colors.get(v, "#2a9d8f") for v in labels])
    axes[1].set_ylim(0, max(values) + 0.10)
    for bar, value in zip(bars, values):
        axes[1].annotate(f"{value:.4f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
    axes[1].set_ylabel("Top-L/5 long-range")
    axes[1].set_title(f"Δ candidat − FP32 = {report['final_selection']['top_l_5_difference']:+.4f}")
    axes[1].grid(True, axis="y", alpha=0.25)
    final = report["final_selection"]
    roi_values = [final["roi_v4"]["carbon_roi_1m_percent"], final["roi_cumulative"]["carbon_roi_1m_percent"]]
    bars = axes[2].bar(["V4", "Cumul V1–V4\n(secondaire)"], [value if value is not None else 0 for value in roi_values], color=["#2a9d8f", "#457b9d"])
    for bar, value in zip(bars, roi_values):
        text = "non défini" if value is None else f"{value:,.0f} %".replace(",", " ")
        axes[2].annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)
    axes[2].set_title(f"Carbon ROI à 1M\nBreak-even V4 : {integer(final['roi_v4']['break_even_inferences'])} inférences")
    axes[2].set_ylabel("ROI (%)")
    axes[2].grid(True, axis="y", alpha=0.25)
    fig.suptitle(f"Green AI V4 — ESM-2 650M {final['variant']} — {final['decision']}", fontsize=15, fontweight="bold")
    fig.tight_layout()
    performance = save_figure_deterministic(fig, Path(output_dir) / "v4_performance_carbon_roi")

    selection = report["selection"]
    rows = [{"variant": "FP32", **selection["baseline"]}, *selection["candidates"]]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    offsets = {"FP32": (7, 7), "INT8-ALL": (8, 12), "INT8-ALL-PC": (-128, -22)}
    for row in rows:
        variant = row["variant"]
        selected = selection.get("selected") and variant == selection["selected"]["variant"]
        axes[0].scatter(
            row["inference"]["emissions_g_per_1000"] if variant == "FP32" else row["emissions_g_per_1000"],
            row["metrics"]["top_l_5_long"] if variant == "FP32" else row["top_l_5_long"],
            s=240 if selected else 85,
            marker="*" if selected else "o",
            color="#e9c46a" if selected else ("#b04a3a" if variant == "FP32" else "#457b9d"),
            edgecolor="black",
            linewidth=0.8,
            zorder=4 if selected else 3,
        )
        x = row["inference"]["emissions_g_per_1000"] if variant == "FP32" else row["emissions_g_per_1000"]
        y = row["metrics"]["top_l_5_long"] if variant == "FP32" else row["top_l_5_long"]
        axes[0].annotate(variant, (x, y), xytext=offsets.get(variant, (7, 7)), textcoords="offset points", fontsize=9)
    axes[0].set_xscale("log")
    axes[0].margins(x=0.35, y=0.25)
    validation_tops = [
        row["metrics"]["top_l_5_long"] if row["variant"] == "FP32" else row["top_l_5_long"]
        for row in rows
    ]
    axes[0].set_ylim(0, max(validation_tops) + 0.10)
    axes[0].set_xlabel("E_inf validation (gCO2eq / 1k, log)")
    axes[0].set_ylabel("Top-L/5 long-range")
    axes[0].set_title("Sélection sur 256 validations uniquement")
    axes[0].grid(True, which="both", alpha=0.25)
    candidates = selection["candidates"]
    labels = [row["variant"] for row in candidates]
    reductions = [row["emissions_reduction_vs_FP32_percent"] for row in candidates]
    bars = axes[1].bar(labels, reductions, color=["#2a9d8f" if row["eligible"] else "#b04a3a" for row in candidates])
    for bar, value in zip(bars, reductions):
        axes[1].annotate(f"−{value:.1f} %", (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
    axes[1].set_ylabel("Réduction E_inf vs FP32 (%)")
    axes[1].set_title("Coût mesuré, benchmark séquentiel 12 × 3")
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    validation = save_figure_deterministic(fig, Path(output_dir) / "v4_validation_selection")
    return {"performance_carbon_roi": performance, "validation_selection": validation}


def write_csvs(report, final_payloads, output_dir):
    summary_path = Path(output_dir) / "v4_metrics.csv"
    fields = ["scope", "variant", *METRIC_KEYS, "e_inf_g_per_1000", "energy_kwh_per_1000", "throughput_proteins_per_s", "eligible"]
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in report["final_rows"]:
            writer.writerow({
                "scope": "final_rcsb_holdout_256",
                "variant": row["variant"],
                **row["metrics"],
                "e_inf_g_per_1000": row["e_inf_g_per_1000"],
                "energy_kwh_per_1000": row["energy_kwh_per_1000"],
                "throughput_proteins_per_s": row["throughput_proteins_per_s"],
                "eligible": None,
            })
        baseline = report["selection"]["baseline"]
        writer.writerow({
            "scope": "selection_validation_256",
            "variant": "FP32",
            **{key: baseline["metrics"].get(key) for key in METRIC_KEYS},
            "e_inf_g_per_1000": baseline["inference"]["emissions_g_per_1000"],
            "energy_kwh_per_1000": baseline["inference"]["energy_kwh_per_1000"],
            "throughput_proteins_per_s": baseline["inference"]["throughput_proteins_per_s"],
            "eligible": None,
        })
        for row in report["selection"]["candidates"]:
            writer.writerow({
                "scope": "selection_validation_256",
                "variant": row["variant"],
                **{key: row.get(key) for key in METRIC_KEYS},
                "e_inf_g_per_1000": row["emissions_g_per_1000"],
                "energy_kwh_per_1000": None,
                "throughput_proteins_per_s": row["throughput_proteins_per_s"],
                "eligible": row["eligible"],
            })
    per_protein_path = Path(output_dir) / "v4_per_protein_metrics.csv"
    per_protein_fields = ["scope", "variant", "id", "index", "length", *METRIC_KEYS]
    with per_protein_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=per_protein_fields)
        writer.writeheader()
        for variant, payload in sorted(final_payloads.items()):
            for entry in payload["per_protein"]:
                writer.writerow({
                    "scope": "final_rcsb_holdout_256",
                    "variant": variant,
                    "id": entry["id"],
                    "index": entry["index"],
                    "length": entry["length"],
                    **{key: entry["metrics"].get(key) for key in METRIC_KEYS},
                })
    return summary_path, per_protein_path


def dashboard_markdown(report):
    final = report["final_selection"]
    lines = [
        "# Green AI V4 — quantification frugale du ESM-2 650M",
        "",
        f"**Décision Critic : {final['decision']}** — variant `{final['variant']}` sur un nouveau holdout RCSB de 256 protéines.",
        "",
        "Tâche : contacts Cα < 8 Å depuis la séquence seule, sans MSA ni template. Métrique principale : top-L/5 long-range (séparation ≥ 24). Il ne s’agit ni d’AlphaFold ni d’ESMFold complet.",
        "",
        "## Résultat final indépendant",
        "",
        "| Variant | Top-L/5 | Top-L | ROC-AUC | AP | E_inf / 1k (g) | Protéines/s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["final_rows"]:
        metrics = row["metrics"]
        lines.append(
            f"| {row['variant']} | {optional(metrics['top_l_5_long'])} | {optional(metrics['top_l_long'])} | "
            f"{optional(metrics['roc_auc_long'])} | {optional(metrics['average_precision_long'])} | "
            f"{scientific(row['e_inf_g_per_1000'])} | {optional(row['throughput_proteins_per_s'], 3)} |"
        )
    lines.extend([
        "",
        "## Critères pré-enregistrés",
        "",
        f"- Différence top-L/5 candidat − FP32 : **{final['top_l_5_difference']:+.6f}** ; tolérance ≥ −0,02 : **{final['primary_criterion_checks']['accuracy_within_tolerance']}**.",
        f"- E_inf strictement inférieur : **{final['primary_criterion_checks']['e_inf_lower']}** ; réduction : **{optional(final['emissions_reduction_percent'], 2)} %** ; accélération : **{optional(final['throughput_speedup'], 3)}×**.",
        f"- Critère principal : **{final['primary_criterion_passed']}** ; critère étendu (égaler/battre FP32 avec coût inférieur) : **{final['extended_criterion_passed']}**.",
        "",
        "## Carbone et ROI",
        "",
        f"- E_dev V4 au snapshot du rapport : **{scientific(final['e_dev_v4_g'])} gCO2eq** ; cumul V1+V2+V3+V4 : **{scientific(final['e_dev_cumulative_g'])} gCO2eq**.",
        f"- Gain par 1k inférences : **{scientific(final['roi_v4']['delta_e_inf_g_per_1000'])} gCO2eq**.",
        f"- Break-even V4 : **{integer(final['roi_v4']['break_even_inferences'])} inférences** ; Carbon ROI à 1M : **{optional(final['roi_v4']['carbon_roi_1m_percent'], 2)} %**.",
        f"- ROI cumulé secondaire : break-even **{integer(final['roi_cumulative']['break_even_inferences'])}**, Carbon ROI **{optional(final['roi_cumulative']['carbon_roi_1m_percent'], 2)} %**.",
        "",
        "Le journal `experiments_v4_log.json` fait autorité et ajoute le coût de génération de ce rapport, postérieur à son snapshot. E_dev est une borne inférieure : les coûts non finalisés ou réseau ne sont jamais inventés.",
        "",
        "## Sélection sur validation, avant ouverture du holdout",
        "",
        "| Variant | Top-L/5 | Perte vs FP32 | ROC-AUC | E_inf / 1k (g) | Réduction | Éligible |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for row in report["selection"]["candidates"]:
        lines.append(
            f"| {row['variant']} | {optional(row['top_l_5_long'])} | {optional(row['top_l_5_drop_vs_FP32'], 6)} | "
            f"{optional(row['roc_auc_long'])} | {scientific(row['emissions_g_per_1000'])} | "
            f"{optional(row['emissions_reduction_vs_FP32_percent'], 2)} % | {row['eligible']} |"
        )
    manifest = report["holdout_manifest"]
    lines.extend([
        "",
        "## Holdout et chaîne de conservation",
        "",
        f"- Source : {manifest['source']} ; pages RCSB : {manifest['pages']} ; lignes : **{manifest['row_count']}**.",
        f"- Formats sources : PDB **{manifest['source_formats']['PDB']}**, mmCIF **{manifest['source_formats']['mmCIF']}** ; hashes et URLs dans `proteins.json`.",
        f"- Identité globale edlib maximale contre les références : **{manifest['reference_max_identity']:.6f}** ; identité interne maximale : **{manifest['internal_max_identity']:.6f}** (seuil strict < 0,30).",
        f"- Longueurs min/moyenne/max : **{manifest['length_stats']['min']:.0f} / {manifest['length_stats']['mean']:.1f} / {manifest['length_stats']['max']:.0f}** résidus.",
        f"- Commit de sélection : `{report['chain_of_custody']['selection_commit']}` ; commit du gel holdout : `{report['chain_of_custody']['holdout_commit']}`.",
        "- Les tests V3 direct/CASP16 n’ont servi ni à la sélection V4 ni à sa confirmation indépendante.",
        "",
        "## Variants abandonnés et incidents",
        "",
    ])
    for row in report["selection"]["abandoned_variants"]:
        lines.append(f"- **{row['variant']}** : {row['reason']}.")
    for incident in report["selection"].get("execution_incidents", []):
        lines.append(f"- Incident consigné : {incident}.")
    lines.extend([
        "",
        "## Artefact et limites",
        "",
        f"- Artefact quantifié : `{final['artifact_path']}`, **{integer(final['artifact_bytes'])} octets**, SHA-256 `{final['artifact_sha256']}`. Il dépasse la limite GitHub de 100 Mo : il reste hors Git et est régénérable par le script et la révision publique ; il n’est pas prétendu livré dans Git.",
        "- CodeCarbon France, estimation CPU-load/TDP sans RAPL. E_inf est normalisé depuis 12 protéines × 3 répétitions, pas mesuré sur 1 000 inférences littérales.",
        "- L’identité de séquence < 0,30 ne prouve pas l’indépendance structurale ou évolutive.",
        "- Aucun fine-tuning ni calibration sur les labels de validation/test ; seule la quantification dynamique est évaluée.",
        "",
        "## Livrables",
        "",
        "- [Rapport JSON](v4_final_report.json), [métriques](v4_metrics.csv), [métriques par protéine](v4_per_protein_metrics.csv).",
        "- [Performance et ROI PNG](v4_performance_carbon_roi.png), [SVG](v4_performance_carbon_roi.svg).",
        "- [Sélection validation PNG](v4_validation_selection.png), [SVG](v4_validation_selection.svg).",
        "- [Journal](../experiments_v4_log.json), [protocole](../PROTOCOL_V4.md), [audit](v4_audit.json).",
        "",
    ])
    return "\n".join(lines)


def generate(args):
    log = load_json("experiments_v4_log.json")
    selection = load_json("results/v4_selection.json")
    selected = selection.get("selected")
    if not selected:
        raise RuntimeError("No selected V4 candidate")
    variant = selected["variant"]
    final_payloads = {
        "FP32": load_json("results/raw/v4_final_FP32.json"),
        variant: load_json(f"results/raw/v4_final_{variant}.json"),
    }
    reference_ids = None
    reference_dataset = None
    for name, payload in final_payloads.items():
        if payload.get("status") != "success" or payload.get("stage") != "final" or payload.get("record_count") != 256:
            raise RuntimeError(f"Invalid final payload: {name}")
        if reference_ids is None:
            reference_ids = payload["record_ids"]
            reference_dataset = payload["dataset"]
        if payload["record_ids"] != reference_ids or payload["dataset"] != reference_dataset:
            raise RuntimeError("Final evaluations do not use identical holdout records and hashes")
        if payload["inference"]["inference_count"] != 36:
            raise RuntimeError("Final benchmark must contain 36 inferences")
    baseline = final_payloads["FP32"]
    candidate = final_payloads[variant]
    rows = [metric_row(baseline, "ESM-2 650M FP32"), metric_row(candidate, f"ESM-2 650M {variant}")]
    baseline_top = baseline["metrics"]["top_l_5_long"]
    candidate_top = candidate["metrics"]["top_l_5_long"]
    baseline_e = baseline["inference"]["emissions_g_per_1000"]
    candidate_e = candidate["inference"]["emissions_g_per_1000"]
    difference = candidate_top - baseline_top
    accuracy_ok = difference >= -0.02
    energy_ok = candidate_e < baseline_e
    primary = accuracy_ok and energy_ok
    extended = difference >= 0.0 and energy_ok
    roi_v4 = carbon_roi_metrics(log["v4_dev_emissions_g"], candidate_e, baseline_e)
    roi_cumulative = carbon_roi_metrics(log["cumulative_dev_emissions_g"], candidate_e, baseline_e)
    preparation = load_json(f"results/raw/v4_prepare_{variant}.json")
    final_selection = {
        "variant": variant,
        "decision": "KEEP" if primary else "REVERT",
        "top_l_5_difference": difference,
        "primary_criterion_checks": {"accuracy_within_tolerance": accuracy_ok, "e_inf_lower": energy_ok},
        "primary_criterion_passed": primary,
        "extended_criterion_passed": extended,
        "e_inf_g_per_1000": candidate_e,
        "e_inf_base_g_per_1000": baseline_e,
        "emissions_reduction_percent": (baseline_e - candidate_e) / baseline_e * 100,
        "throughput_proteins_per_s": candidate["inference"]["throughput_proteins_per_s"],
        "baseline_throughput_proteins_per_s": baseline["inference"]["throughput_proteins_per_s"],
        "throughput_speedup": candidate["inference"]["throughput_proteins_per_s"] / baseline["inference"]["throughput_proteins_per_s"],
        "e_dev_v4_g": log["v4_dev_emissions_g"],
        "e_dev_cumulative_g": log["cumulative_dev_emissions_g"],
        "roi_v4": roi_v4,
        "roi_cumulative": roi_cumulative,
        "artifact_path": preparation["artifact_path"],
        "artifact_bytes": preparation["artifact_bytes"],
        "artifact_sha256": preparation["artifact_sha256"],
        "model_changes_after_holdout_opening": False,
        "protocol_sha256": sha256_file("PROTOCOL_V4.md"),
        "selection_sha256": sha256_file("results/v4_selection.json"),
    }
    manifest = load_json("data/holdout_v4/manifest.json")
    sources = [
        "PROTOCOL_V4.md",
        "results/v4_selection.json",
        "results/raw/v4_final_FP32.json",
        f"results/raw/v4_final_{variant}.json",
        "data/holdout_v4/manifest.json",
        "data/holdout_v4/proteins.npz",
        "data/holdout_v4/proteins.json",
        "data/holdout_v4/splits.json",
    ]
    report = {
        "schema_version": 1,
        "task": "ESM2_650M_dynamic_quantization_fresh_RCSB_holdout_V4",
        "selection": selection,
        "final_selection": final_selection,
        "final_rows": rows,
        "holdout_manifest": manifest,
        "chain_of_custody": {
            "selection_commit": candidate["selection"]["commit"],
            "holdout_commit": candidate["dataset"]["manifest_commit"],
            "same_record_ids": True,
            "same_dataset_hashes": True,
        },
        "source_sha256": {source: sha256_file(source) for source in sources},
        "unquantified_measurements": log.get("unquantified_measurements", []),
        "limitations": [
            "Binary C-alpha contact prediction from sequence only; not AlphaFold or full ESMFold",
            "CodeCarbon France CPU-load/TDP estimate without RAPL; E_inf normalized from 12x3",
            "E_dev is a lower bound; interrupted and network costs are not invented",
            "Sequence identity below 0.30 does not prove structural or evolutionary independence",
            "Quantized artifact exceeds GitHub file limit and is regenerable rather than tracked",
        ],
    }
    report["figures"] = make_figures(report, args.output_dir)
    dashboard_path = Path(args.output_dir) / "v4_dashboard.md"
    dashboard_path.write_text(dashboard_markdown(report), encoding="utf-8")
    summary_csv, per_protein_csv = write_csvs(report, final_payloads, args.output_dir)
    report_path = Path(args.output_dir) / "v4_final_report.json"
    save_json(report_path, report)
    return report, [report_path, dashboard_path, summary_csv, per_protein_csv]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--carbon-output", default="results/raw/v4_report_generation.json")
    args = parser.parse_args()
    measurement = CarbonMeasurement("v4_report_generation")
    try:
        with measurement:
            report, outputs = generate(args)
        payload = {
            "status": "success",
            "category": "report_generation",
            "outputs": [str(path) for path in outputs],
            "output_sha256": {str(path): sha256_file(path) for path in outputs},
            "figure_sha256": report["figures"],
            "report_script_sha256": sha256_file(__file__),
            "carbon": measurement.summary(),
        }
    except Exception as error:
        save_json(args.carbon_output, {
            "status": "failed",
            "category": "report_generation",
            "error": f"{type(error).__name__}: {error}",
            "carbon": measurement.summary() if measurement._summary is not None else None,
        })
        raise
    save_json(args.carbon_output, payload)
    print(json.dumps({
        "decision": report["final_selection"]["decision"],
        "primary": report["final_selection"]["primary_criterion_passed"],
        "extended": report["final_selection"]["extended_criterion_passed"],
        "outputs": [str(path) for path in outputs],
        "carbon": payload["carbon"],
    }, indent=2))


if __name__ == "__main__":
    main()
