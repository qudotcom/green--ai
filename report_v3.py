import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

from carbon_utils import CarbonMeasurement, carbon_roi_metrics, save_json, sha256_file
from eval_v3 import METRIC_KEYS, summarize_metrics, target_macro_metrics
from model_v3 import load_logistic_checkpoint, load_official_head


MODEL_KEYS = ["esm2_8M", "esm2_35M", "esm2_150M", "esm2_650M"]
MODEL_LABELS = {
    "esm2_8M": "ESM-2 8M officiel",
    "esm2_35M": "ESM-2 35M officiel",
    "esm2_150M": "ESM-2 150M officiel",
    "esm2_650M": "ESM-2 650M officiel",
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compact_summary(summary):
    result = {key: summary.get(key) for key in METRIC_KEYS}
    for key in METRIC_KEYS:
        result[f"{key}_std"] = summary.get(f"{key}_std")
        result[f"{key}_count"] = summary.get(f"{key}_count")
    result["protein_count"] = summary.get("protein_count")
    if "row_count" in summary:
        result["row_count"] = summary["row_count"]
    return result


def candidate_output(selection):
    return f"epoch_{selection['selected']['epoch']}"


def evaluation_path(split, model_key, tag):
    return Path(f"results/raw/v3_final_metrics_{split}_{model_key}_{tag}.json")


def inference_path(model_key, candidate=False):
    suffix = "candidate" if candidate else "official"
    return Path(f"results/raw/v3_inference_{model_key}_{suffix}.json")


def metric_row(label, model_key, output, summary, inference, parameters):
    return {
        "label": label,
        "model_key": model_key,
        "output": output,
        "metrics": compact_summary(summary),
        "e_inf_g_per_1000": inference["emissions_g_per_1000"],
        "energy_kwh_per_1000": inference["energy_kwh_per_1000"],
        "throughput_proteins_per_s": inference["throughput_proteins_per_s"],
        "parameter_count": parameters,
    }


def scope_rows(evaluations, inferences, selection, split, tag):
    rows = []
    selected_model = selection["selected"]["model_key"]
    selected_output = candidate_output(selection)
    for model_key in MODEL_KEYS:
        payload = evaluations[(split, model_key)]
        inference = inferences[(model_key, False)]
        encoder_parameters = inference["encoder"]["parameter_count"]
        official_summary = payload["outputs"]["official"]["primary_summary"]
        official_head_parameters = int(load_official_head(model_key)[0].numel() + 1)
        rows.append(metric_row(
            MODEL_LABELS[model_key],
            model_key,
            "official",
            official_summary,
            inference,
            encoder_parameters + official_head_parameters,
        ))
        if model_key == selected_model:
            candidate_inference = inferences[(model_key, True)]
            candidate = load_logistic_checkpoint(selection["selected"]["checkpoint"])
            head_parameters = int(candidate["weight"].size + 1)
            rows.append(metric_row(
                f"Candidat {selection['selected']['experiment']} epoch {selection['selected']['epoch']}",
                model_key,
                selected_output,
                payload["outputs"][selected_output]["primary_summary"],
                candidate_inference,
                candidate_inference["encoder"]["parameter_count"] + head_parameters,
            ))
    return rows


def find_row(rows, model_key, candidate=False):
    selected_output = "epoch_"
    for row in rows:
        if row["model_key"] != model_key:
            continue
        if candidate and row["output"].startswith(selected_output):
            return row
        if not candidate and row["output"] == "official":
            return row
    raise KeyError((model_key, candidate))


def casp_subgroups(payload, identity):
    below_targets = {entry["target"] for entry in identity["target_audits"] if entry["below_0_30"]}
    below_rows = {entry["row"] for entry in identity["row_audits"] if entry["below_0_30"]}
    result = {"target_count": len(below_targets), "row_count": len(below_rows), "outputs": {}}
    for name, output in payload["outputs"].items():
        target_entries = [entry for entry in output.get("per_target", []) if entry["target"] in below_targets]
        row_entries = [entry for entry in output["per_protein"] if entry["index"] in below_rows]
        target_summary = None
        if target_entries:
            target_summary, _ = target_macro_metrics(target_entries)
        result["outputs"][name] = {
            "target_macro": compact_summary(target_summary) if target_summary else None,
            "row_macro": compact_summary(summarize_metrics(row_entries)) if row_entries else None,
        }
    return result


def optional(value, digits=4):
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def scientific(value):
    if value is None:
        return "—"
    return f"{value:.6e}"


def integer(value):
    if value is None:
        return "—"
    return f"{value:,.0f}".replace(",", " ")


def dashboard_markdown(report):
    final = report["final_selection"]
    lines = [
        "# Green AI V3 — contacts de novo trRosetta & CASP16",
        "",
        f"**Décision Critic : {final['decision']}** — candidat `{final['experiment']}` epoch {final['epoch']}, encodeur `{final['model_key']}`.",
        "",
        "Prédiction de contacts Cα < 8 Å depuis la séquence seule, sans MSA ni template. Métrique principale : top-L/5 avec séparation de séquence ≥ 24.",
        "",
        "## Comparaison directe — 256 protéines test trRosetta",
        "",
        "| Modèle | Top-L/5 | Top-L | ROC-AUC | AP | E_inf / 1k (g) | Protéines/s | Paramètres |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["direct_test_rows"]:
        metrics = row["metrics"]
        lines.append(
            f"| {row['label']} | {optional(metrics['top_l_5_long'])} | {optional(metrics['top_l_long'])} | "
            f"{optional(metrics['roc_auc_long'])} | {optional(metrics['average_precision_long'])} | "
            f"{scientific(row['e_inf_g_per_1000'])} | {optional(row['throughput_proteins_per_s'], 3)} | {integer(row['parameter_count'])} |"
        )
    lines.extend([
        "",
        "## CASP16 — macro primaire sur 16 cibles natives uniques",
        "",
        "| Modèle | Top-L/5 | Top-L | ROC-AUC | AP | E_inf / 1k (g) | Protéines/s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in report["casp16_rows"]:
        metrics = row["metrics"]
        lines.append(
            f"| {row['label']} | {optional(metrics['top_l_5_long'])} | {optional(metrics['top_l_long'])} | "
            f"{optional(metrics['roc_auc_long'])} | {optional(metrics['average_precision_long'])} | "
            f"{scientific(row['e_inf_g_per_1000'])} | {optional(row['throughput_proteins_per_s'], 3)} |"
        )
    full_test = report["full_test_candidate"]["metrics"]
    full_valid = report["full_valid_candidate"]["metrics"]
    lines.extend([
        "",
        "## Périmètres supplémentaires du candidat figé",
        "",
        f"- Test trRosetta complet, 1 505 protéines : top-L/5 **{optional(full_test['top_l_5_long'])}**, top-L **{optional(full_test['top_l_long'])}**, ROC-AUC **{optional(full_test['roc_auc_long'])}**, AP **{optional(full_test['average_precision_long'])}**.",
        f"- Validation complète après sélection, 1 505 protéines : top-L/5 **{optional(full_valid['top_l_5_long'])}**, ROC-AUC **{optional(full_valid['roc_auc_long'])}**. Aucun tuning après cette lecture.",
        "",
        "## Critères pré-enregistrés",
        "",
        f"- Différence top-L/5 contre 650M : test direct **{optional(final['primary_criterion_checks']['direct_difference'])}**, CASP16 **{optional(final['primary_criterion_checks']['casp16_difference'])}** (succès si ≥ −0,02 sur les deux).",
        f"- E_inf inférieur au 650M : **{final['primary_criterion_checks']['e_inf_lower']}** ; critère principal : **{final['primary_criterion_passed']}**.",
        f"- Critère étendu (égaler/battre le 650M sur au moins un périmètre) : **{final['extended_criterion_passed']}**.",
        "",
        "## Carbone et ROI",
        "",
        f"- E_dev V3 mesuré : **{scientific(final['e_dev_v3_g'])} gCO2eq** ; cumul V1+V2+V3 : **{scientific(final['e_dev_cumulative_g'])} gCO2eq**.",
        f"- E_inf candidat / 650M : **{scientific(final['e_inf_g_per_1000'])} / {scientific(final['e_inf_base_g_per_1000'])} gCO2eq par 1 000 inférences**.",
        f"- ROI V3 : break-even **{integer(final['roi_v3']['break_even_inferences'])} inférences**, Carbon ROI à 1M **{optional(final['roi_v3']['carbon_roi_1m_percent'], 2)} %**.",
        f"- ROI cumulé secondaire : break-even **{integer(final['roi_cumulative']['break_even_inferences'])}**, Carbon ROI à 1M **{optional(final['roi_cumulative']['carbon_roi_1m_percent'], 2)} %**.",
        "",
        "Le journal `experiments_v3_log.json` fait autorité : il ajoute le coût de génération de ce rapport, postérieur à son snapshot numérique. E_dev inclut les benchmarks selon la convention conservative du dépôt ; E_inf est aussi normalisé séparément et les deux grandeurs ne sont pas des totaux physiques indépendants à additionner.",
        "",
        "## Sélection sur validation uniquement",
        "",
        "| Rang | Expérience | Epoch | Top-L/5 | ROC-AUC | Protéines train |",
        "|---:|---|---:|---:|---:|---:|",
    ])
    for rank, row in enumerate(report["selection"]["candidates"], start=1):
        lines.append(
            f"| {rank} | {row['experiment']} | {row['epoch']} | {optional(row['top_l_5_long'])} | "
            f"{optional(row['roc_auc_long'])} | {integer(row['train_record_count'])} |"
        )
    identity = report["identity_audit"]
    lines.extend([
        "",
        "## Identité CASP16 contre le train",
        "",
        f"- {identity['unique_sequence_count']} séquences uniques et {identity['casp16_row_count']} lignes comparées aux **{integer(identity['train_sequence_count'])}** protéines train par alignement global edlib.",
        f"- Sous-groupe identité < 0,30 : **{identity['target_subgroup_below_0_30_count']}/{identity['target_count']} cibles** et **{identity['row_subgroup_below_0_30_count']}/{identity['casp16_row_count']} lignes**.",
        "- L’identité de séquence ne prouve pas l’indépendance structurale ou évolutive. Le résultat CASP complet reste primaire ; aucun claim « sans homologue » n’est fait pour l’ensemble.",
        "",
        "## Livrables",
        "",
        "- [Rapport JSON](v3_final_report.json), [métriques par protéine](v3_per_protein_metrics.csv), [métriques agrégées](v3_metrics.csv).",
        "- [Performance et ROI carbone PNG](v3_performance_carbon_roi.png), [SVG](v3_performance_carbon_roi.svg).",
        "- [Sélection validation PNG](v3_validation_selection.png), [SVG](v3_validation_selection.svg).",
        "- [Journal des expériences](../experiments_v3_log.json), [protocole](../PROTOCOL_V3.md), [audit d’identité](v3_casp16_identity_audit.json).",
        "",
        "## Limites",
        "",
        "- Ce n’est ni AlphaFold ni ESMFold complet : la tâche est la prédiction de contacts/distogrammes binaires Cα < 8 Å depuis la séquence.",
        "- Le 150M supervisé utilise 4 096 protéines et la distillation 650M → 35M un sous-ensemble professeur de 1 024 protéines, comme pré-enregistré ; ils ne sont pas présentés comme entraînés sur tout le corpus pour ces composants.",
        "- CASP16 contient 35 lignes vérifiées mais seulement 16 cibles natives uniques ; les doublons sont secondaires. Seules les lignes validées contre les PDB natifs sont utilisées.",
        "- CodeCarbon estime la puissance CPU par CPU-load/TDP sans RAPL. E_inf est normalisé depuis 12 protéines × 3 répétitions, pas 1 000 inférences littérales. Les coûts non quantifiés font d’E_dev une borne inférieure.",
        "- Aucun ajustement n’est permis après l’ouverture du test ou de CASP16, même en cas d’échec.",
        "",
    ])
    return "\n".join(lines)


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
        metadata[suffix] = {"path": str(path), "sha256": sha256_file(path), "deterministic_duplicate_check": True}
    plt.close(fig)
    return metadata


def make_figures(report, output_dir):
    plt.rcParams["svg.hashsalt"] = "green-ai-v3"
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    colors = {"esm2_8M": "#2a9d8f", "esm2_35M": "#457b9d", "esm2_150M": "#8d6ab8", "esm2_650M": "#b04a3a"}
    for axis, key, title in zip(axes[:2], ("direct_test_rows", "casp16_rows"), ("Test direct — 256 protéines", "CASP16 — 16 cibles natives")):
        for row in report[key]:
            x = row["e_inf_g_per_1000"]
            y = row["metrics"]["top_l_5_long"]
            if x is None or y is None or x <= 0:
                continue
            candidate = row["output"].startswith("epoch_")
            axis.scatter(
                x,
                y,
                s=210 if candidate else 75,
                marker="*" if candidate else "o",
                color="#e9c46a" if candidate else colors[row["model_key"]],
                edgecolor="black" if candidate else colors[row["model_key"]],
                linewidth=0.8,
                zorder=4 if candidate else 3,
            )
            short_label = "Candidat" if candidate else row["model_key"].replace("esm2_", "")
            if candidate:
                offset = (-96, 20)
            elif row["model_key"] == "esm2_150M":
                offset = (16, -26)
            elif row["model_key"] == "esm2_650M":
                offset = (-42, 10)
            else:
                offset = (6, 6)
            axis.annotate(short_label, (x, y), xytext=offset, textcoords="offset points", fontsize=9)
        axis.set_xscale("log")
        axis.set_xlim(0.04, 0.8)
        axis.set_xticks([0.05, 0.1, 0.2, 0.5])
        axis.set_xticklabels(["0,05", "0,10", "0,20", "0,50"])
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.set_xlabel("E_inf (gCO2eq / 1 000 inférences, échelle log)")
        axis.set_ylabel("Top-L/5 long-range")
        axis.set_title(title)
        axis.grid(True, which="both", alpha=0.25)
        axis.set_ylim(0.0, max(row["metrics"]["top_l_5_long"] for row in report[key]) + 0.10)
    roi_values = [
        report["final_selection"]["roi_v3"]["carbon_roi_1m_percent"],
        report["final_selection"]["roi_cumulative"]["carbon_roi_1m_percent"],
    ]
    labels = ["V3", "Cumul V1+V2+V3\n(secondaire)"]
    bars = axes[2].bar(labels, [value if value is not None else 0.0 for value in roi_values], color=["#2a9d8f", "#457b9d"])
    for bar, value, roi_key in zip(bars, roi_values, ("roi_v3", "roi_cumulative")):
        text = "non défini" if value is None else f"{value:,.0f} %".replace(",", " ")
        axes[2].annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)
    break_even = report["final_selection"]["roi_v3"]["break_even_inferences"]
    axes[2].set_title(f"Carbon ROI à 1M\nBreak-even V3 : {integer(break_even)} inférences")
    axes[2].set_ylabel("ROI (%)")
    axes[2].grid(True, axis="y", alpha=0.25)
    fig.suptitle(f"Green AI V3 — décision {report['final_selection']['decision']}", fontsize=15, fontweight="bold")
    fig.tight_layout()
    performance = save_figure_deterministic(fig, Path(output_dir) / "v3_performance_carbon_roi")
    fig, (axis, zoom) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.35, 1.0]})
    experiments = sorted({row["experiment"] for row in report["selection"]["candidates"]})
    styles = [("--", "s"), (":", "^"), ("-.", "D"), ("-", "o")]
    for experiment, (linestyle, marker) in zip(experiments, styles):
        rows = sorted(
            [row for row in report["selection"]["candidates"] if row["experiment"] == experiment],
            key=lambda row: row["epoch"],
        )
        axis.plot(
            [row["epoch"] for row in rows],
            [row["top_l_5_long"] for row in rows],
            marker=marker,
            linestyle=linestyle,
            markersize=6,
            linewidth=2,
            label=experiment,
        )
        if "35M" in experiment:
            zoom.plot(
                [row["epoch"] for row in rows],
                [row["top_l_5_long"] for row in rows],
                marker=marker,
                linestyle=linestyle,
                markersize=7,
                linewidth=2,
                label=experiment,
            )
    selected = report["selection"]["selected"]
    axis.scatter(
        selected["epoch"],
        selected["top_l_5_long"],
        s=260,
        marker="*",
        color="#e9c46a",
        edgecolor="black",
        zorder=5,
        label="Candidat sélectionné",
    )
    axis.set_xticks([5, 10, 20])
    axis.set_xlabel("Époque d’entraînement")
    axis.set_ylabel("Top-L/5 long-range — 256 validations")
    axis.set_title("Sélection pré-holdout, sans lecture du test ni de CASP16")
    axis.grid(True, alpha=0.25)
    zoom.set_xticks([5, 10, 20])
    zoom.set_ylim(0.5075, 0.5125)
    zoom.set_xlabel("Époque")
    zoom.set_ylabel("Top-L/5")
    zoom.set_title("Zoom sur les deux candidats 35M")
    zoom.grid(True, alpha=0.25)
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    validation = save_figure_deterministic(fig, Path(output_dir) / "v3_validation_selection")
    return {"performance_carbon_roi": performance, "validation_selection": validation}


def write_csvs(report, evaluations, full_test, full_valid, output_dir):
    summary_path = Path(output_dir) / "v3_metrics.csv"
    fields = [
        "scope", "label", "model_key", "output", "experiment", "epoch",
        *METRIC_KEYS, "e_inf_g_per_1000", "throughput_proteins_per_s", "parameter_count",
    ]
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scope, key in (("test_direct_256", "direct_test_rows"), ("casp16_macro16", "casp16_rows")):
            for row in report[key]:
                writer.writerow({
                    "scope": scope,
                    "label": row["label"],
                    "model_key": row["model_key"],
                    "output": row["output"],
                    "experiment": report["final_selection"]["experiment"] if row["output"].startswith("epoch_") else "official",
                    "epoch": report["final_selection"]["epoch"] if row["output"].startswith("epoch_") else None,
                    **{metric: row["metrics"][metric] for metric in METRIC_KEYS},
                    "e_inf_g_per_1000": row["e_inf_g_per_1000"],
                    "throughput_proteins_per_s": row["throughput_proteins_per_s"],
                    "parameter_count": row["parameter_count"],
                })
        for scope, payload in (("test_full_1505", full_test), ("valid_full_1505", full_valid)):
            writer.writerow({
                "scope": scope,
                "label": "Candidat figé",
                "model_key": report["final_selection"]["model_key"],
                "output": candidate_output(report["selection"]),
                "experiment": report["final_selection"]["experiment"],
                "epoch": report["final_selection"]["epoch"],
                **{metric: payload["metrics"][metric] for metric in METRIC_KEYS},
                "e_inf_g_per_1000": report["final_selection"]["e_inf_g_per_1000"],
                "throughput_proteins_per_s": report["final_selection"]["throughput_proteins_per_s"],
                "parameter_count": report["final_selection"]["total_parameter_count"],
            })
        for rank, row in enumerate(report["selection"]["candidates"], start=1):
            writer.writerow({
                "scope": f"validation_selection_rank_{rank}",
                "label": row["experiment"],
                "model_key": row["model_key"],
                "output": row["output"],
                "experiment": row["experiment"],
                "epoch": row["epoch"],
                "top_l_5_long": row["top_l_5_long"],
                "top_l_long": row["top_l_long"],
                "roc_auc_long": row["roc_auc_long"],
                "average_precision_long": row["average_precision_long"],
            })
    per_protein_path = Path(output_dir) / "v3_per_protein_metrics.csv"
    per_protein_fields = ["scope", "model_key", "output", "id", "index", "target", "length", *METRIC_KEYS]
    with per_protein_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=per_protein_fields)
        writer.writeheader()
        for (split, model_key), payload in sorted(evaluations.items()):
            for output, result in payload["outputs"].items():
                for entry in result["per_protein"]:
                    writer.writerow({
                        "scope": f"{split}_direct",
                        "model_key": model_key,
                        "output": output,
                        "id": entry["id"],
                        "index": entry["index"],
                        "target": entry["target"],
                        "length": entry["length"],
                        **{metric: entry["metrics"][metric] for metric in METRIC_KEYS},
                    })
        for scope, payload in (("test_full", full_test["payload"]), ("valid_full", full_valid["payload"])):
            for output, result in payload["outputs"].items():
                for entry in result["per_protein"]:
                    writer.writerow({
                        "scope": scope,
                        "model_key": report["final_selection"]["model_key"],
                        "output": output,
                        "id": entry["id"],
                        "index": entry["index"],
                        "target": entry["target"],
                        "length": entry["length"],
                        **{metric: entry["metrics"][metric] for metric in METRIC_KEYS},
                    })
    return summary_path, per_protein_path


def generate(args):
    selection = load_json("results/v3_selection.json")
    selected_model = selection["selected"]["model_key"]
    selected_output = candidate_output(selection)
    evaluations = {}
    inferences = {}
    sources = ["results/v3_selection.json", "PROTOCOL_V3.md", "results/v3_casp16_identity_audit.json"]
    for split in ("test", "casp16"):
        for model_key in MODEL_KEYS:
            path = evaluation_path(split, model_key, "direct")
            evaluations[(split, model_key)] = load_json(path)
            sources.append(str(path))
    for model_key in MODEL_KEYS:
        for candidate in (False, True):
            if candidate and model_key != selected_model:
                continue
            path = inference_path(model_key, candidate)
            inferences[(model_key, candidate)] = load_json(path)
            sources.append(str(path))
    full_test_path = evaluation_path("test", selected_model, "candidate_full")
    full_valid_path = evaluation_path("valid", selected_model, "candidate_full")
    full_test_payload = load_json(full_test_path)
    full_valid_payload = load_json(full_valid_path)
    sources.extend([str(full_test_path), str(full_valid_path)])
    full_test = {
        "metrics": compact_summary(full_test_payload["outputs"][selected_output]["primary_summary"]),
        "source": str(full_test_path),
        "payload": full_test_payload,
    }
    full_valid = {
        "metrics": compact_summary(full_valid_payload["outputs"][selected_output]["primary_summary"]),
        "source": str(full_valid_path),
        "payload": full_valid_payload,
    }
    direct_rows = scope_rows(evaluations, inferences, selection, "test", "direct")
    casp_rows = scope_rows(evaluations, inferences, selection, "casp16", "direct")
    candidate_direct = find_row(direct_rows, selected_model, candidate=True)
    candidate_casp = find_row(casp_rows, selected_model, candidate=True)
    baseline_direct = find_row(direct_rows, "esm2_650M")
    baseline_casp = find_row(casp_rows, "esm2_650M")
    direct_difference = candidate_direct["metrics"]["top_l_5_long"] - baseline_direct["metrics"]["top_l_5_long"]
    casp_difference = candidate_casp["metrics"]["top_l_5_long"] - baseline_casp["metrics"]["top_l_5_long"]
    e_inf_lower = candidate_direct["e_inf_g_per_1000"] < baseline_direct["e_inf_g_per_1000"]
    primary_checks = {
        "direct_difference": direct_difference,
        "casp16_difference": casp_difference,
        "direct_within_0_02": direct_difference >= -0.02,
        "casp16_within_0_02": casp_difference >= -0.02,
        "e_inf_lower": e_inf_lower,
    }
    primary_passed = primary_checks["direct_within_0_02"] and primary_checks["casp16_within_0_02"] and e_inf_lower
    extended_checks = {
        "direct_at_least_650M": direct_difference >= 0.0,
        "casp16_at_least_650M": casp_difference >= 0.0,
    }
    extended_passed = any(extended_checks.values())
    log = load_json("experiments_v3_log.json")
    roi_v3 = carbon_roi_metrics(
        log["v3_dev_emissions_g"],
        candidate_direct["e_inf_g_per_1000"],
        baseline_direct["e_inf_g_per_1000"],
    )
    roi_cumulative = carbon_roi_metrics(
        log["cumulative_dev_emissions_g"],
        candidate_direct["e_inf_g_per_1000"],
        baseline_direct["e_inf_g_per_1000"],
    )
    candidate_checkpoint = load_logistic_checkpoint(selection["selected"]["checkpoint"])
    final_selection = {
        "status": "completed",
        "decision": "KEEP" if primary_passed else "REVERT",
        "decision_tag": "v3_final_WIN" if primary_passed else "v3_final_REVERT",
        "model_key": selected_model,
        "experiment": selection["selected"]["experiment"],
        "epoch": selection["selected"]["epoch"],
        "model_path": selection["selected"]["checkpoint"],
        "model_sha256": selection["selected"]["checkpoint_sha256"],
        "encoder_parameter_count": candidate_direct["parameter_count"] - int(candidate_checkpoint["weight"].size + 1),
        "head_parameter_count": int(candidate_checkpoint["weight"].size + 1),
        "total_parameter_count": candidate_direct["parameter_count"],
        "baseline_total_parameter_count": baseline_direct["parameter_count"],
        "direct_metrics": candidate_direct["metrics"],
        "direct_baseline_metrics": baseline_direct["metrics"],
        "casp16_metrics": candidate_casp["metrics"],
        "casp16_baseline_metrics": baseline_casp["metrics"],
        "full_test_metrics": full_test["metrics"],
        "primary_criterion_checks": primary_checks,
        "primary_criterion_passed": primary_passed,
        "extended_criterion_checks": extended_checks,
        "extended_criterion_passed": extended_passed,
        "e_inf_g_per_1000": candidate_direct["e_inf_g_per_1000"],
        "e_inf_base_g_per_1000": baseline_direct["e_inf_g_per_1000"],
        "throughput_proteins_per_s": candidate_direct["throughput_proteins_per_s"],
        "baseline_throughput_proteins_per_s": baseline_direct["throughput_proteins_per_s"],
        "throughput_speedup_vs_650M": candidate_direct["throughput_proteins_per_s"] / baseline_direct["throughput_proteins_per_s"],
        "e_dev_v3_g": log["v3_dev_emissions_g"],
        "e_dev_cumulative_g": log["cumulative_dev_emissions_g"],
        "roi_v3": roi_v3,
        "roi_cumulative": roi_cumulative,
        "model_changes_after_holdout_opening": False,
        "protocol_sha256": sha256_file("PROTOCOL_V3.md"),
        "selection_sha256": sha256_file("results/v3_selection.json"),
    }
    identity = load_json("results/v3_casp16_identity_audit.json")
    subgroups = {
        model_key: casp_subgroups(evaluations[("casp16", model_key)], identity)
        for model_key in MODEL_KEYS
    }
    report = {
        "schema_version": 1,
        "task": "trRosetta_CASP16_de_novo_contacts_V3",
        "selection": selection,
        "final_selection": final_selection,
        "direct_test_rows": direct_rows,
        "casp16_rows": casp_rows,
        "full_test_candidate": {key: value for key, value in full_test.items() if key != "payload"},
        "full_valid_candidate": {key: value for key, value in full_valid.items() if key != "payload"},
        "casp16_identity_subgroups": subgroups,
        "identity_audit": identity,
        "inference": {
            f"{model_key}_{'candidate' if candidate else 'official'}": inferences[(model_key, candidate)]
            for model_key, candidate in inferences
        },
        "source_sha256": {source: sha256_file(source) for source in sources},
        "limitations": [
            "Not AlphaFold or ESMFold; binary C-alpha contact prediction from sequence only",
            "150M supervised on 4096 proteins; 650M teacher on 1024 proteins",
            "CASP16 primary macro over 16 native targets; 35 rows secondary",
            "CodeCarbon CPU-load/TDP estimate without RAPL; E_inf normalized from 12x3",
            "E_dev is a lower bound because some short harness and administrative costs are unquantified",
        ],
    }
    report["figures"] = make_figures(report, args.output_dir)
    dashboard_path = Path(args.output_dir) / "v3_dashboard.md"
    dashboard_path.write_text(dashboard_markdown(report), encoding="utf-8")
    summary_csv, per_protein_csv = write_csvs(report, evaluations, full_test, full_valid, args.output_dir)
    report_path = Path(args.output_dir) / "v3_final_report.json"
    save_json(report_path, report)
    return report, [report_path, dashboard_path, summary_csv, per_protein_csv]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--carbon-output", default="results/raw/v3_report_generation.json")
    args = parser.parse_args()
    measurement = CarbonMeasurement("v3_report_generation")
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
