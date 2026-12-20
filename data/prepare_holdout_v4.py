import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from Bio.PDB import MMCIFParser, PDBParser

from carbon_utils import CarbonMeasurement, save_json, sha256_file
from data import load_records
from data.contact_dataset import read_casp16_records
from data.prepare_dataset import AA3_TO_1, length_stats, structure_segments
from data.prepare_holdout import save_holdout, sequence_identity


SPLITS = ("train", "valid", "test")


def reference_sequences(data_dir):
    references = []
    for split in SPLITS:
        path = data_dir / "raw" / "contact_prediction_binary_canonical" / f"{split}-00000-of-00001.parquet"
        index = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["seq"]):
            for sequence in batch.column(0).to_pylist():
                references.append({"id": f"trRosetta_{split}_{index:05d}", "sequence": sequence})
                index += 1
    for directory in (data_dir, data_dir / "holdout", data_dir / "holdout_v2"):
        for record in load_records(data_dir=directory):
            references.append({"id": f"RCSB_prior_{record['id']}", "sequence": record["sequence"]})
    for record in read_casp16_records(str(data_dir / "casp16_holdout" / "proteins.json")):
        references.append({"id": f"CASP16_V3_{record['id']}", "sequence": record["sequence"]})
    return references


def candidate_identifiers(data_dir, pages):
    identifiers = []
    for page in pages:
        path = data_dir / "raw" / f"rcsb_response_page_{page}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        identifiers.extend(item["identifier"].upper() for item in payload["result_set"])
    return list(dict.fromkeys(identifiers))


def parse_without_overwrite(data_dir, identifiers, resolution, min_length, max_length, output_path):
    pdb_parser = PDBParser(QUIET=True)
    cif_parser = MMCIFParser(QUIET=True)
    best_by_pdb = {}
    for pdb_id in identifiers:
        pdb_path = data_dir / "raw" / "pdb" / f"{pdb_id}.pdb"
        cif_path = data_dir / "raw" / "cif" / f"{pdb_id}.cif"
        if pdb_path.exists():
            source_path = pdb_path
            source_format = "PDB"
            structure = pdb_parser.get_structure(pdb_id, source_path)
        elif cif_path.exists():
            source_path = cif_path
            source_format = "mmCIF"
            structure = cif_parser.get_structure(pdb_id, source_path)
        else:
            continue
        entry_resolution = structure.header.get("resolution")
        if entry_resolution is None or float(entry_resolution) > resolution:
            continue
        for chain_id, residues in structure_segments(structure):
            length = len(residues)
            if not min_length <= length <= max_length:
                continue
            sequence = "".join(AA3_TO_1[residue.resname.upper()] for residue in residues)
            record = {
                "id": f"{pdb_id}_{chain_id}_{residues[0].id[1]}_{residues[-1].id[1]}",
                "pdb_id": pdb_id,
                "chain": chain_id,
                "start": int(residues[0].id[1]),
                "end": int(residues[-1].id[1]),
                "resolution": float(entry_resolution),
                "sequence": sequence,
                "length": length,
                "coordinates": np.asarray([residue["CA"].coord for residue in residues], dtype=np.float32),
                "source_url": f"https://files.rcsb.org/download/{pdb_id}.{'pdb' if source_format == 'PDB' else 'cif'}",
                "source_format": source_format,
                "source_file": source_path.relative_to(data_dir.parent).as_posix(),
                "source_sha256": sha256_file(source_path),
            }
            current = best_by_pdb.get(pdb_id)
            if current is None or (length, -float(entry_resolution)) > (current["length"], -current["resolution"]):
                best_by_pdb[pdb_id] = record
    records = sorted(best_by_pdb.values(), key=lambda item: (item["resolution"], item["pdb_id"]))
    save_json(output_path, [
        {key: value for key, value in record.items() if key != "coordinates"} for record in records
    ])
    return records


def identity_against_references(sequence, references):
    maximum = 0.0
    best_id = None
    for reference in references:
        identity = sequence_identity(sequence, reference["sequence"])
        if identity > maximum:
            maximum = identity
            best_id = reference["id"]
    return maximum, best_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="data/holdout_v4")
    parser.add_argument("--results-dir", default="results/raw")
    parser.add_argument("--pages", type=int, nargs="+", default=[1200])
    parser.add_argument("--target", type=int, default=256)
    parser.add_argument("--resolution", type=float, default=2.0)
    parser.add_argument("--min-length", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--addenda", nargs="*", default=[])
    parser.add_argument("--allow-shortfall", action="store_true")
    args = parser.parse_args()
    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir)
    page_tag = "_".join(str(page) for page in args.pages)
    audit_path = Path(args.results_dir) / f"v4_holdout_candidate_audit_{page_tag}.json"
    failure_path = Path(args.results_dir) / f"v4_holdout_preparation_failed_{page_tag}.json"
    measurement = CarbonMeasurement("v4_holdout_preparation_" + page_tag)
    try:
        with measurement:
            references = reference_sequences(data_dir)
            identifiers = candidate_identifiers(data_dir, args.pages)
            candidates = parse_without_overwrite(
                data_dir,
                identifiers,
                args.resolution,
                args.min_length,
                args.max_length,
                Path(args.results_dir) / f"v4_holdout_valid_records_{page_tag}.json",
            )
            audits = []
            selected = []
            reference_maxima = []
            for index, record in enumerate(candidates):
                maximum, best_id = identity_against_references(record["sequence"], references)
                internal_max = 0.0
                if maximum < 0.30 and len(selected) < args.target:
                    internal_max = max(
                        (sequence_identity(record["sequence"], other["sequence"]) for other in selected),
                        default=0.0,
                    )
                elif maximum < 0.30:
                    internal_max = None
                eligible = None if internal_max is None else maximum < 0.30 and internal_max < 0.30
                accepted = bool(eligible) and len(selected) < args.target
                audits.append({
                    "id": record["id"],
                    "length": record["length"],
                    "reference_max_identity": maximum,
                    "best_reference_id": best_id,
                    "internal_max_identity_at_review": internal_max,
                    "eligible": eligible,
                    "accepted": accepted,
                })
                if accepted:
                    record["split"] = "test"
                    record["cluster_id"] = f"holdout_v4_{len(selected):04d}"
                    record["reference_max_identity"] = maximum
                    selected.append(record)
                    reference_maxima.append(maximum)
                if (index + 1) % 25 == 0:
                    print(f"reviewed={index + 1}/{len(candidates)} selected={len(selected)}", flush=True)
            save_json(audit_path, {
                "reference_count": len(references),
                "candidate_count": len(candidates),
                "reviewed_count": len(audits),
                "selected_count": len(selected),
                "identity_definition": "1 - edlib NW editDistance / max(sequence lengths); length ratio below 0.30 maps to zero",
                "audits": audits,
            })
            if len(selected) < args.target:
                raise RuntimeError(f"Only {len(selected)} independent V4 holdout proteins available; target {args.target}")
            internal_identity = np.eye(len(selected), dtype=np.float64)
            for first in range(len(selected)):
                for second in range(first + 1, len(selected)):
                    identity = sequence_identity(selected[first]["sequence"], selected[second]["sequence"])
                    internal_identity[first, second] = identity
                    internal_identity[second, first] = identity
            output_dir.mkdir(parents=True, exist_ok=True)
            reference_max, internal_max = save_holdout(output_dir, selected, reference_maxima, internal_identity)
            manifest = {
                "schema_version": 1,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "status": "sealed_before_prediction_metrics",
                "prediction_metrics_computed": False,
                "protocol_sha256": sha256_file("PROTOCOL_V4.md"),
                "addenda": [{"path": path, "sha256": sha256_file(path)} for path in args.addenda],
                "source": "RCSB PDB/mmCIF X-RAY resolution <= 2.0 Angstrom; official source files parsed directly",
                "source_formats": {
                    source_format: sum(record["source_format"] == source_format for record in selected)
                    for source_format in ("PDB", "mmCIF")
                },
                "valid_records_path": str(Path(args.results_dir) / f"v4_holdout_valid_records_{page_tag}.json"),
                "valid_records_sha256": sha256_file(Path(args.results_dir) / f"v4_holdout_valid_records_{page_tag}.json"),
                "pages": args.pages,
                "target_count": args.target,
                "row_count": len(selected),
                "reference_count": len(references),
                "reference_splits": {
                    "trRosetta": 15051,
                    "prior_RCSB_V1_V2": 384,
                    "CASP16_V3_rows": 35,
                },
                "identity_definition": "1 - edlib NW editDistance / max(sequence lengths); length ratio below 0.30 maps to zero",
                "identity_threshold": 0.30,
                "reference_max_identity": reference_max,
                "internal_max_identity": internal_max,
                "length_stats": length_stats(selected),
                "candidate_audit_path": str(audit_path),
                "candidate_audit_sha256": sha256_file(audit_path),
                "proteins_npz_sha256": sha256_file(output_dir / "proteins.npz"),
                "proteins_json_sha256": sha256_file(output_dir / "proteins.json"),
                "splits_json_sha256": sha256_file(output_dir / "splits.json"),
            }
        manifest["carbon"] = measurement.summary()
        save_json(output_dir / "manifest.json", manifest)
    except Exception as error:
        save_json(failure_path, {
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "carbon": measurement.summary() if measurement._summary is not None else None,
        })
        if args.allow_shortfall and "independent V4 holdout proteins available" in str(error):
            raise SystemExit(10)
        raise
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
