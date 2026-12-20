import re
from pathlib import Path

import edlib
import numpy as np
from Bio.PDB import PDBParser, is_aa
from Bio.PDB.Polypeptide import protein_letters_3to1
from scipy.spatial import cKDTree


def read_fasta(path):
    records = []
    name = None
    chunks = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if name is not None:
                records.append({"id": name, "sequence": "".join(chunks)})
            name = line[1:].split()[0]
            chunks = []
        else:
            chunks.append(line.strip())
    if name is not None:
        records.append({"id": name, "sequence": "".join(chunks)})
    return records


def read_pdb_chains(path):
    structure = PDBParser(QUIET=True).get_structure(Path(path).stem, str(path))
    chains = []
    for model in structure:
        for chain in model:
            residues = [residue for residue in chain if is_aa(residue, standard=True) and "CA" in residue]
            if not residues:
                continue
            sequence = "".join(protein_letters_3to1.get(residue.resname.upper(), "X") for residue in residues)
            coordinates = np.asarray([residue["CA"].coord for residue in residues], dtype=np.float64)
            chains.append({
                "model": model.id,
                "chain": chain.id,
                "sequence": sequence,
                "coordinates": coordinates,
                "residue_ids": [residue.id for residue in residues],
            })
    return chains


def align_query_to_target(query, target):
    result = edlib.align(query, target, mode="HW", task="path")
    locations = result.get("locations") or []
    if not locations:
        return {"identity": 0.0, "mapping": {}, "cigar": result.get("cigar"), "locations": locations, "edit_distance": result["editDistance"]}
    start, end = locations[0]
    query_index = 0
    target_index = start
    mapping = {}
    for count_text, operation in re.findall(r"(\d+)([=XID])", result["cigar"]):
        count = int(count_text)
        for _ in range(count):
            if operation in "=X":
                mapping[query_index] = target_index
                query_index += 1
                target_index += 1
            elif operation == "I":
                query_index += 1
            elif operation == "D":
                target_index += 1
    return {
        "identity": float(1.0 - result["editDistance"] / max(1, len(query))),
        "mapping": mapping,
        "cigar": result["cigar"],
        "locations": locations,
        "edit_distance": result["editDistance"],
    }


def contact_pairs(coordinates, threshold=8.0):
    coordinates = np.asarray(coordinates, dtype=np.float64)
    pairs = cKDTree(coordinates).query_pairs(threshold, output_type="ndarray")
    result = {tuple(sorted((int(first), int(second)))) for first, second in pairs}
    result.update((index, index) for index in range(len(coordinates)))
    return result


def remap_contacts(pairs, mapping):
    reverse = {target: query for query, target in mapping.items()}
    remapped = set()
    for first, second in pairs:
        if first in reverse and second in reverse:
            remapped.add(tuple(sorted((reverse[first], reverse[second]))))
    return remapped


def normalized_pairs(pairs):
    return {tuple(sorted((int(first), int(second)))) for first, second in pairs}


def pair_classification(reference, predicted):
    reference = normalized_pairs(reference)
    predicted = normalized_pairs(predicted)
    true_positive = len(reference & predicted)
    precision = true_positive / max(1, len(predicted))
    recall = true_positive / max(1, len(reference))
    return {
        "true_positive": true_positive,
        "reference_count": len(reference),
        "predicted_count": len(predicted),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(2.0 * precision * recall / max(1e-12, precision + recall)),
        "jaccard": float(true_positive / max(1, len(reference | predicted))),
    }
