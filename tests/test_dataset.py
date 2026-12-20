import json
import unittest
from pathlib import Path

import numpy as np

from data import load_records, pair_indices, pair_labels


class DatasetTest(unittest.TestCase):
    def test_split_counts_and_sequence_separation(self):
        splits = json.loads(Path("data/splits.json").read_text(encoding="utf-8"))
        self.assertLess(splits["cross_split_max_identity"], 0.3)
        for split, expected in (("train", 168), ("validation", 24), ("smoke", 48)):
            records = load_records(split=split)
            self.assertEqual(len(records), expected)
            self.assertEqual({record["split"] for record in records}, {split})

    def test_independent_holdout(self):
        splits = json.loads(Path("data/holdout/splits.json").read_text(encoding="utf-8"))
        records = load_records(data_dir="data/holdout", split="test")
        self.assertEqual(len(records), 48)
        self.assertLess(splits["reference_max_identity"], 0.3)
        self.assertLess(splits["internal_max_identity"], 0.3)
        development_ids = {record["id"] for record in load_records()}
        self.assertTrue(development_ids.isdisjoint({record["id"] for record in records}))

    def test_coordinates_and_labels_are_valid(self):
        records = load_records(split="smoke") + load_records(data_dir="data/holdout", split="test")
        for record in records:
            self.assertTrue(np.isfinite(record["coordinates"]).all())
            first, second = pair_indices(record["length"], 24)
            distances, labels = pair_labels(record["coordinates"], first, second)
            self.assertGreater(len(first), 0)
            self.assertGreater(int(np.sum(distances < 8.0)), 0)
            self.assertTrue(np.all((labels >= 0) & (labels < 8)))


if __name__ == "__main__":
    unittest.main()
