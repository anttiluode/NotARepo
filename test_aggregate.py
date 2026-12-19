"""Run with python -m unittest -v test_aggregate (no model weights required)."""
import json
from pathlib import Path
import unittest

from aggregate import group_means, paired_contrast


class AggregateTests(unittest.TestCase):
    def test_equal_weight_words_and_seeds(self):
        # The repeated word counts once in the word-level comparison.
        c = paired_contrast([3, 3, 0], [1, 1, 1],
                            ["repeat", "repeat", "other"], [0, 1, 1])
        self.assertAlmostEqual(c["pooled"], 1.0)
        self.assertAlmostEqual(c["word_mean"], 0.5)
        self.assertEqual((c["words_positive"], c["words_total"]), (1, 2))
        self.assertEqual((c["seeds_positive"], c["seeds_total"]), (2, 2))

    def test_same_operation_match_can_be_zero(self):
        c = paired_contrast([3, 2], [3, 2], ["go", "see"], [0, 1])
        self.assertEqual(c["pooled"], 0)
        self.assertEqual(c["words_positive"], 0)
        self.assertEqual(c["seeds_positive"], 0)

    def test_mismatched_labels(self):
        with self.assertRaises(ValueError):
            group_means([1, 2], ["one"])

    def test_saved_v4_past_runs(self):
        root = Path(__file__).resolve().parent / "runs"
        names = ["20261219-154221_crossmodel","20261219-154322_crossmodel","20261219-154422_crossmodel","20261219-154520_crossmodel","20261219-154620_crossmodel"]
        runs = [json.loads((root / name / "trials.json").read_text(encoding="utf-8"))
                for name in names]
        words, seeds, key, wrong, lexical, shuffled, other = [], [], [], [], [], [], []
        for t in runs:
            sb = t["stage_B"]
            for i, item in enumerate(t["items"]):
                words.append(item["word"])
                seeds.append(t["config"]["seed"])
                for container, arm in [(key, "transported_donor"),
                                       (wrong, "wrong_operation"),
                                       (lexical, "lexical_class"),
                                       (shuffled, "shuffled_map_donor"),
                                       (other, "transported_other")]:
                    container.append(sb[arm][i]["rec_lp"] - sb["bare"][i]["rec_lp"])
        self.assertEqual(len(words), 60)
        self.assertEqual(len(set(words)), 36)
        for ctrl, mean, word_mean, wins in [(wrong, 5.45, 5.11, 35),
                                            (lexical, 4.15, 4.01, 36),
                                            (shuffled, 4.42, 4.01, 35),
                                            (other, 0.32, 0.42, 25)]:
            c = paired_contrast(key, ctrl, words, seeds)
            self.assertAlmostEqual(c["pooled"], mean, places=2)
            self.assertAlmostEqual(c["word_mean"], word_mean, places=2)
            self.assertEqual(c["words_positive"], wins)
            self.assertEqual(c["seeds_positive"], 5)


if __name__ == "__main__":
    unittest.main()
