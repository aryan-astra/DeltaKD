import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from deltakd import paired_prompts, robust_data, shortcut_audit


class ShortcutAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = robust_data.generate()
        cls.dev = [r for r in rows if r["split"] != "test"]
        cls.test = [r for r in rows if r["split"] == "test"]

    def test_balance_and_shortcuts(self):
        result = shortcut_audit.audit(self.dev, self.test)
        self.assertNotIn("prior_post_hoc", result)
        self.assertEqual(result["integrity"]["pairs"], 176)
        for split, stats in result["splits"].items():
            self.assertEqual(stats["gold_a"], stats["gold_b"])
            self.assertEqual(stats["copy_only_accuracy"], 0.75)
            self.assertAlmostEqual(stats["majority_change_accuracy"], 11 / 12)
            self.assertEqual(stats["fields"]["room"]["most_mentioned_accuracy"], 1)
            self.assertIsNone(stats["fields"]["room"]["most_mentioned_time_accuracy"])
            self.assertEqual(stats["fields"]["review"]["copy_only_accuracy"], 0.75)
            if split != "train":
                self.assertEqual(stats["rule_length_accuracy"], 0.5)
                self.assertEqual(stats["unequal_char_counts"], 0)
                self.assertEqual(stats["unequal_word_counts"], 0)

    def test_evaluation_lengths_cannot_fit_threshold(self):
        original = shortcut_audit.audit(self.dev, self.test)
        modified = []
        for row in self.test:
            policy = shortcut_audit._policy(row)
            text = policy + (" extra" * 12 if row["rule"] == "linked" else "")
            modified.append(dict(row, prompt=row["prompt"].replace(policy, text)))
        changed = shortcut_audit.audit(self.dev, modified)
        self.assertEqual(original["shortcuts"], changed["shortcuts"])
        self.assertEqual(changed["splits"]["test"]["unequal_char_counts"], 384)

    def test_answer_leakage_and_split_contamination(self):
        first = self.test[0]
        for patch in (dict(gold="A" if first["gold"] == "B" else "B"),
                      dict(prompt=first["prompt"].replace("Meeting at", "Gold: A. Meeting at")),
                      dict(pair_id=self.dev[0]["pair_id"]), dict(family=self.dev[0]["family"]),
                      dict(id=self.dev[0]["id"]), dict(prompt=self.dev[0]["prompt"]),
                      dict(split="train")):
            with self.subTest(keys=list(patch)), self.assertRaises(ValueError):
                shortcut_audit.audit(self.dev, [dict(first, **patch)] + self.test[1:])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            shortcut_audit.audit(self.dev, self.test[12:])

    def test_prior_length_shortcut_uses_displayed_prompt_only(self):
        rows = paired_prompts.generate()
        minimal = [{k: r[k] for k in ("pair_id", "family", "prompt", "gold")} for r in rows]
        result = shortcut_audit.prior_post_hoc(minimal)
        self.assertEqual(result["correct"], 1920)
        self.assertEqual(result["pairs_correct"], 80)
        self.assertEqual(set(result["by_family"]), {"test-0", "test-1"})
        minimal[0]["gold"] = "A" if minimal[0]["gold"] == "B" else "B"
        self.assertEqual(shortcut_audit.prior_post_hoc(minimal)["correct"], 1919)

    def test_cli_without_prior(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            dev, test = root / "dev.jsonl", root / "test.jsonl"
            report = root / "report" / "shortcut.json"
            for path, rows in ((dev, self.dev), (test, self.test)):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
            shortcut_audit.main(["--development", str(dev), "--evaluation", str(test),
                                 "--prior", str(root / "absent"), "--output", str(report)])
            result = json.loads(report.read_text(encoding="utf8"))
            self.assertNotIn("prior_post_hoc", result)
            self.assertTrue(result["integrity"]["disjoint_splits"])
            self.assertNotIn(self.test[0]["pair_id"], json.dumps(result))


if __name__ == "__main__":
    unittest.main()
