"""Validate schema reporting only on temporary synthetic dialogues and model outputs."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deltakd import schema_report as report
from deltakd.robust_audit import STUDENT
from deltakd.schema_transfer import prompts


def write(path, rows):
    path.write_bytes("".join(json.dumps(row) + "\n" for row in rows).encode())


def examples(pairs=2):
    fields = ["start", "end"]
    names = {("trips", field): {"v1": f"Station {field}", "v5": f"Place {field}"}
             for field in fields}
    rows = []
    for group in range(2 * pairs):
        i = group % 2
        item = dict(service="trips", intent="Plan", group=f"d{group}", turn=2,
                    changed=fields[i], kept=fields[1 - i], prior=dict(start="x", end="y"),
                    assistant="Synthetic context", request=f"Synthetic request {group}")
        rows.extend(prompts(item, names, "test", f"block{group // 2}"))
    return rows


def pick(row, method, seed):
    if method == "base":
        return "A"
    # The first matched block has opposite mistakes across seeds.
    # Bridge and Consistency agree exactly after averaging the fixed seeds.
    fails = (row["matched_pair"] == "block0"
             and seed == {"bridge": 17, "consistency": 42}.get(method))
    if fails and (row["style"], row["action"], row["order"]) == ("v5", "change", 1):
        return "B"
    return row["gold"]


def fixture(root, pairs=2, choose=pick):
    data = root / "data" / "heldout.jsonl"
    data.parent.mkdir(parents=True)
    rows = examples(pairs)
    write(data, rows)
    digest = report._sha(data)
    meta = dict(items=len(rows), groups=pairs * 2, matched_pairs=pairs, split="test",
                eligible_dialogues=pairs * 3, source_dialogues=pairs * 10, sha256=digest,
                numeric_cue=dict(complete_groups=pairs, correct_items=8 * pairs))
    data.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf8")
    fingerprint = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    inventory = {}
    for method, seeds in report.ARMS.items():
        for seed in seeds:
            name = "untuned_schema" if method == "base" else f"trained_schema/{method}_{seed}"
            folder = root / "results" / name
            folder.mkdir(parents=True)
            cfg = dict(method=method, seed=seed, layer=21, eval_batch=48, adapter=None)
            meta = dict(config=cfg, completed=True, train_rows=0, eval_rows=len(rows),
                        model=STUDENT[0], revision=STUDENT[1], hash=fingerprint)
            if method != "base":
                cfg["adapter"] = "synthetic/adapter"
                key = f"{seed}/{method}"
                sha = hashlib.sha256(key.encode()).hexdigest()
                meta["adapter_sha256"] = sha
                inventory[key] = dict(model=STUDENT[0], revision=STUDENT[1], layer=21,
                                      eval_batch=48, adapter_sha256=sha)
            (folder / "manifest.json").write_text(json.dumps(meta), encoding="utf8")
            predictions = []
            for row in rows:
                pred = choose(row, method, seed)
                a = pred == "A"
                predictions.append(dict(row, pred=pred, method=method, seed=seed,
                                        p_a=0.5 if a else 0, logits=[0, 0 if a else 1000]))
            if seed == 17:
                predictions.reverse()
            write(folder / "predictions.jsonl", predictions)
    frozen = root.parent / "robust" / "report" / "frozen.json"
    frozen.parent.mkdir(parents=True)
    frozen.write_text(json.dumps(dict(models=inventory)), encoding="utf8")
    return digest


class SchemaReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "schema"
        self.digest = fixture(self.root)
        self.enterContext(patch.object(report, "INPUT_SHA256", self.digest))
        self.data = self.root / "data" / "heldout.jsonl"
        self.bridge = self.root / "results" / "trained_schema" / "bridge_17"
        self.base = self.root / "results" / "untuned_schema"
        self.output = self.root / "report"

    def score(self):
        return report.build_report(self.root, sha256=self.digest, draws=300)

    def test_scores_and_paired_intervals(self):
        tables = self.score()
        self.assertEqual(len(tables["seeds"]), 16)
        self.assertEqual(len(tables["cases"]), 16 * 4)
        self.assertEqual(len(tables["styles"]), 12)
        arms = {row["method"]: row for row in tables["summary"]}
        base = arms["base"]
        self.assertEqual((base["seeds"], base["dialogues"], base["blocks"]), (1, 4, 2))
        self.assertEqual(base["eligible_dialogues"], 6)
        self.assertEqual(base["numeric_cue_complete_accuracy"], 0.5)
        self.assertEqual((base["accuracy"], base["complete_accuracy"]), (0.5, 0))
        self.assertEqual((base["order_flip"], base["wording_flip"]), (1, 0))
        bridge = arms["bridge"]
        self.assertAlmostEqual(bridge["complete_accuracy"], 5 / 6)
        self.assertAlmostEqual(bridge["accuracy"], 47 / 48)
        self.assertAlmostEqual(bridge["change_accuracy"], 23 / 24)
        self.assertEqual(bridge["keep_accuracy"], 1)
        self.assertAlmostEqual(bridge["order_flip"], 1 / 24)
        self.assertAlmostEqual(bridge["wording_flip"], 1 / 24)
        style = {r["style"]: r for r in tables["styles"] if r["method"] == "bridge"}
        self.assertEqual(style["v1"]["complete_accuracy"], 1)
        self.assertAlmostEqual(style["v5"]["complete_accuracy"], 5 / 6)
        comparisons = {r["baseline"]: r for r in tables["contrasts"]
                       if r["method"] == "bridge" and r["metric"] == "complete_accuracy"}
        equal = comparisons["consistency"]
        self.assertEqual((equal["difference"], equal["ci95_low"], equal["ci95_high"]), (0, 0, 0))
        self.assertEqual((equal["diff_17"], equal["diff_42"]), (-0.5, 0.5))
        self.assertAlmostEqual(comparisons["permuted"]["difference"], -1 / 6)
        self.assertAlmostEqual(comparisons["base"]["difference"], 5 / 6)
        self.assertAlmostEqual(comparisons["base"]["ci95_low"], 2 / 3)
        with (self.output / "cases.csv").open(encoding="utf8", newline="") as fp:
            rows = list(csv.DictReader(fp))
        self.assertIn("v5_change_1", rows[0])
        self.assertNotIn("Synthetic request", str(rows))
        self.assertNotIn("prompt", rows[0])
        if importlib.util.find_spec("matplotlib"):
            for ext in ("png", "svg"):
                self.assertGreater((self.output / f"schema.{ext}").stat().st_size, 1000)

    @patch("deltakd.schema_report._figure", return_value=False)
    def test_cli_without_graphics(self, _):
        report.main(["--root", str(self.root), "--sha256", self.digest])
        text = (self.output / "report.md").read_text(encoding="utf8")
        self.assertIn("10,000", text)
        self.assertIn("CC BY-SA 4.0", text)
        self.assertNotIn("schema.png", text)

    def test_matched_dialogues_stay_together_across_all_seeds(self):
        # Within each matched pair Bridge wins once and loses once.
        # Independent dialogue draws would incorrectly widen the interval.
        dataset, questions, blocks, _ = report._dataset(self.data, self.digest)
        runs = {}
        for method, seeds in report.ARMS.items():
            for seed in seeds:
                target = 0 if method == "bridge" else 1
                runs[method, seed] = {
                    r["id"]: int(int(r["group"][1:]) % 2 == target) for r in dataset[2]
                }
        tables = report._tables(runs, dict.fromkeys(runs, {}), questions, blocks, draws=500)
        pair, = [r for r in tables["contrasts"]
                 if (r["method"], r["baseline"], r["metric"]) ==
                 ("bridge", "consistency", "complete_accuracy")]
        self.assertEqual((pair["difference"], pair["ci95_low"], pair["ci95_high"]), (0, 0, 0))

    def test_source_pin_and_converter_metadata(self):
        with self.assertRaisesRegex(ValueError, "input bytes"):
            report.build_report(self.root, sha256="0" * 64)
        original = self.data.read_bytes()
        self.data.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "input bytes"):
            self.score()
        self.data.write_bytes(original)
        path = self.data.with_suffix(".meta.json")
        meta = report._load(path)
        path.write_text(json.dumps(dict(meta, matched_pairs=12)), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.score()
        self.assertFalse(self.output.exists())

    def test_missing_or_malformed_variants(self):
        rows = examples()
        alterations = [
            rows[:-1], rows + rows[:1], [dict(rows[0], order=1), *rows[1:]],
            [dict(rows[0], prompt="Different stem\n" + rows[0]["prompt"]), *rows[1:]],
            [dict(rows[0], matched_pair="wrong"), *rows[1:]],
            [dict(r, service="other") if r["group"] == "d1" else r for r in rows],
        ]
        for index, changed in enumerate(alterations):
            with self.subTest(case=index), self.assertRaises(ValueError):
                write(self.data, changed)
                report._dataset(self.data, report._sha(self.data))

    def test_wrong_adapter_configuration_and_mixed_runs(self):
        path = self.bridge / "manifest.json"
        original = report._load(path)
        for change in (dict(hash="other"), dict(steps=1), dict(train_rows=1),
                       dict(config=dict(original["config"], eval_batch=12)),
                       dict(revision="changed"), dict(adapter_sha256="0" * 64)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                path.write_text(json.dumps(dict(original, **change)), encoding="utf8")
                self.score()
        self.assertFalse(self.output.exists())

    def test_unadapted_run_and_seeds_required(self):
        path = self.base / "manifest.json"
        original = report._load(path)
        meta = dict(original, config=dict(original["config"], adapter="unexpected"))
        path.write_text(json.dumps(meta), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "no adapter"):
            self.score()
        path.write_text(json.dumps(original), encoding="utf8")
        (self.bridge / "manifest.json").unlink()
        (self.bridge / "predictions.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.score()
        self.assertFalse(self.output.exists())

    def test_prediction_integrity(self):
        path = self.bridge / "predictions.jsonl"
        rows = report._read(path)
        for patch_row in (dict(id=rows[1]["id"]), dict(prompt="changed"), dict(p_a=0.75),
                          dict(logits=[3, None]), dict(method="plain"), dict(seed=42)):
            with self.subTest(patch_row=patch_row), self.assertRaises(ValueError):
                write(path, [dict(rows[0], **patch_row), *rows[1:]])
                self.score()
        self.assertFalse(self.output.exists())
