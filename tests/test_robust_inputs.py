"""Check the paired answer-order intervention without downloading any data."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from deltakd import copa, robust_data, robust_inputs


def _encode(rows):
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()


class RobustInputsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = robust_data.generate()
        cls.dev = [r for r in rows if r["split"] != "test"]
        cls.test = [r for r in rows if r["split"] == "test"]
        cls.copa = [copa.format_item(dict(
            idx=i, question="cause", label=i % 2, premise="The bell rang.",
            choice1="Someone pressed a button.", choice2="A train arrived.",
        )) for i in range(100)]

    def assertSwap(self, source, target):
        a, b = source["options"]
        self.assertEqual(target["options"], [b, a])
        self.assertEqual(target["gold"], {"A": "B", "B": "A"}[source["gold"]])
        self.assertEqual(target["prompt"], source["prompt"].replace(
            f"\nA) {a}\nB) {b}\n", f"\nA) {b}\nB) {a}\n"
        ))
        answer = target["options"]["AB".index(target["gold"])]
        self.assertEqual(answer != source["original"], source["changed"])

    def test_every_train_pair_and_validation(self):
        original = _encode(self.dev)
        result = robust_inputs.mirror(self.dev)
        self.assertEqual(len(result), 2688)
        self.assertEqual(original, _encode(self.dev))
        for i, (source, target) in enumerate(zip(self.dev, result)):
            if i < 2304 and i % 8 >= 4:
                self.assertSwap(source, target)
                self.assertEqual(source, {**target, **{k: source[k] for k in ("prompt", "options", "gold")}})
            else:
                self.assertEqual(source, target)

    def test_review_only_controls_and_untouched_copa(self):
        result = robust_inputs.heldout(self.test, self.copa)
        self.assertEqual(len(result), 6244)
        self.assertEqual(len({r["id"] for r in result + self.dev}), 6244 + 2688)
        self.assertEqual(result[:4608], [{**r, "reversed": False} for r in self.test])
        self.assertEqual(result[-100:], self.copa)
        reviews = [r for r in self.test if r["field"] == "review"]
        self.assertEqual(len(reviews), 1536)
        for src, dst in zip(reviews, result[4608:-100]):
            self.assertSwap(src, dst)
            self.assertIs(dst["reversed"], True)
            self.assertEqual(dst["id"], src["id"] + "-reversed")
            for k in ("family", "group", "pair_id", "action", "rule", "changed"):
                self.assertEqual(src[k], dst[k])

    def test_malformed_inputs_fail_closed(self):
        for index, bad in ((0, {"prompt": "missing options"}), (4, {"pair_id": "other"}),
                           (5, {"changed": False}), (15, {"family": self.dev[8]["family"]})):
            dev = self.dev.copy()
            dev[index] = {**dev[index], **bad}
            with self.subTest(index=index), self.assertRaises(ValueError):
                robust_inputs.mirror(dev)
        with self.assertRaises(ValueError):
            robust_inputs.mirror(self.dev + self.test[:1])
        with self.assertRaises(ValueError):
            robust_inputs.heldout(self.test, self.copa[:-1])

    def test_isolated_stages_hashes_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as log:
            folder = Path(tmp)
            source = folder / "development.jsonl"
            source.write_bytes(_encode(self.dev))
            args = ["--folder", tmp, "--copa", str(folder / "copa.jsonl")]
            robust_inputs.main(args + ["--stage", "development"])
            self.assertEqual(source.read_bytes(), _encode(self.dev))
            self.assertFalse((folder / "heldout.jsonl").exists())
            (folder / "evaluation.jsonl").write_bytes(_encode(self.test))
            bad_copa = [*self.copa[:-1], {**self.copa[-1], "id": self.dev[0]["id"]}]
            (folder / "copa.jsonl").write_bytes(_encode(bad_copa))
            with self.assertRaisesRegex(ValueError, "ID"):
                robust_inputs.main(args + ["--stage", "evaluation"])
            (folder / "copa.jsonl").write_bytes(_encode(self.copa))
            robust_inputs.main(args + ["--stage", "evaluation"])
            with self.assertRaises(FileExistsError):
                robust_inputs.main(args)
            for filename in ("mirrored.jsonl", "heldout.jsonl"):
                contents = (folder / filename).read_bytes()
                self.assertIn(hashlib.sha256(contents).hexdigest(), log.getvalue())
