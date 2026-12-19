"""Offline tests for the separate frozen-teacher validation format check."""

import json
import tempfile
import unittest
from itertools import product
from pathlib import Path

from deltakd import robust_data, robust_inputs
from scripts import option_probe as probe


class ToyTokenizer:
    """Simulate a joint #A token without requiring a local model cache."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        if tokenize or not add_generation_prompt or enable_thinking:
            raise AssertionError("Expected non-thinking chat generation")
        return messages[0]["content"] + probe.SUFFIX

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Repeated special tokens")
        return list(map(ord, text.replace("#A", "À")))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids)).replace("À", "#A")


class OptionProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dev = [r for r in robust_data.generate() if r["split"] != "test"]
        rows = robust_inputs.mirror(dev)
        cls.mirrored = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
        cls.expected = [r for r in dev if r["split"] == "validation" and r["field"] == "review"]

    def test_only_verified_review_validation_data_and_fresh_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "mirrored.jsonl"
            data.write_bytes(self.mirrored)
            self.assertEqual(probe.validation(data), self.expected)
            data.write_bytes(self.mirrored + b" ")
            with self.assertRaisesRegex(ValueError, "pinned"):
                probe.validation(data)
            out = Path(tmp) / "probe.jsonl"
            for existing in (out.with_suffix(".meta.json"), out):
                existing.write_text("protected")
                with self.assertRaises(FileExistsError):
                    probe.run(data, out)
                self.assertEqual(existing.read_text(), "protected")
                existing.unlink()

    def test_full_cross_preserves_answers_and_baseline(self):
        keys = set()
        for source in self.expected:
            variants = list(probe.variants(source))
            factors = {(v["original_label"], v["first_label"], v["prefix"]) for v in variants}
            self.assertEqual(factors, set(product("AB", "AB", ("", "choice#"))))
            self.assertEqual(sum(v["prompt"] == source["prompt"] for v in variants), 1)
            for v in variants:
                self.assertNotIn(v["condition_id"], keys)
                keys.add(v["condition_id"])
                self.assertEqual(v["source_id"], source["id"])
                choices = dict(zip("AB", v["options"]))
                self.assertEqual(choices[v["original_label"]], source["original"])
                self.assertEqual(choices[v["gold"]], source["options"]["AB".index(source["gold"])])
                lines = v["prompt"].splitlines()
                self.assertEqual(lines[:-3], source["prompt"].splitlines()[:-3])
                order = "AB" if v["first_label"] == "A" else "BA"
                self.assertEqual(lines[-3:-1], [f"{v['prefix']}{k}) {choices[k]}" for k in order])
                self.assertEqual(lines[-1], "Which is correct? Answer A or B only.")
        self.assertEqual(len(keys), 1024)

    def test_rejects_inconsistent_source(self):
        source = self.expected[0]
        for update in (dict(gold="C"), dict(changed=not source["changed"]),
                       dict(prompt=source["prompt"] + " "), dict(options=source["options"][::-1])):
            with self.assertRaisesRegex(ValueError, "Invalid review"):
                list(probe.variants(dict(source, **update)))

    def test_prefill_is_decoded_as_streamed_and_joint_merges_are_recorded(self):
        tok = ToyTokenizer()
        letters = probe.letter_ids(tok)
        for row in probe.variants(self.expected[0]):
            ids = probe.encode(tok, row, letters)
            expected = row["prompt"] + probe.SUFFIX + row["prefix"]
            self.assertEqual(tok.decode(ids), expected)
            self.assertEqual(row["tokens"], len(ids))
            self.assertEqual(row["prompt_sha256"], probe.sha(expected.encode()))
            self.assertEqual(row["joint_tokenization_matches"],
                             {"A": not row["prefix"], "B": True})
        with self.assertRaisesRegex(ValueError, "Candidate"):
            probe.encode(tok, row, letters[::-1])
        tok.encode = lambda *args, **kwargs: [1, 2]
        with self.assertRaisesRegex(ValueError, "single-token"):
            probe.letter_ids(tok)
