import json
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path
from unittest.mock import patch

from deltakd import schema_transfer as s


LABELS = {
    ("Example_1", "time"): {"v1": "Time", "v5": "When to start"},
    ("Example_1", "room"): {"v1": "Room", "v5": "Meeting location"},
}


def example(group, field, value):
    old = {"time": "10 am", "room": "Red"}
    new = {**old, field: value}

    def user(values, text, actions):
        state = {"active_intent": "Book", "slot_values": {k: [v] for k, v in values.items()}}
        frame = {"service": "Example_1", "state": state, "actions": actions}
        return {"speaker": "USER", "utterance": text, "frames": [frame]}

    def system(values, text):
        call = {"method": "Book", "parameters": values}
        frame = {"service": "Example_1", "actions": [], "service_call": call}
        return {"speaker": "SYSTEM", "utterance": text, "frames": [frame]}

    act = {"act": "INFORM", "slot": field, "canonical_values": [value], "values": [value]}
    return {
        "dialogue_id": group,
        "turns": [
            user(old, "Book a room", []), system(old, "Please confirm."),
            user(new, f"Actually, make it {value}.", [act]), system(new, "FUTURE_LABEL"),
        ],
    }


class SchemaTransferTest(unittest.TestCase):
    def setUp(self):
        self.a = example("a", "time", "11 am")
        self.b = example("b", "room", "Blue")

    def test_requires_canonical_agreement_and_one_explicit_revision(self):
        for issue in ("alias", "omitted", "addition", "wrong_action", "reply", "intent",
                      "blank", "contact", "same_value", "service", "default"):
            with self.subTest(issue=issue):
                d = deepcopy(self.a)
                prior, before, user, after = [t["frames"][0] for t in d["turns"]]
                slots = user["state"]["slot_values"]
                if issue == "alias":
                    prior["state"]["slot_values"]["time"].append("10 in the morning")
                elif issue == "omitted":
                    d["turns"][2]["utterance"] = "Try another."
                elif issue == "addition":
                    slots["party"] = ["3"]
                elif issue == "wrong_action":
                    user["actions"][0]["slot"] = "room"
                elif issue == "reply":
                    after["service_call"]["parameters"]["room"] = "Green"
                elif issue == "intent":
                    prior["state"]["active_intent"] = "Search"
                elif issue == "blank":
                    slots["time"] = [""]
                elif issue == "contact":
                    d["turns"][1]["utterance"] = "Call this phone."
                elif issue == "same_value":
                    before["service_call"]["parameters"]["time"] = "11 AM"
                elif issue == "service":
                    after["service"] = "Other_1"
                elif issue == "default":
                    prior["state"]["slot_values"]["room"] = slots["room"] = ["dontcare"]
                self.assertEqual(list(s.candidates(d, LABELS)), [])

    def test_direction_and_confirmation(self):
        self.assertFalse(s.explicit_revision("from_city", {"from_city": ["Lyon"]}, "To Lyon"))
        self.assertTrue(s.explicit_revision("from_city", {"from_city": ["Lyon"]}, "From Lyon"))
        self.assertFalse(s.explicit_revision(
            "pickup_date", {"pickup_date": ["Friday"], "dropoff_date": ["Tuesday"]},
            "Return it on Friday",
        ))
        self.assertTrue(s.mentioned("3", "Three tickets."))
        self.assertFalse(s.mentioned("3", "13 tickets."))
        confirm = {"act": "CONFIRM", "slot": "time", "canonical_values": ["10:00"]}
        self.assertEqual(s.canonical({"actions": [confirm]}, "Book"), {"time": "10:00"})
        self.assertEqual(s.canonical({"actions": [confirm, confirm]}, "Book"), {})

    def test_reciprocal_pair_and_order_balance(self):
        x, y = [next(s.candidates(d, LABELS)) for d in (self.a, self.b)]
        self.assertEqual(s.reciprocal([x, {**y, "group": x["group"]}], "test"), [])
        self.assertEqual(s.reciprocal([x, {**y, "intent": "Search"}], "test"), [])
        self.assertEqual(s.reciprocal([x, {**y, "request": x["request"]}], "test"), [])
        pairs = s.reciprocal([x, y], "test")
        self.assertEqual(pairs, s.reciprocal([y, x], "test"))
        self.assertEqual(len(pairs), 1)
        self.assertEqual(s.numeric_cue(pairs)["complete_groups"], 2)
        pair, first, second = pairs[0]
        rows = [r for item in (first, second) for r in s.prompts(item, LABELS, "test", pair)]
        self.assertEqual(len({r["id"] for r in rows}), 16)
        self.assertEqual(Counter((r["field"], r["action"]) for r in rows),
                         Counter({(k, a): 4 for k in ("room", "time") for a in ("change", "keep")}))
        for group in ("a", "b"):
            group_rows = [r for r in rows if r["group"] == group]
            combos = {(r["action"], r["order"], r["style"]) for r in group_rows}
            self.assertEqual(combos, set(product(("change", "keep"), (0, 1), s.STYLES)))
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a["prompt"].splitlines()[:-3], b["prompt"].splitlines()[:-3])
            self.assertEqual(a["options"], b["options"][::-1])
            self.assertNotEqual(a["gold"], b["gold"])
            self.assertEqual(a["options"]["AB".index(a["gold"])], a["action"])
            self.assertNotIn("FUTURE_LABEL", a["prompt"])

    def test_reject_changed_converter_before_reading_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "dev.meta.json").write_text(json.dumps({"converter_sha256": "stale"}))
            with patch.object(s, "sources") as source:
                with self.assertRaisesRegex(ValueError, "dev"):
                    s.prepare(folder, "test")
                source.assert_not_called()

    def test_reject_corrupt_cached_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(s, "urlopen") as opener:
                opener.return_value.__enter__.return_value.read.return_value = b"invalid"
                with self.assertRaisesRegex(ValueError, "integrity"):
                    s.sources(Path(tmp), "dev")
                opener.reset_mock()
                with self.assertRaisesRegex(ValueError, "integrity"):
                    s.sources(Path(tmp), "dev")
                opener.assert_not_called()
