import unittest
from pathlib import Path

from deltakd import policy_data as data
from deltakd.executor import parse
from scripts import readout


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = data.challenge()

    def test_unique_new_calendars_and_both_option_orders(self):
        self.assertEqual(len(self.rows), 1536)
        self.assertEqual(len({r["id"] for r in self.rows}), 1536)
        starts = set()
        for r in self.rows:
            state = parse(r["prompt"])
            starts.add((state.meeting, state.review))
            self.assertEqual(state.answer(r["rule"] == "linked"), r["gold"])
            self.assertEqual(state.policy, data.policy(r["prompt"]))
        self.assertEqual(len(starts), 96)

    def test_query_file_is_unlabeled(self):
        rows = data.encode_cases(self.rows)
        self.assertEqual(len(rows), 192)
        self.assertEqual(rows, data.encode_cases(reversed(self.rows)))
        self.assertTrue(all(set(r) == {"key", "text"} for r in rows))

    def test_parser_rejects_unsupported_inputs(self):
        text = self.rows[0]["prompt"]
        for bad in (text.replace("minutes", "hours"), text.replace("Room ", "Desk "),
                    text.replace("A) ", "A. "), text.replace("Meeting at ", "Meeting at 75:")):
            with self.assertRaises(ValueError):
                parse(bad)
        with self.assertRaises(ValueError):
            parse(text).answer(None)

    def test_action_does_not_read_the_choices(self):
        row = next(r for r in self.rows if r["field"] == "review" and r["action"] == "move")
        state = parse(row["prompt"])
        self.assertNotEqual(state.answer(True), state.answer(False))
        with self.assertRaises(ValueError):
            parse(row["prompt"].replace("A) ", "A) X").replace("B) ", "B) Y")).answer(True)

    def test_mismatch_is_bijective_and_respects_family_exclusion(self):
        f = list("abcd" * 8)
        for seed in readout.SEEDS:
            ids = readout.derange(f, seed)
            self.assertEqual(sorted(ids), list(range(len(f))))
            self.assertTrue(all(a != f[i] for a, i in zip(f, ids)))
            self.assertEqual(ids, readout.derange(f, seed))
        with self.assertRaises(ValueError):
            readout.derange(["only"], 0)

    def test_fit_cannot_read_scoring_data(self):
        with self.assertRaises(ValueError):
            readout.inputs(Path(__file__), "score")
