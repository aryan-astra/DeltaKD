import unittest
from itertools import product

from deltakd.metrics import paired_bootstrap, summarize


def schedule(group):
    rows = []
    for field, rule, action in product(("meeting", "review", "room"),
                                       ("linked", "fixed"), ("keep", "move")):
        changed = action == "move" and (field == "meeting" or (field == "review" and rule == "linked"))
        gold = "B" if changed else "A"
        rows.append(dict(id=f"{group}-{len(rows)}", group=group, benchmark="schedule",
                         field=field, split="test", rule=rule, action=action,
                         changed=changed, pred=gold, gold=gold))
    return rows


class MetricsTest(unittest.TestCase):
    def test_schedule_all_fields_required(self):
        rows = schedule("one") + schedule("two")
        rows[5]["pred"] = "A"  # linked review fails to move
        rows[8]["pred"] = "B"  # room should have stayed fixed
        stats = summarize(rows)
        self.assertEqual(stats["primary"], 0.5)
        self.assertEqual(stats["accuracy"], 22 / 24)
        self.assertEqual(stats["field_accuracy"], {"meeting": 1, "review": 7 / 8, "room": 7 / 8})
        self.assertEqual(stats["missed_edit_rate"], 1 / 6)
        self.assertEqual(stats["unintended_change_rate"], 1 / 18)
        self.assertEqual(stats["errors"], 2)

    def test_invalid_predictions(self):
        rows = schedule("one")
        del rows[0]["pred"]
        rows[1]["pred"] = "?"
        stats = summarize(rows)
        self.assertEqual(stats["invalid"], 2)
        self.assertEqual(stats["errors"], 2)
        self.assertEqual(stats["primary"], 0)

    def test_reject_partial_duplicate_and_mixed_groups(self):
        rows = schedule("one")
        for bad in ([], rows[:-1], rows + rows[:1], rows[:-1] + [dict(rows[0], id="new")],
                    rows[:-1] + [dict(rows[-1], split="val")],
                    rows[:-1] + [dict(rows[-1], benchmark="multiwoz")]):
            with self.assertRaises(ValueError):
                summarize(bad)

    def test_schedule_bootstrap_uses_whole_group(self):
        rows = schedule("one") + schedule("two")
        baseline = [r.copy() for r in rows]
        baseline[0]["pred"] = baseline[12]["pred"] = "B"
        comparison = paired_bootstrap(rows, reversed(baseline), draws=100)
        self.assertEqual(comparison["difference"], 1)
        self.assertEqual(comparison["ci95"], [1, 1])

    def test_unequal_dialogue_lengths(self):
        rows = [dict(id=str(i), group="short" if i == 0 else "long", benchmark="multiwoz",
                     field="city", split="val", changed=False, gold="A",
                     pred="B" if i == 0 else "A") for i in range(4)]
        baseline = [dict(r, pred="A" if r["pred"] == "B" else "B") for r in rows]
        stats = summarize(rows)
        self.assertEqual(stats["primary"], 0.75)
        self.assertIsNone(stats["missed_edit_rate"])
        result = paired_bootstrap(rows, baseline)
        self.assertEqual(result["difference"], 0.5)
        self.assertEqual(result["ci95"], [-1, 1])
        self.assertEqual(result, paired_bootstrap(reversed(rows), baseline))

    def test_copa_and_pair_validation(self):
        row = dict(id="x", group="g", field="choice", benchmark="copa",
                   gold="B", pred="A", split="test")
        self.assertIsNone(summarize([row])["unintended_change_rate"])
        for change in (dict(id="other"), dict(gold="A"), dict(split="val"), dict(group="other")):
            with self.assertRaises(ValueError):
                paired_bootstrap([row], [dict(row, **change)])


if __name__ == "__main__":
    unittest.main()
