import unittest
from itertools import product

from deltakd.format_report import _effects, _tables
from deltakd.robust_report import _CASES


class FormatReportTests(unittest.TestCase):
    def test_single_cause_controls(self):
        for tag, pos in ((True, False), (False, True), (False, False)):
            cell = {(k, p): {"selected_value": (k == "A" and tag) or (p == 0 and pos)}
                    for k, p in product("AB", (0, 1))}
            self.assertEqual(_effects(cell), dict(label_only=tag, line_only=pos,
                                                   conventional_swap=tag or pos))
        with self.assertRaises(ValueError):
            _effects({})

    def test_conventional_and_unusual_layouts_are_separate(self):
        rows = []
        for prefix, (rule, action), label, first in product(("", "choice#"), _CASES, "AB", "AB"):
            changed = rule == "linked" and action == "move"
            rows.append(dict(prefix=prefix, rule=rule, action=action, group="one", changed=changed,
                             id=rule + action, original_label=label, first_label=first,
                             ab_mass=0.9, selected_value=first, correct=first == "A"))
        summary, cases = _tables(rows)
        self.assertEqual(len(cases), 8)
        self.assertEqual(len(summary), 2)
        for row in summary:
            self.assertEqual(row["all_eight"], 1)
            self.assertEqual(row["all_sixteen"], 0)
            self.assertEqual(row["accuracy"], 0.5)
            self.assertEqual(row["conventional_swap"], 0)
            self.assertEqual(row["label_only"], 1)
            self.assertEqual(row["line_only"], 1)
