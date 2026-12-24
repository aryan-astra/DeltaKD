import hashlib
import unittest

from deltakd.policy_data import challenge
from deltakd.policy_report import KEYS, decide, paired, verify_rows


class RuleTest(unittest.TestCase):
    def test_scores_closed(self):
        values = dict.fromkeys(KEYS, 0.1)
        for bad in (dict(values, teacher=float("nan")), {}, dict(values, extra=3)):
            with self.assertRaises(ValueError):
                verify_rows([dict(key="k", margins=bad)], [{"key": "k"}])

    def test_answers_change_only_with_rule_and_request(self):
        for r in challenge()[:16]:
            rule, = (x for x in r["prompt"].splitlines() if "minutes" in x)
            uid = hashlib.sha256((r["group"] + "\n" + rule).encode()).hexdigest()
            k, pred = decide(r["group"], r["prompt"], {uid: {"teacher": -1, "student": 1}})
            self.assertEqual(uid, k)
            self.assertEqual(pred["student", 42] != pred["teacher", 42],
                             r["field"] == "review" and r["action"] == "move")

    def test_missing_clusters(self):
        with self.assertRaises(ValueError):
            paired([], "fresh", draws=100)


if __name__ == "__main__":
    unittest.main()
