import unittest

from audit import PAIR_OUTCOME_LIMITS, check_pair_outcomes


class AuditTest(unittest.TestCase):
    def test_pair_outcomes_allow_the_baseline(self):
        check_pair_outcomes(PAIR_OUTCOME_LIMITS)

    def test_each_pair_outcome_has_its_own_limit(self):
        for outcome, limit in PAIR_OUTCOME_LIMITS.items():
            with self.subTest(outcome=outcome):
                counts = {**PAIR_OUTCOME_LIMITS, outcome: limit + 1}
                with self.assertRaisesRegex(RuntimeError, outcome):
                    check_pair_outcomes(counts)
