import unittest
from unittest.mock import patch

import config
from routing import should_continue


class RoutingTests(unittest.TestCase):
    def test_early_round(self):
        self.assertEqual(should_continue({}), "continue")

    def test_exact_confidence_boundary(self):
        with patch.object(config, "CONFIDENCE_THRESHOLD", 73):
            self.assertEqual(should_continue({"confidence_score": 72}), "continue")
            self.assertEqual(should_continue({"confidence_score": 73}), "end")

    def test_round_limit_overrides_low_confidence(self):
        with patch.object(config, "MAX_DEBATE_ROUNDS", 3):
            for count in (2, 3, 4):
                with self.subTest(count=count):
                    expected = "end" if count >= 3 else "continue"
                    self.assertEqual(should_continue({"debate_round": count}), expected)
