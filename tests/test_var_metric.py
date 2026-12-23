import unittest

from passmark import Chip
from var_metric import frontier, measure


def chip(brand, score, price):
    return Chip(None, brand, "x", score, price)


BEST = [chip("AMD", 120, 50), chip("AMD", 230, 100), chip("Intel", 340, 150), chip("Intel", 450, 200)]
FAIR = [chip("AMD", 70, 50), chip("AMD", 130, 100), chip("Intel", 190, 150), chip("Intel", 250, 200)]
JUNK = [chip("Intel", 5, 50), chip("Intel", 10, 100), chip("AMD", 15, 150), chip("AMD", 20, 200)]


class VarMetricTests(unittest.TestCase):
    def test_the_frontier_keeps_chips_nothing_cheaper_matches(self):
        chips = [chip("AMD", 10, 50), chip("AMD", 12, 50), chip("AMD", 12, 80), chip("AMD", 11, 90), chip("AMD", 20, 100)]
        self.assertEqual([(50, 12), (100, 20)], frontier(chips))

    def test_two_rounds_throw_out_the_junk_and_the_last_line_is_the_market_line(self):
        result = measure(BEST + FAIR + JUNK)
        self.assertEqual(BEST, result["kept"])
        # The line through the best and fair chips together, not the best alone.
        self.assertAlmostEqual(1.7, result["slope"])
        self.assertAlmostEqual(10, result["intercept"])

    def test_scaling_every_score_leaves_the_shares_alone(self):
        chips = BEST + FAIR + JUNK
        share = lambda var: var["Intel"] / sum(var.values())
        doubled = [one._replace(score=one.score * 2) for one in chips]
        self.assertAlmostEqual(share(measure(chips)["var"]), share(measure(doubled)["var"]))
        self.assertTrue(0 < share(measure(chips)["var"]) < 1)


if __name__ == "__main__":
    unittest.main()
