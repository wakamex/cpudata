import unittest

from passmark import Chip
from var_metric import frontier, measure


def chip(brand, score, price):
    return Chip(None, brand, "x", score, price)


class VarMetricTests(unittest.TestCase):
    def test_the_frontier_keeps_chips_nothing_cheaper_matches(self):
        chips = [chip("AMD", 10, 50), chip("AMD", 12, 50), chip("AMD", 12, 80), chip("AMD", 11, 90), chip("AMD", 20, 100)]
        self.assertEqual([(50, 12), (100, 20)], frontier(chips))

    def test_scaling_every_score_leaves_the_shares_alone(self):
        chips = [chip("AMD", 10, 50), chip("AMD", 30, 100), chip("AMD", 33, 300), chip("Intel", 12, 60), chip("Intel", 20, 150), chip("Intel", 40, 250)]
        share = lambda var: var["Intel"] / sum(var.values())
        doubled = [one._replace(score=one.score * 2) for one in chips]
        self.assertAlmostEqual(share(measure(chips)["var"]), share(measure(doubled)["var"]))
        self.assertTrue(0 < share(measure(chips)["var"]) < 1)


if __name__ == "__main__":
    unittest.main()
