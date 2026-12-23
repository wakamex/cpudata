import unittest

from passmark import Chip
from var_metric import frontier, measure


def chip(brand, score, price):
    return Chip(None, brand, "x", score, price)


class VarMetricTests(unittest.TestCase):
    def test_the_frontier_keeps_chips_nothing_cheaper_matches(self):
        chips = [chip("AMD", 10, 50), chip("AMD", 12, 50), chip("AMD", 12, 80), chip("AMD", 11, 90), chip("AMD", 20, 100)]
        self.assertEqual([(50, 12), (100, 20)], frontier(chips))

    def test_chips_below_the_first_line_do_not_set_the_market_line(self):
        good = [chip("AMD", 100, 50), chip("AMD", 200, 100), chip("Intel", 310, 150), chip("Intel", 400, 200)]
        junk = [chip("Intel", 5, 60), chip("Intel", 10, 120), chip("AMD", 20, 180)]
        result = measure(good + junk)
        self.assertEqual(good, result["kept"])
        self.assertAlmostEqual(2.02, result["slope"])

    def test_scaling_every_score_leaves_the_shares_alone(self):
        chips = [chip("AMD", 20, 50), chip("AMD", 60, 100), chip("AMD", 70, 200), chip("Intel", 15, 60), chip("Intel", 65, 150), chip("Intel", 90, 250),
                 chip("AMD", 5, 120), chip("Intel", 10, 220)]
        share = lambda var: var["Intel"] / sum(var.values())
        doubled = [one._replace(score=one.score * 2) for one in chips]
        self.assertAlmostEqual(share(measure(chips)["var"]), share(measure(doubled)["var"]))
        self.assertTrue(0 < share(measure(chips)["var"]) < 1)


if __name__ == "__main__":
    unittest.main()
