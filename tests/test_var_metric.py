import unittest

from var_metric import MAX_PRICE_USD, mainstream


def chip(model, usd):
    return {"name": model, "model": model, "price_usd_cents": None if usd is None else usd * 100}


class MainstreamTest(unittest.TestCase):
    def test_leaves_out_workstation_server_and_unpriced_chips(self):
        rows = [chip("Ryzen 9 9950X3D", 579), chip("Ryzen Threadripper PRO 9955WX", 1549), chip("EPYC 4585PX", 700),
                chip("Xeon w5-2465X", 900), chip("Ryzen 9 9850HX", None)]
        self.assertEqual([row["model"] for row in mainstream(rows)], ["Ryzen 9 9950X3D"])

    def test_a_dear_chip_of_an_unknown_family_stops_the_run(self):
        self.assertEqual(len(mainstream([chip("Ryzen 9", MAX_PRICE_USD)])), 1)
        with self.assertRaisesRegex(ValueError, "Bigchip 1"):
            mainstream([chip("Bigchip 1", MAX_PRICE_USD + 1)])


if __name__ == "__main__":
    unittest.main()
