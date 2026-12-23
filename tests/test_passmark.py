import unittest

from passmark import PRICE_RANGE_USD, in_stock


def row(name, score, price):
    return (f'<tr id="cpu1"><td><a href="cpu_lookup.php?cpu=x&amp;id=1">{name}</a></td><td>{score}</td>'
            f"<td>1</td><td>2.0</td><td>{price}</td></tr>")


def models(page, date="2026-12-04"):
    """Return the models counted on a page, padded to a believable number of chips."""
    padding = "".join(row(f"AMD Filler {i}", "1", "$100") for i in range(50))
    return [chip.model for chip in in_stock(page + padding + "</table>", date) if not chip.model.startswith("Filler")]


class InStockTests(unittest.TestCase):
    def test_leaves_out_intel_core_chips_for_workstation_sockets(self):
        workstation = ["Core i7 920", "Core i7 X 980", "Core i7-3960X", "Core i7-5820K", "Core i7-6900K", "Core i5-7640X",
                       "Core i9-7900X", "Core i9-9980XE", "Core i9-10900X"]
        desktop = ["Core i7-860", "Core i7-2600K", "Core i7-3770K", "Core i7-4790K", "Core i9-9900K", "Core i5-9400F",
                   "Core i9-10900K", "Core i9-14900KS", "Core2 Extreme X9650", "Core Ultra 9 285K"]
        page = "".join(row(f"Intel {name}", "10,000", "$200.00") for name in workstation + desktop)
        self.assertEqual(desktop, models(page))

    def test_reads_a_row(self):
        padding = "".join(row(f"AMD Filler {i}", "1", "$100") for i in range(50))
        page = row("Intel Core i7-3770K @ 3.50GHz", "9,608", "$1,308.47") + padding + "</table>"
        self.assertEqual((1, "Intel", "Core i7-3770K", 9608, 1308.47), in_stock(page, "2013-06-02")[0])

    def test_reads_a_row_from_2011_without_an_id(self):
        old = ("<TR><TD><A HREF='cpu_lookup.php?cpu=AMD+FX-8150'>AMD FX-8150</a></TD><TD>8000</TD><TD>1</TD><TD>2</TD>"
               "<TD> <A HREF='cpu.php?cpu=AMD+FX-8150#price'>$200.00*</a></TD></TR>")
        self.assertEqual(["FX-8150"], models(old, "2011-11-02"))

    def test_a_price_outside_the_range_does_not_count(self):
        low, high = PRICE_RANGE_USD
        page = row("Intel A", "9", f"${low - 1}") + row("Intel B", "9", f"${low}") + row("Intel C", "9", f"${high}") + row("Intel D", "9", f"${high + 1}")
        self.assertEqual(["B", "C"], models(page))

    def test_a_page_with_too_few_chips_stops_the_run(self):
        with self.assertRaisesRegex(ValueError, "only 1 chips"):
            in_stock(row("AMD Ryzen 5 3600", "17,000", "$90.00") + "</table>", "2026-12-04")

    def test_a_chip_no_store_has_does_not_count(self):
        page = row("AMD Ryzen 5 3600", "17,000", "$90.00*") + row("AMD Ryzen 7 3700X", "22,000", "NA")
        self.assertEqual([], models(page))

    def test_one_star_meant_for_sale_until_october_2012(self):
        page = row("AMD FX-8150", "8,000", "$200.00*") + row("AMD FX-6100", "5,000", "$150.00**")
        self.assertEqual(["FX-8150"], models(page, "2012-10-02"))
        self.assertEqual([], models(row("AMD FX-8150", "8,000", "$200.00*"), "2012-11-01"))

    def test_leaves_out_laptop_server_and_workstation_chips(self):
        names = ["Intel Core i7-4700MQ", "AMD Ryzen 7 5800H", "Intel Xeon E5-2670", "AMD Ryzen Threadripper 3960X",
                 "Intel Core Ultra 7 270HX Plus", "Intel Core i7-1165G7", "Intel Core i9-14901E", "Intel Core i5-1350PE",
                 "Intel Core Ultra 7 270K Plus", "AMD Ryzen 7 8700G"]
        page = "".join(row(name, "10,000", "$200.00") for name in names)
        self.assertEqual(["Core Ultra 7 270K Plus", "Ryzen 7 8700G"], models(page))


if __name__ == "__main__":
    unittest.main()
