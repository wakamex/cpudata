"""Read PassMark's full chip list, live or from a saved copy."""

import html
import re
from typing import NamedTuple

import requests

LIST_URL = "https://www.cpubenchmark.net/cpu-list/all"
BRANDS = ("AMD", "Intel")
# Outside this range a price is a mistake, like the Core i9-12900KF at $3 in August 2022, or a collector's.
PRICE_RANGE_USD = (20, 1500)
# Buyers of workstation (HEDT) and server chips pay for memory channels and PCIe lanes that the score does not measure.
EXCLUDED_FAMILIES = ("Threadripper", "EPYC", "Xeon", "Opteron")
# The list covers every kind of chip without saying which is which, so laptop, server and embedded ones go by name.
NOT_DESKTOP = re.compile(
    "|".join(EXCLUDED_FAMILIES)
    + r"|Mobile|Embedded|Itanium|Atom|Turion|Pentium M|Core Duo|Ryzen (AI|Z)|\bPRO\b"
    r"|\d(M|MQ|MX|QM|XM|LM|UM|LE|QE|ME|EQ|TE|UE|UL|H|HE|HF|HK|HL|HQ|HS|HX|U|V|Y|G\d)\b|\d[A-Z]*E\b"
)
ROW = re.compile(r"(?is)<tr\b.*?(?=<tr\b|</table)")
CELL = re.compile(r"(?is)<td\b[^>]*>(.*?)(?=<td\b|</td|$)")
CHIP_LINK = re.compile(r"cpu(?:_lookup)?\.php\?(?:[^\"']*?\bid=(\d+))?")
PRICE = re.compile(r"\$([\d,]+(?:\.\d+)?)(\**)")


class Chip(NamedTuple):
    # The first lists, from 2011, have no IDs.
    cpu_id: int | None
    brand: str
    model: str
    score: int
    price: float


def fetch():
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    response = requests.get(LIST_URL, headers=headers, timeout=60)
    response.raise_for_status()
    return response


def in_stock(page, date):
    """Return the mainstream desktop chips, of any age, that a store was selling when the page was saved."""
    # A star marks the last price seen for a chip no store has. Until October 2012 that took two; one meant for sale.
    last_seen = "**" if date < "2012-10-30" else "*"
    chips = {}
    for row in ROW.findall(page):
        link = CHIP_LINK.search(row)
        cells = [" ".join(html.unescape(re.sub(r"<[^>]+>", " ", cell)).split()) for cell in CELL.findall(row)]
        if not link or len(cells) < 5:
            continue
        brand, _, model = cells[0].split(" @")[0].partition(" ")
        price, score = PRICE.search(cells[-1]), cells[1].replace(",", "")
        if brand not in BRANDS or not price or price[2] == last_seen or not score.isdigit() or NOT_DESKTOP.search(model):
            continue
        usd = float(price[1].replace(",", ""))
        if PRICE_RANGE_USD[0] <= usd <= PRICE_RANGE_USD[1]:
            chips[cells[0]] = Chip(int(link[1]) if link[1] else None, brand, model, int(score), usd)
    if len(chips) < 50:
        raise ValueError(f"{date}: only {len(chips)} chips for sale, so the page layout has probably changed")
    return list(chips.values())
