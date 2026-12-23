"""Keep the two histories in docs, which run monthly from June 2011 and are rebuilt from saved copies of PassMark's list.

history.json has each brand's value above replacement, and the daily run adds a day at a time to it.
budget_history.json has each brand's fastest chip within a few budgets, and the daily run adds each new month to it.

Usage: history.py FOLDER, holding the saved copies as YYYYMMDD*.html. Days added by the daily run are kept.
"""

import json
import sys
from pathlib import Path

from passmark import BRANDS, in_stock
from var_metric import VAR_METHOD, measure

SCORES = Path("docs/history.json")
BUDGET_WINNERS = Path("docs/budget_history.json")
BUDGETS = (150, 300, 500)


def score_entry(chips, date):
    var = measure(chips)["var"]
    return {"date": date, "amd_var": var["AMD"], "intel_var": var["Intel"], "method": VAR_METHOD}


def budget_entry(chips, date):
    """Return the best chip per budget and brand. On a tied score, the cheaper chip wins."""
    best = {}
    for budget in BUDGETS:
        best[str(budget)] = {}
        for brand in BRANDS:
            within = [chip for chip in chips if chip.brand == brand and chip.price <= budget]
            if within:
                chip = max(within, key=lambda chip: (chip.score, -chip.price))
                best[str(budget)][brand] = {"model": chip.model, "score": chip.score, "price": chip.price}
    return {"date": date, "best": best}


def frozen(chips, previous):
    """Whether no price moved since the month before, which means PassMark's price feed had stopped."""
    prices, before = ({(chip.brand, chip.model): chip.price for chip in month} for month in (chips, previous))
    shared = prices.keys() & before.keys()
    return bool(shared) and all(prices[key] == before[key] for key in shared)


def load(path):
    """Return entries scored with the current method, since other methods do not compare."""
    entries = json.loads(path.read_text()) if path.exists() else []
    return [entry for entry in entries if entry.get("method", VAR_METHOD) == VAR_METHOD]


def save(path, entries):
    lines = ",\n".join(json.dumps(entry) for entry in sorted(entries, key=lambda entry: entry["date"]))
    path.write_text(f"[\n{lines}\n]\n")


def add_day(chips, date):
    """Record the day's scores, replacing an earlier run's, and return the whole history."""
    scores = [entry for entry in load(SCORES) if entry["date"] != date] + [score_entry(chips, date)]
    save(SCORES, scores)
    winners = load(BUDGET_WINNERS)
    if not any(entry["date"][:7] == date[:7] for entry in winners):
        save(BUDGET_WINNERS, [*winners, budget_entry(chips, date)])
    return scores


def rebuild(folder):
    pages = {}
    for path in sorted(Path(folder).glob("*.html")):
        pages.setdefault(path.name[:6], path)
    scores, winners, previous = [], [], []
    for month, path in pages.items():
        # PassMark's list had no prices before June 2011.
        if month < "201106":
            continue
        date = f"{path.name[:4]}-{path.name[4:6]}-{path.name[6:8]}"
        try:
            chips = in_stock(path.read_text(errors="replace"), date)
        except ValueError as error:
            # April 2019, when PassMark's list had lost most of its prices.
            print(f"Left out {error}")
            continue
        # This leaves out August 2023 to May 2024.
        if not frozen(chips, previous):
            scores.append(score_entry(chips, date))
            winners.append(budget_entry(chips, date))
        previous = chips
    last = scores[-1]["date"]
    save(SCORES, scores + [entry for entry in load(SCORES) if entry["date"] > last])
    save(BUDGET_WINNERS, winners + [entry for entry in load(BUDGET_WINNERS) if entry["date"][:7] > last[:7]])


if __name__ == "__main__":
    rebuild(sys.argv[1])
