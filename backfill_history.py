"""Recalculate the history with the current method, from the day the saved snapshots have no more gaps.

Earlier days keep the values and the method they were published with, so the history changes method once.
"""

import json
from pathlib import Path

from scipy.stats import linregress

from var_metric import VAR_METHOD, calc_auc_above_regression, mainstream


HISTORY_FILE = Path("docs/history.json")
SNAPSHOT_DIR = Path("data/snapshots")
# cpudata.py prunes a larger set before fitting, which this script does not reproduce.
PRUNING_STOP_COUNT = 50


def frontier(chips):
    """Return the (price, score) points no cheaper chip matches."""
    points = []
    for price, score in sorted(chips, key=lambda chip: chip[0]):
        if not points or score > points[-1][1]:
            points.append((price, score))
    return points


def calculate_entry(date, observations):
    rows = mainstream(observations)
    if len(rows) > PRUNING_STOP_COUNT:
        raise ValueError(f"{date} has {len(rows)} chips, which cpudata.py would prune before fitting")
    chips = [(row["brand"], row["price_usd_cents"] / 100, row["score"]) for row in rows]
    fit = linregress([price for _, price, _ in chips], [score for _, _, score in chips])
    values = {}
    for brand in ("AMD", "Intel"):
        points = frontier([(price, score) for name, price, score in chips if name == brand])
        values[brand] = calc_auc_above_regression(
            [price for price, _ in points], [score for _, score in points], fit.slope, fit.intercept
        )
    return {"date": date, "amd_var": values["AMD"], "intel_var": values["Intel"], "method": VAR_METHOD}


def main():
    history = {entry["date"]: entry for entry in json.loads(HISTORY_FILE.read_text())}
    # Paths sort by capture time, so the last snapshot of a day wins, as it does when the daily run repeats.
    snapshots = {path.name[:10]: path for path in sorted(SNAPSHOT_DIR.rglob("*.json"))}
    last_gap = max((date for date in history if date not in snapshots), default="")
    dates = [date for date in snapshots if date > last_gap]
    for date in dates:
        history[date] = calculate_entry(date, json.loads(snapshots[date].read_text())["observations"])
    HISTORY_FILE.write_text(json.dumps([history[date] for date in sorted(history)], indent=2) + "\n")
    print(f"Recalculated {len(dates)} of {len(history)} entries in {HISTORY_FILE}")


if __name__ == "__main__":
    main()
