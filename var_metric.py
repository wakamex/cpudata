from scipy.stats import linregress

from passmark import BRANDS

VAR_METHOD = "two-cutoff-frontier-v7"
# A third round leaves about 14 chips, too few to compare two brands.
CUTOFFS = 2


def frontier(chips):
    """Return the (price, score) points of the chips that nothing cheaper matches."""
    points = []
    for price, score in sorted((chip.price, chip.score) for chip in chips):
        if points and score > points[-1][1] and price == points[-1][0]:
            points[-1] = (price, score)
        elif not points or score > points[-1][1]:
            points.append((price, score))
    return points


def fit_line(chips):
    fit = linregress([chip.price for chip in chips], [chip.score for chip in chips])
    return float(fit.slope), float(fit.intercept)


def measure(chips):
    """Score each brand by the area where its frontier runs above the market line.

    Stores list plenty of cheap and overpriced chips that nobody should buy. Each round fits a line to the chips and
    throws out the ones below it, and the last of those lines is the market line, so every chip left is above it.
    Fitting it again to the winners would put the bar above nearly everything one of the brands sells.
    """
    kept = chips
    for _ in range(CUTOFFS):
        slope, intercept = line = fit_line(kept)
        kept = [chip for chip in kept if chip.score >= slope * chip.price + intercept]
    frontiers = {brand: frontier([chip for chip in kept if chip.brand == brand]) for brand in BRANDS}
    return {
        "kept": kept,
        "slope": line[0],
        "intercept": line[1],
        "frontiers": frontiers,
        "extensions": {brand: terminal_crossing(*points[-1], *line) for brand, points in frontiers.items()},
        "var": {brand: calc_auc_above_regression(*zip(*points), *line) for brand, points in frontiers.items()},
    }


def terminal_crossing(last_price, last_score, slope, intercept):
    """Return where a rising regression crosses the final frontier plateau."""
    last_price = float(last_price)
    last_score = float(last_score)
    slope = float(slope)
    intercept = float(intercept)
    if slope <= 0:
        return None

    crossing = (last_score - intercept) / slope
    return crossing if crossing > last_price else None


def _positive_segment_area(p1, score1, p2, score2, slope, intercept):
    """Integrate the positive gap between two linear segments."""
    height1 = score1 - (slope * p1 + intercept)
    height2 = score2 - (slope * p2 + intercept)

    if height1 <= 0 and height2 <= 0:
        return 0.0
    if height1 >= 0 and height2 >= 0:
        return (p2 - p1) * (height1 + height2) / 2

    crossing = p1 + (p2 - p1) * -height1 / (height2 - height1)
    if height1 > 0:
        return (crossing - p1) * height1 / 2
    return (p2 - crossing) * height2 / 2


def calc_auc_above_regression(frontier_prices, frontier_scores, slope, intercept):
    """Calculate the closed area where a frontier is above the regression.

    The observed frontier is piecewise linear. Its final score is extended
    horizontally until the rising regression catches it, closing the region.
    """
    slope = float(slope)
    intercept = float(intercept)
    points = [(float(price), float(score)) for price, score in zip(frontier_prices, frontier_scores)]
    if len(points) < 2:
        return 0.0

    total_area = sum(
        _positive_segment_area(p1, s1, p2, s2, slope, intercept)
        for (p1, s1), (p2, s2) in zip(points, points[1:])
    )

    last_price, last_score = points[-1]
    crossing = terminal_crossing(last_price, last_score, slope, intercept)
    if crossing is not None:
        total_area += _positive_segment_area(
            last_price,
            last_score,
            crossing,
            last_score,
            slope,
            intercept,
        )

    return total_area
