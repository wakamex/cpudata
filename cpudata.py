# %%
import numpy as np
import pandas as pd
from matplotlib import lines, pyplot as plt
import darkmode_orange
from matplotlib.markers import MarkerStyle
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from pathlib import Path
from datetime import datetime, timezone
import json

from history import add_day
from passmark import EXCLUDED_FAMILIES, LIST_URL, PRICE_RANGE_USD, fetch, in_stock
from snapshots import build_snapshot, write_snapshot
from var_metric import VAR_METHOD, measure

pd.options.display.float_format = '{:,.0f}'.format

# Output directory for GitHub Pages
OUTPUT_DIR = Path("docs")
OUTPUT_DIR.mkdir(exist_ok=True)

def display(df):
    """Print DataFrame nicely."""
    print(df.to_string())

# %%
captured_at = datetime.now(timezone.utc)
analysis_date = captured_at.date().isoformat()
response = fetch()
chips = in_stock(response.text, analysis_date)

snapshot = build_snapshot([{
    "cpu_id": chip.cpu_id,
    "brand": chip.brand,
    "model": chip.model,
    "score": chip.score,
    "price_usd_cents": round(chip.price * 100),
} for chip in chips], LIST_URL, response.content, captured_at)
snapshot_path, snapshot_sha256 = write_snapshot(snapshot, captured_at)
print(f"Snapshot saved: {snapshot_path} ({snapshot_sha256})")

# %% make df
result = measure(chips)
cpu = pd.DataFrame(result["kept"])
cpu["value"] = cpu.score / cpu.price

# %% show df by value
cpu = cpu.sort_values("value", ascending=False)
top10 = cpu.head(10)
display(top10)

# %%
print("total")
cpug = cpu.groupby("brand").agg({"brand": "count", "score": "mean", "price": "mean", "value": "mean"})
display(cpug)

print("top10")
cpug = top10.groupby("brand").agg({"brand": "count", "score": "mean", "price": "mean", "value": "mean"})
display(cpug)

# %%
fig = plt.figure(figsize=(8, 4))
amd = cpu.brand == "AMD"
intel = cpu.brand == "Intel"
plt.scatter(cpu[amd]["price"], cpu[amd]["score"], facecolor="none", edgecolor="red")
plt.scatter(cpu[intel]["price"], cpu[intel]["score"], facecolor="none", edgecolor="blue")

# KNN model
knn = NearestNeighbors(n_neighbors=5)
data = cpu[['price', 'score']].values
knn.fit(data)
# KMeans clustering to determine groups
# Assuming the number of clusters to be 5 as we are choosing 5 nearest neighbors in KNN
kmeans = KMeans(n_clusters=5, random_state=0).fit(data)

# Assigning different colors to different clusters
colors = ['red', 'blue', 'green', 'yellow', 'purple']

for i, center in enumerate(kmeans.cluster_centers_):
    plt.scatter(*center, s=300, marker=MarkerStyle('*'), c=colors[i], alpha=0.5)

# Adding the clusters to the scatter plot
for i in range(len(data)):
    plt.scatter(data[i][0], data[i][1], color=colors[kmeans.labels_[i]])

# Calculate and plot the efficient frontier (Pareto frontier)
# A CPU is Pareto-optimal if no other CPU has both higher score AND lower price
cpu_sorted = cpu.sort_values('price')
frontier_prices = []
frontier_scores = []
max_score = 0
for _, row in cpu_sorted.iterrows():
    if row['score'] > max_score:
        frontier_prices.append(row['price'])
        frontier_scores.append(row['score'])
        max_score = row['score']

plt.plot(frontier_prices, frontier_scores, 'w-', linewidth=2, label='Efficient Frontier')
plt.scatter(frontier_prices, frontier_scores, c='white', s=50, zorder=5, edgecolors='black')
plt.xlabel('Price ($)')
plt.ylabel('Score')
plt.legend()

plt.savefig(OUTPUT_DIR / "clusters.png", dpi=150, bbox_inches='tight')
plt.close()

# pick the highest value item from each cluster
# highest_value = [np.argmax(cpu[cpu.brand == brand].value) for brand in cpu.brand.unique()]

# %% Calculate Value Above Replacement (VAR) for each brand
slope, intercept = result["slope"], result["intercept"]
var_results = result["var"]
frontier_extensions = result["extensions"]
brand_frontiers = {
    brand: {"prices": [price for price, _ in points], "scores": [score for _, score in points]}
    for brand, points in result["frontiers"].items()
}
price_min, price_max = cpu["price"].min(), cpu["price"].max()
print(f"Regression: score = {slope:.2f} * price + {intercept:.2f}")
for brand, var in var_results.items():
    print(f"{brand} VAR: {var:,.0f}")

# %% Plot brand frontiers with regression line
fig = plt.figure(figsize=(10, 6))

# Plot all CPUs by brand
amd_df = cpu[cpu.brand == 'AMD']
intel_df = cpu[cpu.brand == 'Intel']
plt.scatter(amd_df['price'], amd_df['score'], alpha=0.3, c='red', label='AMD CPUs')
plt.scatter(intel_df['price'], intel_df['score'], alpha=0.3, c='blue', label='Intel CPUs')

# Plot regression line through every terminal frontier crossing
plot_price_max = max([
    price_max,
    *(crossing for crossing in frontier_extensions.values() if crossing is not None),
])
reg_x = np.array([price_min, plot_price_max])
reg_y = slope * reg_x + intercept
plt.plot(reg_x, reg_y, 'w--', linewidth=2, label=f'Regression (baseline)')

# Plot brand frontiers
if 'AMD' in brand_frontiers:
    plt.plot(brand_frontiers['AMD']['prices'], brand_frontiers['AMD']['scores'], 'r-', linewidth=2, label=f'AMD Frontier (VAR: {var_results["AMD"]:,.0f})')
    plt.scatter(brand_frontiers['AMD']['prices'], brand_frontiers['AMD']['scores'], c='red', s=60, zorder=5, edgecolors='white')
    crossing = frontier_extensions['AMD']
    if crossing is not None:
        plt.plot(
            [brand_frontiers['AMD']['prices'][-1], crossing],
            [brand_frontiers['AMD']['scores'][-1]] * 2,
            'r--',
            linewidth=2,
        )
if 'Intel' in brand_frontiers:
    plt.plot(brand_frontiers['Intel']['prices'], brand_frontiers['Intel']['scores'], 'b-', linewidth=2, label=f'Intel Frontier (VAR: {var_results["Intel"]:,.0f})')
    plt.scatter(brand_frontiers['Intel']['prices'], brand_frontiers['Intel']['scores'], c='blue', s=60, zorder=5, edgecolors='white')
    crossing = frontier_extensions['Intel']
    if crossing is not None:
        plt.plot(
            [brand_frontiers['Intel']['prices'][-1], crossing],
            [brand_frontiers['Intel']['scores'][-1]] * 2,
            'b--',
            linewidth=2,
        )

plt.xlabel('Price ($)')
plt.ylabel('Score')
plt.legend(loc='lower right')
plt.savefig(OUTPUT_DIR / "var_comparison.png", dpi=150, bbox_inches='tight')
plt.close()

# %% Update history timeseries
today = analysis_date
history = add_day(chips, today)

# %% Generate history chart
if len(history) >= 1:
    fig = plt.figure(figsize=(10, 5))
    dates = [datetime.fromisoformat(h['date']) for h in history]
    shares = [100 * h['intel_var'] / (h['amd_var'] + h['intel_var']) for h in history]

    plt.plot(dates, shares, 'b-', linewidth=2, label='Intel')
    plt.axhline(50, color='gray', linestyle='--')

    plt.xlabel('Date')
    plt.ylabel('Intel share of VAR (%)')
    plt.legend()
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "history.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"History chart generated: {OUTPUT_DIR / 'history.png'}")

# %% Generate HTML report
today = analysis_date

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>CPU Price/Performance Analysis</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; background: #1a1a1a; color: #e0e0e0; }}
        h1, h2 {{ color: #ff9800; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #444; padding: 8px; text-align: left; }}
        th {{ background: #333; color: #ff9800; }}
        tr:nth-child(even) {{ background: #252525; }}
        tr:hover {{ background: #333; }}
        img {{ max-width: 100%; height: auto; margin: 20px 0; border-radius: 8px; }}
        .updated {{ color: #888; font-size: 0.9em; }}
        a {{ color: #ff9800; }}
    </style>
</head>
<body>
    <h1>CPU Price/Performance Analysis</h1>
    <p class="updated">Last updated: {today}</p>

    <h2>Top 10 Best Value CPUs</h2>
    <table>
        <tr><th>Brand</th><th>Model</th><th>Score</th><th>Price</th><th>Value</th></tr>
"""

for _, row in top10.iterrows():
    html += f"        <tr><td>{row['brand']}</td><td>{row['model']}</td><td>{row['score']:,.0f}</td><td>${row['price']:,.0f}</td><td>{row['value']:.2f}</td></tr>\n"

html += """    </table>

    <h2>Brand Summary (Best Value CPUs)</h2>
    <table>
        <tr><th>Brand</th><th>Count</th><th>Avg Score</th><th>Avg Price</th><th>Avg Value</th></tr>
"""

cpug = cpu.groupby("brand").agg({"brand": "count", "score": "mean", "price": "mean", "value": "mean"})
for brand, row in cpug.iterrows():
    html += f"        <tr><td>{brand}</td><td>{row['brand']:.0f}</td><td>{row['score']:,.0f}</td><td>${row['price']:,.0f}</td><td>{row['value']:.2f}</td></tr>\n"

html += """    </table>

    <h2>Price vs Performance</h2>
    <p>CPUs clustered by price/performance. The white line shows the efficient frontier — Pareto-optimal CPUs where you can't get better performance without paying more.</p>
    <img src="clusters.png" alt="CPU Clusters">

    <p>Data source: <a href="https://www.cpubenchmark.net/cpu-list/all">PassMark CPU Benchmark</a></p>
</body>
</html>
"""

(OUTPUT_DIR / "index.html").write_text(html)
print(f"Report generated: {OUTPUT_DIR / 'index.html'}")

# %% Generate JSON for client-side rendering
brands_data = [{"brand": brand, "count": int(row["brand"]), "score": row["score"], "price": row["price"], "value": row["value"]} for brand, row in cpug.iterrows()]
data = {
    "updated": today,
    "top10": top10[["brand", "model", "score", "price", "value"]].to_dict(orient="records"),
    "brands": brands_data,
    "frontier": [{"price": p, "score": s} for p, s in zip(frontier_prices, frontier_scores)],
    "var": var_results,
    "var_method": VAR_METHOD,
    "brand_frontiers": {brand: [{"price": p, "score": s} for p, s in zip(f['prices'], f['scores'])] for brand, f in brand_frontiers.items()},
    "frontier_extensions": frontier_extensions,
    "regression": {"slope": slope, "intercept": intercept},
    "snapshot": {
        "path": snapshot_path.as_posix(),
        "sha256": snapshot_sha256,
    },
    "analysis": {
        "captured_at": snapshot["captured_at"],
        "metric": VAR_METHOD,
        "var_brands": ["AMD", "Intel"],
        "regression_brands": sorted(cpu["brand"].unique().tolist()),
        "excluded_families": EXCLUDED_FAMILIES,
        "price_range_usd": PRICE_RANGE_USD,
        "chips_in_stock": len(chips),
        "regression_input_count": len(cpu),
        "regression_input_cpu_ids": sorted(cpu["cpu_id"].astype(int).tolist()),
    },
    "history": history,
}
(OUTPUT_DIR / "data.json").write_text(json.dumps(data, indent=2))
print(f"JSON generated: {OUTPUT_DIR / 'data.json'}")

# %%
