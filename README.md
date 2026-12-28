# E-commerce Product Segmentation

A college-level ML project: K-means clustering groups e-commerce products by
market position. Trained in Python with scikit-learn; the browser runs the
already-trained clustering — no backend, no database, no login, no Python
on Netlify.

## Result (all 500 products)

| Metric | Value |
|---|---|
| Silhouette score | 0.4976 |
| Segments | 4 |
| Cluster 0 (Mid-Range Steady Sellers) | 130 products |
| Cluster 1 (Premium Niche Products) | 124 products |
| Cluster 2 (Budget Low-Rated Clearance) | 127 products |
| Cluster 3 (Budget Bestsellers) | 119 products |

Algorithm: `StandardScaler + KMeans(n_clusters=4, random_state=42, n_init=10)`.
Every number, the cluster centers, and the segment profiles are written by
`ml/train.py` — nothing is typed in by hand. Segment names are generated
from each cluster's own real averages relative to the dataset overall
average (see `name_cluster()` in `ml/train.py`) — not invented labels.

## About the dataset

`ml/products.csv` / `public/products.csv` — 500 products. It's
**generated** (`ml/make_dataset.py`, seed 42) rather than a public dataset,
because this environment has no internet access. Four loosely distinct
underlying market positions (budget bestsellers, premium niche items,
mid-range popular products, low-rated clearance stock) were used to
generate plausible price/rating/reviews/sales/discount combinations plus
noise — K-Means itself is never told about these groups and discovers its
own 4 clusters purely from the raw numbers. This gives the clustering real
structure to find (silhouette 0.50, a well-separated result), so the
training run is genuine. Swap in a real product dataset with the same 5
columns and rerun `train.py` if you have one; nothing else changes.

| Column | Meaning |
|---|---|
| price | Product price, $ |
| rating | Average customer rating, 1–5 |
| reviews | Number of reviews |
| sales | Units sold |
| discount | Current discount, % |

## Browser clustering

`src/ml/model.js` applies `(x - mean) / scale` from the fitted
`StandardScaler`, then finds the nearest of the 4 fitted cluster centers by
squared Euclidean distance in that scaled space — exactly what
`StandardScaler.transform` followed by `KMeans.predict` does. This is
K-Means running in the browser, using the centers trained in Python.
Verified against `model.predict()` on all 500 rows of the source CSV:
**500/500 exact cluster match**. The sample product ($20, 4.2★, 850
reviews, 2,300 sales, 25% discount) is assigned to **Cluster 3 (Budget
Bestsellers)** in both Python and this app.

## Retraining

```bash
pip install pandas scikit-learn numpy
python ml/make_dataset.py   # writes ml/products.csv
python ml/train.py          # writes src/ml/model.json
```

## Running

```bash
npm install
npm run build     # output in dist/
npm run dev
```

## Netlify

- Build command: `npm run build`
- Publish directory: `dist`

`netlify.toml` sets both plus an SPA redirect.

## Pages

1. **Dashboard** — total products, average price, average rating, 4 segments (pie chart), sales vs. price scatter
2. **Dataset** — first 50 rows, search, basic statistics, CSV download
3. **Segmentation** — all 5 inputs, cluster number, segment name, segment averages
4. **Analysis** — cluster sizes, average values, price vs. sales chart, segment comparison

## Structure

```
product-segmentation/
├── public/
│   └── products.csv
├── ml/
│   ├── make_dataset.py   synthetic dataset generator (offline only)
│   └── train.py           training + JSON export (offline only)
├── src/
│   ├── ml/
│   │   ├── model.js       browser-side scale + nearest-center assignment
│   │   └── model.json     scaler stats, cluster centers, profiles, real metrics
│   ├── pages/
│   │   ├── Dashboard.jsx
│   │   ├── Dataset.jsx
│   │   ├── Segmentation.jsx
│   │   └── Analysis.jsx
│   ├── App.jsx
│   └── main.jsx
├── package.json
├── netlify.toml
└── README.md
```
