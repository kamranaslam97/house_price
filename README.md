# House Price – Exploratory Data Analysis

Basic EDA on the California Housing dataset (20,640 records, 10 features).

**Dataset source:** [nyandwi/public_datasets](https://raw.githubusercontent.com/nyandwi/public_datasets/master/housing.csv)

## Setup

```bash
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python eda.py
```

Plots are saved to `outputs/`.

## Key findings

| Feature | Correlation with median_house_value |
|---|---|
| median_income | **0.69** (strongest predictor) |
| housing_median_age | 0.11 |
| latitude | -0.14 |
| longitude | -0.05 |

- **Missing data:** `total_bedrooms` has 207 missing values (1%).
- **Price cap:** values are capped at $500,001 — worth noting for modelling.
- **Geography matters:** coastal areas (NEAR BAY, NEAR OCEAN) command significantly higher prices.

## Outputs

| Plot | Description |
|---|---|
| `dist_median_house_value.png` | Distribution of target variable |
| `correlation_heatmap.png` | Feature correlation matrix |
| `geo_price_map.png` | Geographic price map |
| `income_vs_value.png` | Median income vs house value scatter |
| `boxplot_ocean_proximity.png` | Price by ocean proximity category |
