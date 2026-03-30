import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ── Load dataset ──────────────────────────────────────────────────────────────
housing = pd.read_csv("https://raw.githubusercontent.com/nyandwi/public_datasets/master/housing.csv")

os.makedirs("outputs", exist_ok=True)

print("=" * 60)
print("HOUSE PRICE – EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# ── Shape & dtypes ────────────────────────────────────────────────────────────
print(f"\nShape: {housing.shape[0]} rows × {housing.shape[1]} columns\n")
print("Column dtypes:")
print(housing.dtypes)

# ── First look ────────────────────────────────────────────────────────────────
print("\nFirst 5 rows:")
print(housing.head())

# ── Summary statistics ────────────────────────────────────────────────────────
print("\nSummary statistics:")
print(housing.describe())

# ── Missing values ────────────────────────────────────────────────────────────
missing = housing.isnull().sum()
missing_pct = (missing / len(housing) * 100).round(2)
missing_df = pd.DataFrame({"missing": missing, "pct": missing_pct})
missing_df = missing_df[missing_df["missing"] > 0]
print("\nMissing values:")
print(missing_df if not missing_df.empty else "  None")

# ── Value counts for categorical column ──────────────────────────────────────
if "ocean_proximity" in housing.columns:
    print("\nocean_proximity value counts:")
    print(housing["ocean_proximity"].value_counts())

# ── Correlation matrix ────────────────────────────────────────────────────────
num_cols = housing.select_dtypes(include="number").columns
corr = housing[num_cols].corr()
print("\nCorrelation with median_house_value:")
if "median_house_value" in corr:
    print(corr["median_house_value"].sort_values(ascending=False))

# ── Plot 1: Distribution of median_house_value ───────────────────────────────
plt.figure(figsize=(8, 4))
sns.histplot(housing["median_house_value"].dropna(), bins=50, kde=True, color="steelblue")
plt.title("Distribution of Median House Value")
plt.xlabel("Median House Value ($)")
plt.tight_layout()
plt.savefig("outputs/dist_median_house_value.png", dpi=150)
plt.close()
print("\nSaved: outputs/dist_median_house_value.png")

# ── Plot 2: Correlation heatmap ───────────────────────────────────────────────
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png", dpi=150)
plt.close()
print("Saved: outputs/correlation_heatmap.png")

# ── Plot 3: Geo scatter – price by location ──────────────────────────────────
if {"latitude", "longitude", "median_house_value"}.issubset(housing.columns):
    plt.figure(figsize=(10, 7))
    sc = plt.scatter(
        housing["longitude"], housing["latitude"],
        c=housing["median_house_value"],
        cmap="plasma", alpha=0.4, s=5,
    )
    plt.colorbar(sc, label="Median House Value ($)")
    plt.title("Geographic Distribution of House Prices")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.tight_layout()
    plt.savefig("outputs/geo_price_map.png", dpi=150)
    plt.close()
    print("Saved: outputs/geo_price_map.png")

# ── Plot 4: Median income vs house value ─────────────────────────────────────
if {"median_income", "median_house_value"}.issubset(housing.columns):
    plt.figure(figsize=(8, 5))
    plt.scatter(
        housing["median_income"], housing["median_house_value"],
        alpha=0.2, s=5, color="darkorange",
    )
    plt.title("Median Income vs Median House Value")
    plt.xlabel("Median Income (tens of thousands $)")
    plt.ylabel("Median House Value ($)")
    plt.tight_layout()
    plt.savefig("outputs/income_vs_value.png", dpi=150)
    plt.close()
    print("Saved: outputs/income_vs_value.png")

# ── Plot 5: Box plot by ocean proximity ──────────────────────────────────────
if "ocean_proximity" in housing.columns:
    plt.figure(figsize=(10, 5))
    order = (
        housing.groupby("ocean_proximity")["median_house_value"]
        .median()
        .sort_values(ascending=False)
        .index
    )
    sns.boxplot(
        data=housing, x="ocean_proximity", y="median_house_value",
        order=order, palette="Set2",
    )
    plt.title("House Value by Ocean Proximity")
    plt.xlabel("Ocean Proximity")
    plt.ylabel("Median House Value ($)")
    plt.tight_layout()
    plt.savefig("outputs/boxplot_ocean_proximity.png", dpi=150)
    plt.close()
    print("Saved: outputs/boxplot_ocean_proximity.png")

print("\nEDA complete. All plots saved to outputs/")
