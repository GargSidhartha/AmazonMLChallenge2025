from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


DATA_PATH = Path(__file__).resolve().parent / "dataset" / "train_processed.csv"
MIN_GROUP_SIZE = 10


def load_data() -> pd.DataFrame:
	df = pd.read_csv(
		DATA_PATH,
		usecols=["Value", "Unit", "price", "log_price"],
		dtype={"Value": "string", "Unit": "string"},
	)
	df["price"] = pd.to_numeric(df["price"], errors="coerce")
	df["log_price"] = pd.to_numeric(df["log_price"], errors="coerce")
	df = df.dropna(subset=["price", "Unit"])
	df["Unit"] = df["Unit"].str.strip()
	df = df[df["Unit"] != ""]

	if df["log_price"].isna().any():
		df.loc[df["price"] > 0, "log_price"] = np.log(df.loc[df["price"] > 0, "price"])

	df["Value_numeric"] = pd.to_numeric(df["Value"], errors="coerce")
	df = df[df["Value_numeric"].isna() | (df["Value_numeric"] <= 300)]
	df["Value_label"] = df["Value"].fillna("Unknown")
	return df


def correlation_by_unit(df: pd.DataFrame, target: str) -> pd.Series:
	target_df = df.dropna(subset=[target])
	if target_df.empty:
		return pd.Series(dtype=float)
	unit_dummies = pd.get_dummies(target_df["Unit"], drop_first=False)
	correlations = unit_dummies.apply(lambda col: target_df[target].corr(col))
	return correlations.dropna().sort_values()


def correlation_within_units(df: pd.DataFrame, target: str) -> pd.Series:
	correlations = {}
	df_numeric = df.dropna(subset=["Value_numeric", target])
	for unit, group in df_numeric.groupby("Unit"):
		if len(group) < MIN_GROUP_SIZE:
			continue
		if group["Value_numeric"].nunique() < 2 or group[target].nunique() < 2:
			continue
		correlations[unit] = group[target].corr(group["Value_numeric"])
	return pd.Series(correlations).sort_values()


def correlation_by_unit_value_pair(df: pd.DataFrame, target: str) -> pd.Series:
	target_df = df.dropna(subset=[target])
	if target_df.empty:
		return pd.Series(dtype=float)

	pairs = (target_df["Value_label"].astype(str) + " " + target_df["Unit"]).str.strip()
	pair_counts = pairs.value_counts()
	valid_pairs = pair_counts[pair_counts >= MIN_GROUP_SIZE].index
	if valid_pairs.empty:
		return pd.Series(dtype=float)

	pair_dummies = pd.get_dummies(pairs)
	pair_dummies = pair_dummies.loc[:, valid_pairs]
	correlations = pair_dummies.apply(lambda col: target_df[target].corr(col))
	return correlations.dropna().sort_values()


def plot_histograms(df: pd.DataFrame) -> None:
	sns.set_theme(style="whitegrid")

	fig, axes = plt.subplots(1, 2, figsize=(12, 5))
	sns.histplot(df["price"].dropna(), kde=True, ax=axes[0], color="#4C72B0")
	axes[0].set_title("Price Distribution")
	axes[0].set_xlabel("Price")

	sns.histplot(df["log_price"].dropna(), kde=True, ax=axes[1], color="#55A868")
	axes[1].set_title("log(Price) Distribution")
	axes[1].set_xlabel("log(Price)")

	plt.tight_layout()
	plt.show()


def check_simpsons_paradox(df: pd.DataFrame, target: str, target_label: str, threshold: float = 0.05) -> None:
	df_numeric = df.dropna(subset=["Value_numeric", target])
	if df_numeric.empty or df_numeric["Value_numeric"].nunique() < 2:
		print(f"Insufficient numeric data to evaluate Simpson's paradox for {target_label}.")
		return

	overall_corr = df_numeric[target].corr(df_numeric["Value_numeric"])
	per_unit = correlation_within_units(df, target)
	if per_unit.empty:
		print(f"No per-unit correlations available to assess Simpson's paradox for {target_label}.")
		return

	conflicting = per_unit[per_unit.notna()]
	if overall_corr > threshold:
		conflicting = per_unit[per_unit < -threshold]
	elif overall_corr < -threshold:
		conflicting = per_unit[per_unit > threshold]
	else:
		conflicting = pd.Series(dtype=float)

	print(f"\nSimpson's paradox check for {target_label}:")
	print(f"Overall correlation: {overall_corr:.3f}")
	if conflicting.empty:
		print("No strong evidence of Simpson's paradox (group correlations align with overall trend).")
	else:
		print("Potential Simpson's paradox detected. Conflicting group correlations:")
		summary = (
			df_numeric.groupby("Unit")
			.size()
			.rename("count")
			.to_frame()
			.join(per_unit.rename("correlation"))
			.loc[conflicting.index]
			.sort_values("correlation")
		)
		with pd.option_context("display.max_rows", None, "display.max_columns", None):
			print(summary)


def plot_correlations(df: pd.DataFrame, target: str, target_label: str) -> None:
	sns.set_theme(style="whitegrid")

	df_numeric = df.dropna(subset=["Value_numeric", target])
	if not df_numeric.empty and df_numeric["Value_numeric"].nunique() > 1:
		overall_corr = df_numeric[target].corr(df_numeric["Value_numeric"])

		fig, ax = plt.subplots(figsize=(8, 6))
		sns.scatterplot(
			data=df_numeric,
			x="Value_numeric",
			y=target,
			hue="Unit",
			ax=ax,
			alpha=0.6,
			legend=False,
		)
		sns.regplot(
			data=df_numeric,
			x="Value_numeric",
			y=target,
			scatter=False,
			ax=ax,
			color="black",
		)
		ax.set_title(f"{target_label} vs Value (Pearson r = {overall_corr:.2f})")
		ax.set_xlabel("Value")
		ax.set_ylabel(target_label)
		plt.tight_layout()

	unit_corr = correlation_by_unit(df, target)
	if not unit_corr.empty:
		plt.figure(figsize=(8, max(4, 0.3 * len(unit_corr) + 2)))
		sns.barplot(x=unit_corr.values, y=unit_corr.index, orient="h", palette="coolwarm")
		plt.title(f"Correlation between {target_label} and Unit Categories")
		plt.xlabel("Pearson Correlation")
		plt.ylabel("Unit")
		plt.tight_layout()

	unit_value_corr = correlation_within_units(df, target)
	if not unit_value_corr.empty:
		plt.figure(figsize=(8, max(4, 0.3 * len(unit_value_corr) + 2)))
		sns.barplot(x=unit_value_corr.values, y=unit_value_corr.index, orient="h", palette="viridis")
		plt.title(f"Correlation of {target_label} with Value within Unit")
		plt.xlabel("Pearson Correlation")
		plt.ylabel("Unit")
		plt.tight_layout()

	pair_corr = correlation_by_unit_value_pair(df, target)
	if not pair_corr.empty:
		plt.figure(figsize=(10, max(4, 0.3 * len(pair_corr) + 2)))
		sns.barplot(x=pair_corr.values, y=pair_corr.index, orient="h", palette="magma")
		plt.title(f"Correlation of {target_label} with Unit-Value Categories")
		plt.xlabel("Pearson Correlation")
		plt.ylabel("Value + Unit")
		plt.tight_layout()

	plt.show()


def main() -> None:
	df = load_data()
	plot_histograms(df)
	plot_correlations(df, target="price", target_label="Price")
	check_simpsons_paradox(df, target="price", target_label="Price")
	plot_correlations(df, target="log_price", target_label="log(Price)")
	check_simpsons_paradox(df, target="log_price", target_label="log(Price)")


if __name__ == "__main__":
	main()
