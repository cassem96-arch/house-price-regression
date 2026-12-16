"""Estimate typical Ames, Iowa home sale prices.

Author: Elliot Cassem

The Ames file is downloaded from the Journal of Statistics Education data
archive (De Cock, 2011) and checked against a SHA-256 digest. It is not
stored in this repository. Run ``python train.py`` from the repository root.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "AmesHousing.txt"
METRICS_PATH = ROOT / "outputs" / "metrics.json"
FIGURES = ROOT / "figures"

DATA_URL = "https://jse.amstat.org/v19n3/decock/AmesHousing.txt"
DATA_SHA256 = "6cfe6cb525ba437de428653a1040e2aed7d696640bf75203786a6d7a0e67cfcc"
DATA_CITATION = (
    "De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data "
    "as an End of Semester Regression Project. Journal of Statistics Education, 19(3)."
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
PERMUTATION_REPEATS = 5
TARGET = "SalePrice"

# "NA" in these columns means the feature is absent, not that the value is unknown.
ABSENCE_COLUMNS = [
    "Alley",
    "Bsmt Qual",
    "Bsmt Cond",
    "Bsmt Exposure",
    "BsmtFin Type 1",
    "BsmtFin Type 2",
    "Fireplace Qu",
    "Garage Type",
    "Garage Finish",
    "Garage Qual",
    "Garage Cond",
    "Pool QC",
    "Fence",
    "Misc Feature",
]

RAW_NUMERIC = [
    "Lot Frontage",
    "Lot Area",
    "Overall Qual",
    "Overall Cond",
    "Year Built",
    "Year Remod/Add",
    "Mas Vnr Area",
    "BsmtFin SF 1",
    "BsmtFin SF 2",
    "Bsmt Unf SF",
    "Total Bsmt SF",
    "1st Flr SF",
    "2nd Flr SF",
    "Low Qual Fin SF",
    "Gr Liv Area",
    "Bsmt Full Bath",
    "Bsmt Half Bath",
    "Full Bath",
    "Half Bath",
    "Bedroom AbvGr",
    "Kitchen AbvGr",
    "TotRms AbvGrd",
    "Fireplaces",
    "Garage Yr Blt",
    "Garage Cars",
    "Garage Area",
    "Wood Deck SF",
    "Open Porch SF",
    "Enclosed Porch",
    "3Ssn Porch",
    "Screen Porch",
    "Pool Area",
    "Misc Val",
    "Mo Sold",
    "Yr Sold",
    "SalePrice",
]

NUMERIC_FEATURES = [
    "Lot Frontage",
    "Lot Area",
    "Overall Qual",
    "Overall Cond",
    "House Age",
    "Remodel Age",
    "Mas Vnr Area",
    "Total Bsmt SF",
    "BsmtFin SF 1",
    "2nd Flr SF",
    "Low Qual Fin SF",
    "Gr Liv Area",
    "Bsmt Full Bath",
    "Bsmt Half Bath",
    "Full Bath",
    "Half Bath",
    "Bedroom AbvGr",
    "Kitchen AbvGr",
    "TotRms AbvGrd",
    "Fireplaces",
    "Garage Area",
    "Wood Deck SF",
    "Open Porch SF",
    "Enclosed Porch",
    "3Ssn Porch",
    "Screen Porch",
    "Pool Area",
    "Misc Val",
]

# Dictionary order, worst to best, so a linear coefficient has a direction.
ORDINAL_LEVELS = {
    "Lot Shape": ["IR3", "IR2", "IR1", "Reg"],
    "Utilities": ["ELO", "NoSeWa", "NoSewr", "AllPub"],
    "Land Slope": ["Sev", "Mod", "Gtl"],
    "Exter Qual": ["Po", "Fa", "TA", "Gd", "Ex"],
    "Exter Cond": ["Po", "Fa", "TA", "Gd", "Ex"],
    "Bsmt Qual": ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "Bsmt Cond": ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "Bsmt Exposure": ["None", "No", "Mn", "Av", "Gd"],
    "BsmtFin Type 1": ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "Heating QC": ["Po", "Fa", "TA", "Gd", "Ex"],
    "Electrical": ["Mix", "FuseP", "FuseF", "FuseA", "SBrkr"],
    "Kitchen Qual": ["Po", "Fa", "TA", "Gd", "Ex"],
    "Functional": ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"],
    "Fireplace Qu": ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "Garage Finish": ["None", "Unf", "RFn", "Fin"],
    "Garage Qual": ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "Garage Cond": ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "Paved Drive": ["N", "P", "Y"],
    "Pool QC": ["None", "Fa", "TA", "Gd", "Ex"],
    "Fence": ["None", "MnWw", "GdWo", "MnPrv", "GdPrv"],
}
ORDINAL_FEATURES = list(ORDINAL_LEVELS)

NOMINAL_FEATURES = [
    "MS SubClass",
    "MS Zoning",
    "Street",
    "Alley",
    "Land Contour",
    "Lot Config",
    "Neighborhood",
    "Condition 1",
    "Condition 2",
    "Bldg Type",
    "House Style",
    "Roof Style",
    "Roof Matl",
    "Exterior 1st",
    "Exterior 2nd",
    "Mas Vnr Type",
    "Foundation",
    "Heating",
    "Central Air",
    "Garage Type",
    "Misc Feature",
    "Mo Sold",
    "Yr Sold",
]

LEARNERS = ["linear_regression", "random_forest", "gradient_boosting"]
MODEL_ORDER = ["median_baseline", *LEARNERS]
DISPLAY_NAMES = {
    "median_baseline": "Median baseline",
    "linear_regression": "Linear regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
}

CV_COLOR = "#4C78A8"
TEST_COLOR = "#F58518"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_data() -> Path:
    """Download the JSE Ames file when it is missing, then verify the digest."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists() and _sha256(DATA_PATH) == DATA_SHA256:
        return DATA_PATH
    print(f"Downloading {DATA_URL}")
    request = urllib.request.Request(
        DATA_URL,
        headers={"User-Agent": "ames-house-price-regression/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != DATA_SHA256:
        raise SystemExit(
            f"Refusing to use {DATA_URL}: SHA-256 {digest} does not match {DATA_SHA256}."
        )
    DATA_PATH.write_bytes(payload)
    return DATA_PATH


def load_ames(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    frame = frame.replace({"": np.nan})
    for column in ABSENCE_COLUMNS:
        frame[column] = frame[column].replace({"NA": "None"})
    for column in RAW_NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _fill_structural_zeros(frame: pd.DataFrame) -> None:
    """Fill area fields that are blank only because the structure does not exist."""
    no_veneer = frame["Mas Vnr Type"].eq("None")
    frame.loc[no_veneer & frame["Mas Vnr Area"].isna(), "Mas Vnr Area"] = 0
    no_basement = frame["Bsmt Qual"].eq("None")
    basement_areas = [
        "BsmtFin SF 1",
        "BsmtFin SF 2",
        "Bsmt Unf SF",
        "Total Bsmt SF",
        "Bsmt Full Bath",
        "Bsmt Half Bath",
    ]
    for column in basement_areas:
        frame.loc[no_basement & frame[column].isna(), column] = 0
    no_garage = frame["Garage Type"].eq("None")
    for column in ["Garage Cars", "Garage Area"]:
        frame.loc[no_garage & frame[column].isna(), column] = 0


def modeling_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep normal sales under 4,000 sq ft and build the model matrix.

    De Cock flags homes above 4,000 square feet of above-grade living area as
    unusual, including partial sales that are not market prices. Sale condition
    is used only to define a typical arm's-length sale, then dropped.
    """
    _fill_structural_zeros(raw)
    normal = raw["Sale Condition"].eq("Normal")
    too_large = raw["Gr Liv Area"].gt(4000)
    excluded_conditions = {
        str(key): int(value)
        for key, value in raw.loc[~normal, "Sale Condition"].value_counts().items()
    }
    kept = raw.loc[normal & ~too_large].copy()
    kept["House Age"] = kept["Yr Sold"] - kept["Year Built"]
    kept["Remodel Age"] = kept["Yr Sold"] - kept["Year Remod/Add"]
    kept["Mo Sold"] = kept["Mo Sold"].astype("Int64").astype(str)
    kept["Yr Sold"] = kept["Yr Sold"].astype("Int64").astype(str)
    for column in ORDINAL_FEATURES + NOMINAL_FEATURES:
        kept[column] = kept[column].astype(object)
        missing = kept[column].isna()
        if missing.any():
            kept.loc[missing, column] = np.nan

    for column, levels in ORDINAL_LEVELS.items():
        unexpected = sorted(set(kept[column].dropna().unique()) - set(levels))
        if unexpected:
            raise SystemExit(f"{column} has values outside the data dictionary: {unexpected}")

    features = NUMERIC_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES
    model = kept[features + [TARGET]].copy()
    # Float dtypes keep partial dependence from treating counts and areas as integers.
    for column in NUMERIC_FEATURES + [TARGET]:
        model[column] = model[column].astype(float)
    garage_corr = float(kept["Garage Area"].corr(kept["Garage Cars"]))
    neighborhood = (
        kept.groupby("Neighborhood")[TARGET]
        .agg(median="median", n="size")
        .sort_values("median", ascending=False)
    )
    eligible = neighborhood.loc[neighborhood["n"] >= 20]
    info = {
        "rows_raw": int(len(raw)),
        "columns_raw": int(raw.shape[1]),
        "rows_normal_sale": int(normal.sum()),
        "rows_dropped_living_area_over_4000": int((normal & too_large).sum()),
        "rows_modeled": int(len(model)),
        "excluded_sale_condition_counts": excluded_conditions,
        "negative_house_age": int((model["House Age"] < 0).sum()),
        "lot_frontage_missing": int(model["Lot Frontage"].isna().sum()),
        "lot_frontage_missing_pct": round(100 * model["Lot Frontage"].isna().mean(), 1),
        "garage_area_cars_correlation": round(garage_corr, 3),
        "n_predictors": len(features),
        "neighborhood_median_price": {
            "rule": "neighborhoods with at least 20 normal sales",
            "highest_neighborhood": str(eligible.index[0]),
            "highest_median": round(float(eligible.iloc[0]["median"]), 2),
            "highest_n": int(eligible.iloc[0]["n"]),
            "lowest_neighborhood": str(eligible.index[-1]),
            "lowest_median": round(float(eligible.iloc[-1]["median"]), 2),
            "lowest_n": int(eligible.iloc[-1]["n"]),
        },
        "saleprice_all_modeled_homes": _price_summary(model[TARGET]),
    }
    return model, info


def _price_summary(prices: pd.Series) -> dict:
    return {
        "min": round(float(prices.min()), 2),
        "median": round(float(prices.median()), 2),
        "mean": round(float(prices.mean()), 2),
        "max": round(float(prices.max()), 2),
        "skew": round(float(prices.skew()), 3),
    }


def build_preprocessor(scale_numeric: bool) -> Pipeline | ColumnTransformer:
    numeric = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    ordinal = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[ORDINAL_LEVELS[column] for column in ORDINAL_FEATURES],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    nominal = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    columns = ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("ordinal", ordinal, ORDINAL_FEATURES),
            ("nominal", nominal, NOMINAL_FEATURES),
        ]
    )
    if not scale_numeric:
        return columns
    return Pipeline(steps=[("columns", columns), ("scale", StandardScaler())])


def build_learner(name: str) -> TransformedTargetRegressor:
    estimators = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "gradient_boosting": HistGradientBoostingRegressor(
            max_iter=300,
            random_state=RANDOM_STATE,
        ),
    }
    pipeline = Pipeline(
        steps=[
            ("prep", build_preprocessor(scale_numeric=name == "linear_regression")),
            ("model", estimators[name]),
        ]
    )
    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def _round_r2(value: float) -> float:
    return round(float(value), 4)


def _round_money(value: float) -> float:
    return round(float(value), 2)


def _score_block(r2_values, rmse_values, mae_values) -> dict:
    r2 = np.asarray(r2_values, dtype=float)
    rmse = np.asarray(rmse_values, dtype=float)
    mae = np.asarray(mae_values, dtype=float)
    return {
        "r2_mean": _round_r2(r2.mean()),
        "r2_std": _round_r2(r2.std(ddof=1)),
        "rmse_mean": _round_money(rmse.mean()),
        "rmse_std": _round_money(rmse.std(ddof=1)),
        "mae_mean": _round_money(mae.mean()),
        "mae_std": _round_money(mae.std(ddof=1)),
        "folds": {
            "r2": [_round_r2(value) for value in r2],
            "rmse": [_round_money(value) for value in rmse],
            "mae": [_round_money(value) for value in mae],
        },
    }


def _holdout_block(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if not np.isfinite(y_pred).all():
        raise RuntimeError("Model produced non-finite predictions.")
    residual = y_true - y_pred
    abs_error = np.abs(residual)
    percent_error = abs_error / y_true
    return {
        "r2": _round_r2(r2_score(y_true, y_pred)),
        "rmse": _round_money(root_mean_squared_error(y_true, y_pred)),
        "mae": _round_money(mean_absolute_error(y_true, y_pred)),
        "residual_mean": _round_money(residual.mean()),
        "residual_median": _round_money(np.median(residual)),
        "abs_error_p95": _round_money(np.quantile(abs_error, 0.95)),
        "abs_error_max": _round_money(abs_error.max()),
        "median_abs_pct_error": round(float(np.median(percent_error) * 100), 1),
        "within_10_pct": round(float(np.mean(percent_error <= 0.10) * 100), 1),
        "within_20_pct": round(float(np.mean(percent_error <= 0.20) * 100), 1),
    }


def _cv_learner(name: str, x_train: pd.DataFrame, y_train: pd.Series) -> dict:
    scoring = {
        "r2": "r2",
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
    }
    folds = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(
        build_learner(name),
        x_train,
        y_train,
        cv=folds,
        scoring=scoring,
        n_jobs=1,
        error_score="raise",
    )
    return _score_block(scores["test_r2"], -scores["test_rmse"], -scores["test_mae"])


def _cv_baseline(y_train: pd.Series) -> dict:
    y = np.asarray(y_train, dtype=float)
    folds = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    r2_values, rmse_values, mae_values = [], [], []
    for train_index, valid_index in folds.split(y):
        prediction = np.full(len(valid_index), np.median(y[train_index]))
        actual = y[valid_index]
        r2_values.append(r2_score(actual, prediction))
        rmse_values.append(root_mean_squared_error(actual, prediction))
        mae_values.append(mean_absolute_error(actual, prediction))
    return _score_block(r2_values, rmse_values, mae_values)


def _error_by_quartile(y_true, y_pred) -> list[dict]:
    frame = pd.DataFrame(
        {
            "price": np.asarray(y_true, dtype=float),
            "abs_error": np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)),
        }
    )
    frame["quartile"] = pd.qcut(
        frame["price"],
        4,
        labels=["Q1 lowest prices", "Q2", "Q3", "Q4 highest prices"],
    )
    rows = []
    for label, part in frame.groupby("quartile", observed=True):
        rows.append(
            {
                "quartile": str(label),
                "n": int(len(part)),
                "mae": _round_money(part["abs_error"].mean()),
                "price_min": _round_money(part["price"].min()),
                "price_max": _round_money(part["price"].max()),
            }
        )
    return rows


def _linear_effects(fitted: TransformedTargetRegressor) -> list[dict]:
    pipeline = fitted.regressor_
    prep = pipeline.named_steps["prep"]
    names = prep.named_steps["columns"].get_feature_names_out()
    coefficients = np.asarray(pipeline.named_steps["model"].coef_, dtype=float)
    order = np.argsort(np.abs(coefficients))[::-1][:8]
    effects = []
    for index in order:
        coefficient = float(coefficients[index])
        effects.append(
            {
                "feature": str(names[index]),
                "standardized_log1p_coefficient": round(coefficient, 4),
                "approx_pct_price_per_std": round(float((np.exp(coefficient) - 1) * 100), 1),
            }
        )
    return effects


def _money(value: float, _position=None) -> str:
    return f"${value:,.0f}"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 11,
            "axes.titlesize": 13,
        }
    )


def plot_price_distribution(prices: pd.Series, summary: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.4), constrained_layout=True)
    ax.hist(prices, bins=40, color=CV_COLOR, edgecolor="white")
    ax.axvline(summary["median"], color="#E45756", linewidth=2, label=f"Median {_money(summary['median'])}")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(_money))
    ax.set_xlabel("Sale price")
    ax.set_ylabel("Homes")
    ax.set_title(f"Normal Ames sale prices are right-skewed (skew {summary['skew']:.3f})")
    ax.legend()
    fig.savefig(FIGURES / "price_distribution.png", dpi=140)
    plt.close(fig)


def plot_neighborhoods(frame: pd.DataFrame) -> None:
    summary = (
        frame.groupby("Neighborhood")[TARGET]
        .agg(median="median", n="size")
        .sort_values("median")
    )
    labels = [f"{name} (n={int(count)})" for name, count in zip(summary.index, summary["n"])]
    fig, ax = plt.subplots(figsize=(8.8, 9.4), constrained_layout=True)
    ax.barh(labels, summary["median"], color=CV_COLOR)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(_money))
    ax.set_xlabel("Median sale price")
    ax.set_title("Median price by neighborhood, normal Ames sales")
    fig.savefig(FIGURES / "price_by_neighborhood.png", dpi=140)
    plt.close(fig)


def _rmse_bars(ax, names: list[str], cv_scores: dict, test_scores: dict, title: str, legend: bool) -> None:
    labels = [DISPLAY_NAMES[name] for name in names]
    cv_rmse = [cv_scores[name]["rmse_mean"] for name in names]
    cv_std = [cv_scores[name]["rmse_std"] for name in names]
    test_rmse = [test_scores[name]["rmse"] for name in names]
    x = np.arange(len(labels))
    width = 0.38
    ax.bar(
        x - width / 2,
        cv_rmse,
        width,
        yerr=cv_std,
        color=CV_COLOR,
        capsize=3,
        label="5-fold CV RMSE",
    )
    ax.bar(x + width / 2, test_rmse, width, color=TEST_COLOR, label="Held-out test RMSE")
    ax.set_xticks(x, labels, rotation=12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(_money))
    ax.set_ylabel("RMSE")
    ax.set_title(title)
    if legend:
        ax.legend()


def plot_model_comparison(cv_scores: dict, test_scores: dict, best_name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)
    _rmse_bars(axes[0], MODEL_ORDER, cv_scores, test_scores, "Including the median baseline", legend=True)
    _rmse_bars(axes[1], LEARNERS, cv_scores, test_scores, "Learned models only", legend=False)
    fig.suptitle(f"Selected by CV RMSE: {DISPLAY_NAMES[best_name]}", fontsize=14)
    fig.savefig(FIGURES / "model_comparison.png", dpi=140)
    plt.close(fig)


def plot_diagnostics(y_true, y_pred, model_name: str) -> None:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    residual = actual - predicted
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)

    axes[0].scatter(actual, predicted, s=16, alpha=0.45, color=CV_COLOR, linewidths=0)
    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())
    axes[0].plot([low, high], [low, high], color="#E45756", linewidth=1.5)
    axes[0].set_xlabel("Actual sale price")
    axes[0].set_ylabel("Predicted sale price")
    axes[0].set_title("Actual vs predicted")
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(_money))
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(_money))

    axes[1].scatter(predicted, residual, s=16, alpha=0.45, color=CV_COLOR, linewidths=0)
    axes[1].axhline(0, color="#E45756", linewidth=1.5)
    axes[1].set_xlabel("Predicted sale price")
    axes[1].set_ylabel("Residual (actual − predicted)")
    axes[1].set_title("Residuals vs predicted")
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(_money))
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(_money))

    axes[2].hist(residual, bins=30, color=CV_COLOR, edgecolor="white")
    axes[2].axvline(0, color="#E45756", linewidth=1.5)
    axes[2].set_xlabel("Residual (actual − predicted)")
    axes[2].set_ylabel("Test homes")
    axes[2].set_title("Residual distribution")
    axes[2].xaxis.set_major_formatter(plt.FuncFormatter(_money))

    fig.suptitle(f"Test-set diagnostics: {DISPLAY_NAMES[model_name]}", fontsize=14)
    fig.savefig(FIGURES / "diagnostics.png", dpi=140)
    plt.close(fig)


def plot_feature_effects(importance: pd.DataFrame, model_name: str) -> None:
    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6.2), constrained_layout=True)
    ax.barh(top["feature"], top["rmse_increase"], xerr=top["std"], color=CV_COLOR, capsize=3)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(_money))
    ax.set_xlabel("Increase in test RMSE when the feature is shuffled")
    ax.set_title(f"Permutation importance: {DISPLAY_NAMES[model_name]}")
    fig.savefig(FIGURES / "feature_effects.png", dpi=140)
    plt.close(fig)


def plot_partial_dependence(estimator, x_train: pd.DataFrame, features: list[str], model_name: str) -> None:
    fig, axes = plt.subplots(1, len(features), figsize=(5.2 * len(features), 4.2), constrained_layout=True)
    # Pass the axes array. A single Axes is treated as a bounding box and the
    # visible panels are new subplots, so labels set on the original Axes are hidden.
    PartialDependenceDisplay.from_estimator(
        estimator,
        x_train,
        features=features,
        kind="average",
        ax=axes,
        percentiles=(0.05, 0.95),
        random_state=RANDOM_STATE,
    )
    for axis, feature in zip(axes, features):
        axis.set_title(feature)
        axis.set_ylabel("Average predicted price")
        axis.yaxis.set_major_formatter(plt.FuncFormatter(_money))
    fig.suptitle(
        f"Partial dependence, central 90% of training values: {DISPLAY_NAMES[model_name]}",
        fontsize=14,
    )
    fig.savefig(FIGURES / "partial_dependence.png", dpi=140)
    plt.close(fig)


def _markdown_table(cv_scores: dict, test_scores: dict) -> str:
    header = "| Model | CV R² | CV RMSE | CV MAE | Test R² | Test RMSE | Test MAE |"
    rule = "|---|---:|---:|---:|---:|---:|---:|"
    lines = [header, rule]
    for name in MODEL_ORDER:
        cv = cv_scores[name]
        test = test_scores[name]
        lines.append(
            "| {model} | {cv_r2:.4f} ± {cv_r2_std:.4f} | {cv_rmse:,.2f} ± {cv_rmse_std:,.2f} | "
            "{cv_mae:,.2f} ± {cv_mae_std:,.2f} | {te_r2:.4f} | {te_rmse:,.2f} | {te_mae:,.2f} |".format(
                model=DISPLAY_NAMES[name],
                cv_r2=cv["r2_mean"],
                cv_r2_std=cv["r2_std"],
                cv_rmse=cv["rmse_mean"],
                cv_rmse_std=cv["rmse_std"],
                cv_mae=cv["mae_mean"],
                cv_mae_std=cv["mae_std"],
                te_r2=test["r2"],
                te_rmse=test["rmse"],
                te_mae=test["mae"],
            )
        )
    return "\n".join(lines)


def main() -> None:
    _style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.random.seed(RANDOM_STATE)

    raw = load_ames(ensure_data())
    frame, data_info = modeling_frame(raw)
    feature_columns = [column for column in frame.columns if column != TARGET]
    x = frame[feature_columns]
    y = frame[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    print(
        f"Modeling {len(frame)} normal sales "
        f"({len(x_train)} train / {len(x_test)} test), random split, not stratified."
    )
    cv_scores = {"median_baseline": _cv_baseline(y_train)}
    fitted = {}
    test_predictions = {}
    baseline_prediction = np.full(len(y_test), float(np.median(y_train)))
    test_predictions["median_baseline"] = baseline_prediction
    for name in LEARNERS:
        print(f"Cross-validating {name}...")
        cv_scores[name] = _cv_learner(name, x_train, y_train)
        print(f"Refitting {name} on the training set...")
        model = build_learner(name)
        model.fit(x_train, y_train)
        fitted[name] = model
        test_predictions[name] = model.predict(x_test)

    test_scores = {
        name: _holdout_block(y_test, test_predictions[name]) for name in MODEL_ORDER
    }
    best_name = min(LEARNERS, key=lambda name: (cv_scores[name]["rmse_mean"], LEARNERS.index(name)))
    best_prediction = test_predictions[best_name]

    print("Scoring permutation importance on the test set...")
    importance = permutation_importance(
        fitted[best_name],
        x_test,
        y_test,
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    importance_frame = (
        pd.DataFrame(
            {
                "feature": feature_columns,
                "rmse_increase": importance.importances_mean,
                "std": importance.importances_std,
            }
        )
        .sort_values("rmse_increase", ascending=False)
        .reset_index(drop=True)
    )
    importance_frame["rmse_increase"] = importance_frame["rmse_increase"].map(_round_money)
    importance_frame["std"] = importance_frame["std"].map(_round_money)
    pdp_features = [feature for feature in importance_frame["feature"] if feature in NUMERIC_FEATURES][:2]

    plot_price_distribution(y, data_info["saleprice_all_modeled_homes"])
    plot_neighborhoods(frame)
    plot_model_comparison(cv_scores, test_scores, best_name)
    plot_diagnostics(y_test, best_prediction, best_name)
    plot_feature_effects(importance_frame, best_name)
    print(f"Partial dependence for {pdp_features}...")
    plot_partial_dependence(fitted[best_name], x_train, pdp_features, best_name)

    baseline_rmse = test_scores["median_baseline"]["rmse"]
    best_test = test_scores[best_name]
    metrics = {
        "author": "Elliot Cassem",
        "target": TARGET,
        "target_transform": "log1p during training, expm1 before every reported metric",
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": False,
            "reason": "Sale price is continuous, so the split is a random sample rather than a stratified classification split.",
            "n_train": int(len(x_train)),
            "n_test": int(len(x_test)),
            "cv_folds": N_SPLITS,
            "cv_shuffle": True,
            "selection_rule": "Lowest training-set 5-fold mean RMSE, in dollars. The test set was not used to choose the model.",
        },
        "hyperparameters": {
            "linear_regression": "Ordinary least squares after median/most-frequent imputation, ordinal encoding, one-hot encoding, and standard scaling.",
            "random_forest": "RandomForestRegressor defaults with n_estimators=300, random_state=42, n_jobs=1.",
            "gradient_boosting": "HistGradientBoostingRegressor defaults with max_iter=300 and random_state=42.",
            "tuned_on_test": False,
        },
        "data": {
            "name": "Ames, Iowa residential sales, 2006-2010",
            "citation": DATA_CITATION,
            "url": DATA_URL,
            "sha256": DATA_SHA256,
            "redistributed_in_repo": False,
            **data_info,
            "train_saleprice_skew": round(float(y_train.skew()), 3),
            "modeling_sample_median_price": data_info["saleprice_all_modeled_homes"]["median"],
        },
        "cross_validation": cv_scores,
        "test": test_scores,
        "best_model_by_cv_rmse": best_name,
        "best_model_display": DISPLAY_NAMES[best_name],
        "test_rmse_reduction_vs_median_baseline": _round_money(baseline_rmse - best_test["rmse"]),
        "test_rmse_reduction_vs_median_baseline_pct": round(
            float((1 - best_test["rmse"] / baseline_rmse) * 100), 1
        ),
        "test_mae_pct_of_modeled_median_price": round(
            float(best_test["mae"] / data_info["saleprice_all_modeled_homes"]["median"] * 100), 1
        ),
        "test_error_by_price_quartile": _error_by_quartile(y_test, best_prediction),
        "permutation_importance_top": importance_frame.head(12).to_dict(orient="records"),
        "partial_dependence_features": pdp_features,
        "linear_regression_largest_standardized_effects": _linear_effects(fitted["linear_regression"]),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn_version,
            "matplotlib": matplotlib.__version__,
        },
        "figures": [
            "figures/price_distribution.png",
            "figures/price_by_neighborhood.png",
            "figures/model_comparison.png",
            "figures/diagnostics.png",
            "figures/feature_effects.png",
            "figures/partial_dependence.png",
        ],
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
    print(_markdown_table(cv_scores, test_scores))
    print(f"Best model by CV RMSE: {best_name}")
    print(f"Wrote {METRICS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
