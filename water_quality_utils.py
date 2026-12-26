"""Shared functions for the water quality notebooks."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, RepeatedKFold, train_test_split

CHEMISTRY = [
    "Ammonium (mg/l)", "Nitrates (mg/l)", "Nitrites (mg/l)",
    "Total_phosphorus (mg/l)", "Total_nitrogen (mg/l)",
]
CHLOROPHYLL = ["Total_chla", "Green_chla", "Blue_cya_chla", "Diatoms_chla", "Cryp_chla"]

S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
LANDSAT_BANDS = [f"SR_B{i}" for i in range(1, 8)] + ["ST_B10"]

# Column names of the bands and indices for each satellite
SENSORS = {
    "Sentinel 2": [f"{c}-S2-SR-har" for c in S2_BANDS + ["EVI", "FAI", "NDVI", "NDWI", "ABDI", "AFAI"]],
    "Landsat 8": [f"{c}-L8-SR" for c in LANDSAT_BANDS + ["NDVI", "NDWI", "AFAI", "EVI", "FAI"]],
    "Landsat 9": [f"{c}-L9-SR" for c in LANDSAT_BANDS + ["ndvi", "ndwi", "AFAI", "EVI", "FAI"]],
}

# Harmonized Landsat Sentinel-2: L30 is Landsat, S30 is Sentinel-2
HLS = {
    "HLS Landsat": [f"HLSL30_020_B{b}" for b in ["01", "02", "03", "04", "05", "06", "07", "09", "10", "11"]],
    "HLS Sentinel-2": [
        f"HLSS30_020_B{b}"
        for b in ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "8A"]
    ],
}

# Values below the detection limit are replaced with a number just below it
DETECTION_LIMITS = {"<0.15": 0.14, "<5": 4.5, "<5.00": 4.5, "<0.035": 0.03}

MODELS = {
    "PLSR": (PLSRegression(), {"n_components": list(range(1, 11))}),
    "MLR": (LinearRegression(), {}),
    "Ridge": (Ridge(), {"alpha": [0.1, 0.5, 1.0, 2.0, 5.0]}),
    "RF": (
        RandomForestRegressor(random_state=42),
        {"n_estimators": [10, 50, 100, 150], "max_depth": [None, 5, 10, 20]},
    ),
}


def clean_water_chemistry(df):
    """Replace values below the detection limit and convert to numbers."""
    df = df.copy()
    for column in CHEMISTRY:
        text = df[column].astype(str).str.replace(" ", "").str.replace(",", ".")
        df[column] = pd.to_numeric(text.replace(DETECTION_LIMITS), errors="coerce")
    return df


def clean_chlorophyll(df):
    """Replace values below the detection limit and convert to numbers."""
    df = df.copy()
    for column in CHLOROPHYLL:
        text = df[column].astype(str).str.replace(",", ".")
        df[column] = pd.to_numeric(text.replace({"<0.1": 0.099}), errors="coerce")
    return df


def select_columns(df, columns):
    """Keep the given columns and only complete samples."""
    return df[columns].dropna()


def select_sensor(df, sensor, targets):
    """Keep the targets and all bands and indices of one satellite."""
    return select_columns(df, targets + SENSORS[sensor])


def fit_and_predict(data, targets, model_name, features=None, n_splits=10, max_components=10,
                    split=train_test_split):
    """Tune one model per target and return measured and predicted test values.

    ``split`` can be scikit-learn's random split or the Kennard-Stone split.
    """
    features = features or [c for c in data.columns if c not in CHEMISTRY + CHLOROPHYLL]
    estimator, grid = MODELS[model_name]
    predictions = {}
    for target in targets:
        X, y = data[features].values, data[target].values
        X_train, X_test, y_train, y_test = split(X, y, test_size=0.2, random_state=42)
        if model_name == "PLSR":
            # The number of components cannot exceed the samples or features in a fold
            smallest_fold = len(X_train) - int(np.ceil(len(X_train) / n_splits))
            limit = min(max_components, len(features), smallest_fold)
            grid = {"n_components": list(range(1, limit + 1))}
        cv = RepeatedKFold(n_splits=n_splits, n_repeats=10, random_state=42)
        search = GridSearchCV(estimator, grid, cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)
        predictions[target] = (y_test, search.predict(X_test).ravel())
    return predictions


def plot_heatmap(data, title):
    """Plot the correlation between all columns."""
    plt.figure(figsize=(16, 14))
    sns.heatmap(data.corr(), annot=True, cmap="coolwarm", square=True, annot_kws={"size": 10})
    plt.title(title)
    plt.show()


def plot_predictions(predictions, title):
    """Plot measured against predicted values with the main error metrics."""
    fig, axes = plt.subplots(1, len(predictions), figsize=(5 * len(predictions), 4))
    for ax, (target, (measured, predicted)) in zip(np.atleast_1d(axes), predictions.items()):
        rmse = np.sqrt(mean_squared_error(measured, predicted))
        r2 = r2_score(measured, predicted)
        sns.regplot(x=measured, y=predicted, scatter_kws={"s": 20, "alpha": 0.5}, ax=ax)
        ax.text(0.05, 0.95, f"RMSE: {rmse:.2f}\nR2: {r2:.2f}", transform=ax.transAxes, va="top")
        ax.set_title(target)
        ax.set_xlabel("Actual Values")
        ax.set_ylabel("Predicted Values")
        ax.grid(True)
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()
