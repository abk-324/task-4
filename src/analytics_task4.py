from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    root_mean_squared_error,
    accuracy_score,
    precision_score,
    recall_score,
)


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")
    return pd.read_csv(path)


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    num_cols = df.select_dtypes(include=np.number).columns
    modes = df[num_cols].mode()
    mode_row = modes.iloc[0] if not modes.empty else pd.Series(index=num_cols, dtype=float)
    return pd.DataFrame(
        {
            "mean": df[num_cols].mean(),
            "median": df[num_cols].median(),
            "mode": mode_row,
            "std": df[num_cols].std(),
            "skew": df[num_cols].skew(),
        }
    )


def confidence_interval_mean(series: pd.Series, confidence: float = 0.95) -> tuple[float, float]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    low, high = stats.t.interval(
        confidence, df=len(s) - 1, loc=s.mean(), scale=stats.sem(s)
    )
    return float(low), float(high)


def run_t_test(group_a: pd.Series, group_b: pd.Series) -> tuple[float, float]:
    a = pd.to_numeric(group_a, errors="coerce").dropna()
    b = pd.to_numeric(group_b, errors="coerce").dropna()
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    return float(t_stat), float(p_val)


def run_chi_square(col_a: pd.Series, col_b: pd.Series) -> tuple[float, float]:
    table = pd.crosstab(col_a, col_b)
    chi2, p_val, _, _ = stats.chi2_contingency(table)
    return float(chi2), float(p_val)


def run_time_series(
    df: pd.DataFrame, date_col: str, value_col: str, out_dir: Path
) -> pd.Series | None:
    if date_col not in df.columns or value_col not in df.columns:
        return None
    ts = df[[date_col, value_col]].copy()
    ts[date_col] = pd.to_datetime(ts[date_col], errors="coerce")
    ts = ts.dropna().set_index(date_col).sort_index()
    monthly = ts[value_col].resample("ME").mean().ffill()
    ma_forecast = monthly.rolling(3, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(monthly.index, monthly.values, label="Monthly Mean")
    ax.plot(ma_forecast.index, ma_forecast.values, label="3-Month Moving Avg")
    ax.set_title(f"Time Series & Moving Average: {value_col}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "ts_forecast.png", dpi=150)
    plt.close(fig)
    return ma_forecast


def run_clustering(
    df: pd.DataFrame, out_dir: Path, k_opt: int = 4
) -> tuple[pd.DataFrame, np.ndarray]:
    num_df = df.select_dtypes(include=np.number).dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(num_df)

    inertias = []
    ks = list(range(2, min(9, len(num_df))))
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, inertias, marker="o")
    ax.set_xlabel("K")
    ax.set_ylabel("Inertia")
    ax.set_title("Elbow Method for K-Means")
    fig.tight_layout()
    fig.savefig(out_dir / "elbow_curve.png", dpi=150)
    plt.close(fig)

    actual_k = min(k_opt, max(2, len(num_df) - 1))
    kmeans = KMeans(n_clusters=actual_k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    pca_2d = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(pca_2d[:, 0], pca_2d[:, 1], c=labels, cmap="tab10", alpha=0.75)
    ax.set_title(f"Customer Segments (PCA 2D, K={actual_k})")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    fig.colorbar(scatter, ax=ax, label="Cluster")
    fig.tight_layout()
    fig.savefig(out_dir / "pca_clusters.png", dpi=150)
    plt.close(fig)

    profile = num_df.assign(cluster=labels).groupby("cluster").mean()
    return profile, labels


def run_predictive_model(
    df: pd.DataFrame, target_col: str, task_type: str = "regression"
) -> dict:
    num_df = df.select_dtypes(include=np.number).dropna()
    X = num_df.drop(columns=[target_col])
    y = num_df[target_col]

    stratify = y if task_type == "classification" and y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    if task_type == "classification":
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_test, preds, average="weighted", zero_division=0)),
        }
        importances = np.abs(model.coef_).mean(axis=0) if model.coef_.ndim > 1 else np.abs(model.coef_[0])
    else:
        model = LinearRegression()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = {
            "r2": float(r2_score(y_test, preds)),
            "mae": float(mean_absolute_error(y_test, preds)),
            "rmse": float(root_mean_squared_error(y_test, preds)),
        }
        importances = np.abs(model.coef_)

    top3 = (
        pd.Series(importances, index=X.columns)
        .sort_values(ascending=False)
        .head(3)
        .to_dict()
    )
    return {"metrics": metrics, "top_3_features": top3}
