from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent))

from src.analytics_task4 import (
    confidence_interval_mean,
    descriptive_stats,
    load_dataset,
    run_clustering,
    run_predictive_model,
    run_time_series,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "your_data.csv"  # Replace with your CSV filename
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def main() -> None:
    df = load_dataset(DATA_PATH)

    desc = descriptive_stats(df)
    desc.to_csv(OUT_DIR / "descriptive_stats.csv")
    print("Saved descriptive_stats.csv")

    num_cols = df.select_dtypes(include="number").columns
    if len(num_cols) > 0:
        low, high = confidence_interval_mean(df[num_cols[0]])
        print(f"95% CI for {num_cols[0]}: ({low:.4f}, {high:.4f})")

    run_time_series(df, date_col="date", value_col=num_cols[0], out_dir=OUT_DIR)

    profile, _ = run_clustering(df, out_dir=OUT_DIR, k_opt=4)
    profile.to_csv(OUT_DIR / "cluster_profiles.csv")
    print("Saved cluster_profiles.csv")

    if len(num_cols) >= 2:
        target = num_cols[-1]
        results = run_predictive_model(df, target_col=target, task_type="regression")
        print("Model results:", results)


if __name__ == "__main__":
    main()
