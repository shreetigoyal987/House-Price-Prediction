import numpy as np
import pickle
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

OUTPUT_MODEL_PATH = Path("house_price_pipeline.pkl")


def build_and_save_model(output_path: Path):
    housing = fetch_california_housing()
    dataset = pd.DataFrame(housing.data, columns=housing.feature_names)
    dataset["Price"] = housing.target

    X = dataset.drop(columns=["Price"])
    y = dataset["Price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.3, random_state=42
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regression", LinearRegression()),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    metrics = {
        "mse": mse,
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": float(np.sqrt(mse)),
        "r2": r2_score(y_test, y_pred),
    }

    with output_path.open("wb") as f:
        pickle.dump(pipeline, f)

    return metrics, X_test, y_test, y_pred


def main():
    metrics, X_test, y_test, y_pred = build_and_save_model(OUTPUT_MODEL_PATH)

    print("Model training complete.")
    print(f"Saved pipeline to: {OUTPUT_MODEL_PATH.resolve()}")
    print("\nTest metrics:")
    print(f"  MSE:  {metrics['mse']:.6f}")
    print(f"  RMSE: {metrics['rmse']:.6f}")
    print(f"  MAE:  {metrics['mae']:.6f}")
    print(f"  R2:   {metrics['r2']:.6f}")

    print("\nSample predictions:")
    sample_index = list(range(min(5, len(X_test))))
    sample_inputs = X_test.iloc[sample_index]
    sample_predictions = y_pred[sample_index]
    for idx, row in enumerate(sample_inputs.itertuples(index=False), start=1):
        print(f"  Example {idx}: prediction={sample_predictions[idx-1]:.3f}, actual={y_test.iloc[idx-1]:.3f}")

    print("\nRun the script again to rebuild the model or use the saved pipeline for new predictions.")


if __name__ == "__main__":
    main()
