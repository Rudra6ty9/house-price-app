"""Train a regression model on the California Housing dataset and save it to disk."""
import os

import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

MODEL_PATH = os.getenv("MODEL_PATH", "model/model.joblib")


def main() -> None:
    data = fetch_california_housing(as_frame=True)
    X, y = data.data, data.target  # target is in units of $100,000

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Kept small so the image builds quickly and fits in Render's free-tier RAM.
    model = GradientBoostingRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.1, random_state=42
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print(f"Model: {type(model).__name__}")
    print(f"R2:  {r2_score(y_test, preds):.3f}")
    print(f"MAE: ${mean_absolute_error(y_test, preds) * 100_000:,.0f}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
