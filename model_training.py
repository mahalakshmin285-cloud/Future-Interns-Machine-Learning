
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from config import OUTPUT_DIR, FEATURES

def train_model():

    df = pd.read_csv(
        f"{OUTPUT_DIR}/walmart_prepared.csv"
    )

    X = df[FEATURES]
    y = df["Weekly_Sales"]

    # Chronological split for each store
    df["row_number"] = df.groupby("Store").cumcount()
    df["store_total"] = df.groupby("Store")["Store"].transform("size")

    train_mask = df["row_number"] < df["store_total"] * 0.8

    X_train = X.loc[train_mask]
    X_test = X.loc[~train_mask]

    y_train = y.loc[train_mask]
    y_test = y.loc[~train_mask]

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    # Train Random Forest
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        min_samples_leaf=2,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluation
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\nMODEL EVALUATION")
    print("MAE:", mae)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R2 Score:", r2)

    # Save model
    joblib.dump(model, f"{OUTPUT_DIR}/sales_model.pkl")

    # Save metrics
    metrics = pd.DataFrame({
        "MAE": [mae],
        "MSE": [mse],
        "RMSE": [rmse],
        "R2_Score": [r2]
    })

    metrics.to_csv(
        f"{OUTPUT_DIR}/model_metrics.csv",
        index=False
    )

    # Save predictions
    results = df.loc[
        ~train_mask, ["Store", "Date", "Weekly_Sales"]
    ].copy()

    results["Predicted_Sales"] = y_pred

    results.to_csv(
        f"{OUTPUT_DIR}/walmart_predictions.csv",
        index=False
    )

    # Actual vs predicted graph
    plt.figure(figsize=(12, 6))
    plt.plot(y_test.values[:100], label="Actual Sales")
    plt.plot(y_pred[:100], label="Predicted Sales")
    plt.title("Actual vs Predicted Walmart Sales")
    plt.xlabel("Test Records")
    plt.ylabel("Weekly Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/actual_vs_predicted.png")
    plt.close()

    # Feature importance
    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    importance.to_csv(
        f"{OUTPUT_DIR}/feature_importance.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature"
    )
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/feature_importance.png")
    plt.close()

    print("\nModel training and evaluation completed!")

    return model


if __name__ == "__main__":
    train_model()
