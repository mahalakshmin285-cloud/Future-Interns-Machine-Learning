
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from config import (
    CLEANED_DATA_PATH,
    OUTPUT_DIR,
    CATEGORY_MODEL_PATH,
    PRIORITY_MODEL_PATH,
    CATEGORY_METRICS_PATH,
    PRIORITY_METRICS_PATH,
    CATEGORY_COLUMN,
    PRIORITY_COLUMN
)


def train_model(df, target_column, model_path,
                metrics_path, model_name):

    print(f"\nTraining {model_name} model...")

    X = df["Ticket_Text"]
    y = df[target_column]

    # Check whether enough examples exist for splitting
    class_counts = y.value_counts()

    if len(class_counts) < 2 or class_counts.min() < 2:
        raise ValueError(
            f"Not enough examples in each class for {target_column}."
        )

    # Split dataset into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create machine learning pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 2),
                stop_words="english"
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )
        )
    ])

    # Train model
    model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    print(f"\n{model_name} Model Results")
    print("-----------------------------")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # Save metrics
    metrics = pd.DataFrame([{
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    }])

    metrics.to_csv(metrics_path, index=False)

    # Save confusion matrix
    labels = model.classes_

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    plt.figure(figsize=(9, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    image_name = (
        "category_confusion_matrix.png"
        if model_name == "Category"
        else "priority_confusion_matrix.png"
    )

    plt.savefig(OUTPUT_DIR / image_name)
    plt.close()

    # Save trained model
    joblib.dump(model, model_path)

    print(f"\n{model_name} model saved successfully!")

    return model


def train_all_models():

    print("\nLoading cleaned dataset...")

    df = pd.read_csv(CLEANED_DATA_PATH)

    # Train category model
    train_model(
        df,
        CATEGORY_COLUMN,
        CATEGORY_MODEL_PATH,
        CATEGORY_METRICS_PATH,
        "Category"
    )

    # Train priority model
    train_model(
        df,
        PRIORITY_COLUMN,
        PRIORITY_MODEL_PATH,
        PRIORITY_METRICS_PATH,
        "Priority"
    )

    print("\nBoth models trained successfully!")


if __name__ == "__main__":
    train_all_models()
