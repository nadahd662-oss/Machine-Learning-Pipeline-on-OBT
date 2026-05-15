import os
from pathlib import Path

import joblib
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine

from model_building import build_logistic_regression_model, build_ridge_regression_model
from reports import evaluate_classification_model, evaluate_regression_model


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
MODELS_DIR = BASE_DIR / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_obt_data():
    """Extract the OBT table from the ML schema."""
    load_dotenv(PROJECT_DIR / ".env")

    db_user = os.getenv("DB_USER", "postgres")
    db_password = os.getenv("DB_PASSWORD", "1234")
    db_host = os.getenv("DB_HOST", "localhost")
    db_port = os.getenv("DB_PORT", "5433")
    db_name = os.getenv("DB_NAME", "avito_db")

    database_url = (
        f"postgresql+psycopg2://{db_user}:{db_password}"
        f"@{db_host}:{db_port}/{db_name}"
    )
    engine = create_engine(database_url)

    query = "SELECT * FROM ml_schema.obt_annonces"
    return pd.read_sql(query, engine)


def prepare_regression_data(df):
    """Prepare features and target for price prediction."""
    target = "price"
    columns_to_drop = [
        "id_annonce",
        "title",
        "link",
        "price",
        "price_per_m2",
    ]

    X = df.drop(columns=columns_to_drop)
    y = df[target]

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )


def prepare_classification_data(df):
    """Prepare features and target for market segment prediction."""
    target = "market_segment"
    columns_to_drop = [
        "id_annonce",
        "title",
        "link",
        "market_segment",
        "price_per_m2",
    ]

    X = df.drop(columns=columns_to_drop)
    y = df[target]

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def train_regression_model(df):
    """Train and evaluate the Ridge Regression model."""
    X_train, X_test, y_train, y_test = prepare_regression_data(df)

    model = build_ridge_regression_model(X_train)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = evaluate_regression_model(y_test, y_pred)

    return model, metrics


def train_classification_model(df):
    """Train and evaluate the Logistic Regression model."""
    X_train, X_test, y_train, y_test = prepare_classification_data(df)

    model = build_logistic_regression_model(X_train)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = evaluate_classification_model(y_test, y_pred)

    return model, metrics


def save_models(regression_model, classification_model):
    """Export trained models to disk."""
    MODELS_DIR.mkdir(exist_ok=True)

    regression_path = MODELS_DIR / "ridge_regression_price_model.pkl"
    classification_path = MODELS_DIR / "logistic_regression_market_segment_model.pkl"

    joblib.dump(regression_model, regression_path)
    joblib.dump(classification_model, classification_path)

    return regression_path, classification_path


def print_metrics(title, metrics):
    print(title)
    print("-" * len(title))

    for metric_name, metric_value in metrics.items():
        if metric_name == "Classification Report":
            print("\nClassification Report:")
            print(metric_value)
        else:
            print(f"{metric_name}: {metric_value}")

    print()


def main():
    print("Starting ML pipeline...")

    df = load_obt_data()
    print(f"OBT extracted successfully: {df.shape[0]} rows, {df.shape[1]} columns\n")

    regression_model, regression_metrics = train_regression_model(df)
    classification_model, classification_metrics = train_classification_model(df)

    print_metrics("Ridge Regression Results", regression_metrics)
    print_metrics("Logistic Regression Results", classification_metrics)

    regression_path, classification_path = save_models(
        regression_model,
        classification_model,
    )

    print("Models exported successfully:")
    print(f"- {regression_path}")
    print(f"- {classification_path}")


if __name__ == "__main__":
    main()
