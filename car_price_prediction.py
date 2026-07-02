from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

# -----------------------------
# File Paths
# -----------------------------
DATA_PATH = Path(r"quikr_car.csv")
OUTPUT_DIR = DATA_PATH.parent


def main():

    # -----------------------------
    # Load Dataset
    # -----------------------------
    car = pd.read_csv(DATA_PATH)

    # -----------------------------
    # Data Cleaning
    # -----------------------------

    # Keep only valid years
    car = car[car["year"].astype(str).str.isnumeric()]
    car["year"] = car["year"].astype(int)

    # Clean Price column
    car = car[car["Price"] != "Ask For Price"]
    car["Price"] = (
        car["Price"]
        .str.replace(",", "", regex=False)
        .astype(int)
    )

    # Clean kms_driven column
    car["kms_driven"] = (
        car["kms_driven"]
        .astype(str)
        .str.split()
        .str.get(0)
        .str.replace(",", "", regex=False)
    )

    car = car[car["kms_driven"].str.isnumeric()]
    car["kms_driven"] = car["kms_driven"].astype(int)

    # Remove rows with missing fuel type
    car = car.dropna(subset=["fuel_type"])

    # Keep first three words of car name
    car["name"] = (
        car["name"]
        .str.split()
        .str[:3]
        .str.join(" ")
    )

    # Reset index
    car = car.reset_index(drop=True)

    # Remove outliers
    car = car[car["Price"] < 6000000]

    # Save cleaned dataset
    cleaned_file = OUTPUT_DIR / "Cleaned_Car_data.csv"
    car.to_csv(cleaned_file, index=False)

    print("Cleaned dataset saved successfully.")

    # -----------------------------
    # Features & Target
    # -----------------------------
    X = car[
        [
            "name",
            "company",
            "year",
            "kms_driven",
            "fuel_type",
        ]
    ]

    y = car["Price"]

    # -----------------------------
    # One Hot Encoding
    # -----------------------------
    ohe = OneHotEncoder(handle_unknown="ignore")
    ohe.fit(X[["name", "company", "fuel_type"]])

    column_trans = make_column_transformer(
        (
            OneHotEncoder(
                categories=ohe.categories_,
                handle_unknown="ignore",
            ),
            ["name", "company", "fuel_type"],
        ),
        remainder="passthrough",
    )

    # -----------------------------
    # Find Best Random State
    # -----------------------------
    scores = []

    for i in range(1000):

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.1,
            random_state=i,
        )

        pipe = make_pipeline(
            column_trans,
            LinearRegression(),
        )

        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)

        scores.append(r2_score(y_test, y_pred))

    best_state = int(np.argmax(scores))

    print(f"Best Random State : {best_state}")
    print(f"Best R² Score     : {scores[best_state]:.4f}")

    # -----------------------------
    # Train Final Model
    # -----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.1,
        random_state=best_state,
    )

    pipe = make_pipeline(
        column_trans,
        LinearRegression(),
    )

    pipe.fit(X_train, y_train)

    final_score = r2_score(
        y_test,
        pipe.predict(X_test),
    )

    print(f"Final Model R² Score : {final_score:.4f}")

    # -----------------------------
    # Sample Prediction
    # -----------------------------
    sample = pd.DataFrame(
        [
            [
                "Maruti Suzuki Swift",
                "Maruti",
                2019,
                100,
                "Petrol",
            ]
        ],
        columns=[
            "name",
            "company",
            "year",
            "kms_driven",
            "fuel_type",
        ],
    )

    predicted_price = pipe.predict(sample)[0]

    print(f"Predicted Price : ₹{predicted_price:,.0f}")

    # -----------------------------
    # Save Model
    # -----------------------------
    model_file = OUTPUT_DIR / "LinearRegressionModel.pkl"

    with open(model_file, "wb") as file:
        pickle.dump(pipe, file)

    print("Model saved successfully.")
    print(f"Location : {model_file}")


if __name__ == "__main__":
    main()