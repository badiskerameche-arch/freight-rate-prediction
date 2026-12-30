"""Train the final model and write both prediction files."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]


def load(name):
    return pd.read_csv(DATA / name, parse_dates=["date"])


def clean_features(df, weight_median):
    df = df.copy()
    df["weight"] = df["weight"].abs().fillna(df["equipment"].map(weight_median))
    daily = df.groupby("date")["market_index"].transform("median")
    df["market_index"] = df["market_index"].fillna(daily)
    return df


def flag_rate_outliers(df):
    rpm = df["posted_rate"] / df["distance"]
    bins = pd.qcut(df["distance"], 20)
    ratio = rpm / rpm.groupby([bins, df["equipment"]], observed=True).transform("median")
    return (ratio < 0.6) | (ratio > 1.6)


def build_features(df):
    X = df[["distance", "weight", "market_index",
            "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].copy()
    X["log_distance"] = np.log(df["distance"])
    X["lat_change"] = df["delivery_lat"] - df["pickup_lat"]
    X["lon_change"] = df["delivery_lon"] - df["pickup_lon"]
    X["day_of_week"] = df["date"].dt.dayofweek
    for e in EQUIPMENT:
        X["eq_" + e.replace(" ", "_")] = (df["equipment"] == e).astype(int)
    X["days"] = (df["date"] - pd.Timestamp("2025-01-01")).dt.days
    return X


def main():
    train = load("train_test.csv")
    valid = load("validation.csv")
    december = load("december_chart_inputs.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")

    weight_median = train["weight"].abs().groupby(train["equipment"]).median()
    train_c = clean_features(train, weight_median)
    valid_c = clean_features(valid, weight_median)

    dec = december.drop(columns="predicted_rate")
    dec["market_index"] = dec["date"].map(valid_c.groupby("date")["market_index"].median())
    for side in ["pickup", "delivery"]:
        coords = train.drop_duplicates(side).set_index(side)
        for c in ["lat", "lon"]:
            dec[f"{side}_{c}"] = dec[side].map(coords[f"{side}_{c}"])

    keep = ~flag_rate_outliers(train_c)
    X = build_features(train_c)[keep]
    y = np.log(train_c["posted_rate"] / train_c["distance"])[keep]

    # linear part carries the time trend, trees learn what is left
    linear = make_pipeline(StandardScaler(), Ridge()).fit(X, y)
    trees = HistGradientBoostingRegressor(
        learning_rate=0.05, max_iter=500, max_leaf_nodes=31,
        min_samples_leaf=20, early_stopping=False, random_state=42)
    trees.fit(X.drop(columns="days"), y - linear.predict(X))

    def predict(df):
        F = build_features(df)
        log_rpm = linear.predict(F) + trees.predict(F.drop(columns="days"))
        return (np.exp(log_rpm) * df["distance"]).round(2)

    by_id = pd.Series(predict(valid_c).values, index=valid_c["load_id"])
    submission = template[["load_id"]].copy()
    submission["predicted_rate"] = submission["load_id"].map(by_id)
    submission.to_csv(ROOT / "validation_predictions.csv", index=False)

    december["predicted_rate"] = predict(dec).values
    december.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print("December range:", december["predicted_rate"].min(), "-", december["predicted_rate"].max())


if __name__ == "__main__":
    main()