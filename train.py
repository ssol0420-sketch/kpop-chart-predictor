from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_PATH = SCRIPT_DIR / "KPOP_Main_Dataset.csv"
MODEL_PATH = SCRIPT_DIR / "models" / "kpop_chart_model.joblib"
MAX_MODEL_SIZE = 50 * 1024 * 1024

NUMERIC_FEATURES = [
    "prev_position",
    "prev_popularity",
    "duration_ms",
    "total_tracks",
    "is_explicit",
]
CATEGORICAL_FEATURES = ["album_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def main():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"데이터 파일이 없습니다: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)
    required_columns = {
        "date",
        "position",
        "song",
        "artist",
        "popularity",
        "duration_ms",
        "album_type",
        "total_tracks",
        "is_explicit",
    }
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"필수 데이터 열이 없습니다: {', '.join(sorted(missing_columns))}")

    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
    numeric_columns = [
        "position",
        "popularity",
        "duration_ms",
        "total_tracks",
    ]
    df[numeric_columns] = df[numeric_columns].apply(pd.to_numeric, errors="coerce")
    explicit_values = df["is_explicit"].astype(str).str.strip().str.lower()
    df["is_explicit"] = explicit_values.map(
        {"true": 1, "false": 0, "1": 1, "0": 0}
    )
    df = df.dropna(
        subset=[
            "date",
            "position",
            "song",
            "artist",
            "popularity",
            "duration_ms",
            "album_type",
            "total_tracks",
            "is_explicit",
        ]
    ).copy()

    df = df.sort_values(["song", "artist", "date"], kind="mergesort")
    grouped = df.groupby(["song", "artist"], sort=False)
    df["prev_position"] = grouped["position"].shift(1)
    df["prev_popularity"] = grouped["popularity"].shift(1)
    df = df.dropna(subset=["prev_position", "prev_popularity"])

    dates = df["date"].drop_duplicates().sort_values().to_list()
    if len(dates) < 2:
        raise ValueError("시간 순서로 학습/테스트 데이터를 나누기에 날짜가 부족합니다.")
    cutoff_date = dates[int(len(dates) * 0.8)]
    train_df = df[df["date"] < cutoff_date]
    test_df = df[df["date"] >= cutoff_date]
    if train_df.empty or test_df.empty:
        raise ValueError("학습 또는 테스트 데이터가 비어 있습니다.")

    X_train, y_train = train_df[FEATURES], train_df["position"]
    X_test, y_test = test_df[FEATURES], test_df["position"]
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            (
                "album_type",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    models = {
        "LinearRegression": LinearRegression(),
        "Ridge(alpha=1)": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=0,
            n_jobs=-1,
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=0,
            n_jobs=-1,
        ),
    }

    results = []
    for name, estimator in models.items():
        model = Pipeline(
            [
                ("preprocess", preprocess),
                ("regressor", estimator),
            ]
        )
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        r2 = r2_score(y_test, predictions)
        results.append((name, model, rmse, r2))
        print(f"{name}: RMSE={rmse:.2f}, R²={r2:.4f}")

    best_name, best_model, best_rmse, best_r2 = max(
        results, key=lambda result: result[3]
    )
    if best_r2 < 0.80:
        raise RuntimeError(
            f"최고 테스트 R²가 0.80 미만입니다: {best_name} (R²={best_r2:.4f})"
        )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH, compress=3)
    model_size = MODEL_PATH.stat().st_size
    if model_size > MAX_MODEL_SIZE:
        MODEL_PATH.unlink()
        raise RuntimeError(
            f"저장된 모델이 50MB를 초과했습니다: {model_size / (1024 * 1024):.2f}MB"
        )
    print(f"최고 모델: {best_name} (RMSE={best_rmse:.2f}, R²={best_r2:.4f})")
    print(f"모델 저장: {MODEL_PATH} ({model_size / (1024 * 1024):.2f}MB)")


if __name__ == "__main__":
    main()
