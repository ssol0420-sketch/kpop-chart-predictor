import math
import unicodedata
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).resolve().parent / "models" / "kpop_chart_model.joblib"
DATASET_PATH = Path(__file__).resolve().parent / "KPOP_Main_Dataset.csv"
FEATURE_COLUMNS = [
    "prev_position",
    "prev_popularity",
    "duration_ms",
    "total_tracks",
    "album_type",
    "is_explicit",
]


def read_number(prompt, minimum, maximum, allowed_values=None):
    while True:
        try:
            value = float(input(prompt))
        except ValueError:
            print("숫자를 입력해 주세요.")
            continue

        if not math.isfinite(value) or not minimum <= value <= maximum:
            print(f"{minimum}부터 {maximum}까지의 숫자를 입력해 주세요.")
        elif allowed_values is not None and value not in allowed_values:
            print(f"다음 값 중 하나를 입력해 주세요: {', '.join(map(str, allowed_values))}")
        else:
            return value


def read_choice(prompt, choices):
    choices_text = "/".join(choices)
    while True:
        value = input(prompt).strip().lower()
        if value in choices:
            return value
        print(f"{choices_text} 중 하나를 입력해 주세요.")


def predict_next_position(model):
    print("\n<다음 차트 순위 예측>")
    print("곡 정보를 입력해 주세요.")
    previous_position = read_number("직전 차트 순위: ", 1, 100)
    previous_popularity = read_number("직전 인기도 (0~100): ", 0, 100)
    duration_seconds = read_number("곡 길이 (초): ", 0, 3600)
    total_tracks = read_number("앨범 트랙 수: ", 1, 100)
    album_type = read_choice("앨범 형태 (single/album): ", ("single", "album"))
    is_explicit = read_choice("19금 여부 (Y/N): ", ("y", "n"))

    features = pd.DataFrame(
        [
            {
                "prev_position": previous_position,
                "prev_popularity": previous_popularity,
                "duration_ms": duration_seconds * 1000,
                "total_tracks": total_tracks,
                "is_explicit": 1 if is_explicit == "y" else 0,
                "album_type": album_type,
            }
        ]
    )
    predicted_position = model.predict(features)[0]
    print(f"다음 차트 예상 순위: {max(1, round(predicted_position))}위")


def print_prediction_table(rows):
    headers = ("곡 제목", "가수", "직전 순위", "다음 예상 순위")
    widths = (30, 20, 10, 14)

    def display_width(text):
        return sum(
            2 if unicodedata.east_asian_width(char) in ("F", "W") else 1
            for char in text
        )

    def format_cell(value, width):
        value = str(value)
        if display_width(value) > width:
            shortened = ""
            for char in value:
                if display_width(shortened + char) > width - 3:
                    break
                shortened += char
            value = shortened + "..."
        return value + " " * (width - display_width(value))

    border = "+-" + "-+-".join("-" * width for width in widths) + "-+"
    print(border)
    print(
        "| "
        + " | ".join(
            format_cell(header, width)
            for header, width in zip(headers, widths)
        )
        + " |"
    )
    print(border)
    for row in rows:
        print(
            "| "
            + " | ".join(
                format_cell(value, width)
                for value, width in zip(row, widths)
            )
            + " |"
        )
    print(border)


def predict_multiple_songs(model):
    csv_path = input(
        "CSV 파일 경로 (엔터: 기본 예시 KPOP_Main_Dataset.csv): "
    ).strip()
    use_default = not csv_path
    csv_path = DATASET_PATH if use_default else Path(csv_path).expanduser()

    try:
        df = pd.read_csv(csv_path)
        if df.empty:
            raise ValueError("CSV 파일에 예측할 데이터가 없습니다.")

        if use_default and "date" in df.columns:
            dates = pd.to_datetime(
                df["date"], format="%d-%m-%Y", errors="coerce"
            )
            if dates.notna().any():
                df = df.assign(_date=dates).sort_values(
                    ["_date", "position"], ascending=[False, True]
                ).head(5)
        elif use_default and "position" in df.columns:
            df = df.sort_values("position").head(5)

        rank_column = (
            "prev_position" if "prev_position" in df.columns else "position"
        )
        popularity_column = (
            "prev_popularity"
            if "prev_popularity" in df.columns
            else "popularity"
        )
        required_columns = {
            "song",
            "artist",
            rank_column,
            popularity_column,
            "duration_ms",
            "total_tracks",
            "album_type",
            "is_explicit",
        }
        missing_columns = required_columns.difference(df.columns)
        if missing_columns:
            raise ValueError(
                "필수 열이 없습니다: " + ", ".join(sorted(missing_columns))
            )

        features = pd.DataFrame(
            {
                "prev_position": pd.to_numeric(
                    df[rank_column], errors="coerce"
                ),
                "prev_popularity": pd.to_numeric(
                    df[popularity_column], errors="coerce"
                ),
                "duration_ms": pd.to_numeric(
                    df["duration_ms"], errors="coerce"
                ),
                "total_tracks": pd.to_numeric(
                    df["total_tracks"], errors="coerce"
                ),
                "album_type": df["album_type"].astype(str).str.strip().str.lower(),
            },
            index=df.index,
        )
        explicit_values = df["is_explicit"].astype(str).str.strip().str.lower()
        features["is_explicit"] = explicit_values.map(
            {
                "true": 1,
                "false": 0,
                "1": 1,
                "0": 0,
                "y": 1,
                "n": 0,
            }
        )

        invalid_rows = features[FEATURE_COLUMNS].isna().any(axis=1)
        if invalid_rows.any():
            invalid_numbers = ", ".join(
                str(index + 2) for index in df.index[invalid_rows]
            )
            raise ValueError(f"입력값이 올바르지 않은 CSV 행: {invalid_numbers}")
        if df[["song", "artist"]].isna().any().any():
            raise ValueError("곡 제목(song)과 가수(artist)는 비워 둘 수 없습니다.")

        predictions = model.predict(features[FEATURE_COLUMNS])
        rows = [
            (
                song,
                artist,
                int(round(previous_position)),
                f"{max(1, round(prediction))}위",
            )
            for song, artist, previous_position, prediction in zip(
                df["song"],
                df["artist"],
                features["prev_position"],
                predictions,
            )
        ]
        print_prediction_table(rows)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
        print(f"CSV를 읽거나 예측할 수 없습니다: {error}")


def analyze_feature_importance(model):
    pipeline_steps = getattr(model, "named_steps", {})
    if "preprocess" not in pipeline_steps or "regressor" not in pipeline_steps:
        print("저장된 모델에서 변수 중요도를 확인할 수 없습니다.")
        return

    preprocessor = pipeline_steps["preprocess"]
    estimator = pipeline_steps["regressor"]
    if not hasattr(estimator, "feature_importances_"):
        print("이 모델은 특성 중요도를 제공하지 않습니다.")
        return

    feature_names = preprocessor.get_feature_names_out()
    importances = estimator.feature_importances_
    if len(feature_names) != len(importances):
        raise ValueError("모델의 특성 이름과 중요도 개수가 일치하지 않습니다.")

    aggregated = {}
    for feature_name, importance in zip(feature_names, importances):
        transformer, name = feature_name.split("__", maxsplit=1)
        if transformer == "numeric":
            feature = name
        elif transformer == "album_type":
            feature = "album_type"
        else:
            raise ValueError(f"알 수 없는 모델 특성 형식입니다: {feature_name}")
        aggregated[feature] = aggregated.get(feature, 0.0) + float(importance)

    total_importance = sum(aggregated.values())
    if not math.isfinite(total_importance) or total_importance <= 0:
        print("출력할 수 있는 특성 중요도 값이 없습니다.")
        return

    labels = {
        "prev_position": "직전 차트 순위",
        "prev_popularity": "직전 인기도",
        "duration_ms": "곡 길이",
        "total_tracks": "앨범 트랙 수",
        "album_type": "앨범 형태",
        "is_explicit": "19금 여부",
    }
    ranked = sorted(
        aggregated.items(), key=lambda item: item[1], reverse=True
    )[:5]
    largest_importance = ranked[0][1]

    print("\n<차트 순위 예측 변수 중요도 TOP 5>")
    for rank, (feature, importance) in enumerate(ranked, start=1):
        percentage = importance / total_importance * 100
        bar_length = max(1, round(importance / largest_importance * 20))
        print(
            f"{rank}. {labels[feature]}: {percentage:.2f}% "
            f"{'■' * bar_length}"
        )

    top_feature = labels[ranked[0][0]]
    print(
        f"\n가장 영향력이 큰 요인은 '{top_feature}'입니다. "
        "모델이 이 정보를 예측에 가장 많이 활용했다는 뜻이며, "
        "순위를 올리거나 내리는 영향 방향을 나타내지는 않습니다."
    )


def main():
    if not MODEL_PATH.is_file():
        raise SystemExit(
            f"모델 파일이 없습니다: {MODEL_PATH}\n"
            "먼저 train.py를 실행하여 모델을 생성해 주세요."
        )

    model = joblib.load(MODEL_PATH)
    while True:
        print("\n<K-pop 차트 예측>")
        print("1. 다음 차트 순위 예측")
        print("2. 여러 곡 차트 순위 일괄 예측")
        print("3. 모델 예측 핵심 요인(변수 중요도) 분석")
        print("0. 종료")
        choice = input("메뉴를 선택해 주세요: ").strip()

        if choice == "1":
            predict_next_position(model)
        elif choice == "2":
            predict_multiple_songs(model)
        elif choice == "3":
            analyze_feature_importance(model)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            return
        else:
            print("1, 2, 3, 0 중 하나를 선택해 주세요.")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
