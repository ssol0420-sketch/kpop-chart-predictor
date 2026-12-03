import math
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).resolve().parent / "models" / "kpop_chart_model.joblib"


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
        print("2. 기능 2 (준비 중)")
        print("3. 기능 3 (준비 중)")
        print("0. 종료")
        choice = input("메뉴를 선택해 주세요: ").strip()

        if choice == "1":
            predict_next_position(model)
        elif choice in ("2", "3"):
            print("준비 중입니다.")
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
