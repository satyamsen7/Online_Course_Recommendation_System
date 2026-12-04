"""Pipeline entry point: run EDA, train rating-prediction models, and build
the recommendation engines. Usage: python main.py [--eda] [--train] [--recommend] [--all]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from eda import run_eda
from train_models import train_all
from recommender import build_and_save_recommenders


def main():
    parser = argparse.ArgumentParser(description="Course Recommendation System pipeline")
    parser.add_argument("--eda", action="store_true", help="Run exploratory data analysis")
    parser.add_argument("--train", action="store_true", help="Train rating prediction models")
    parser.add_argument("--recommend", action="store_true", help="Build recommendation engines")
    parser.add_argument("--all", action="store_true", help="Run full pipeline")
    args = parser.parse_args()

    if not any([args.eda, args.train, args.recommend, args.all]):
        args.all = True

    if args.eda or args.all:
        print("\n=== Running EDA ===")
        run_eda()

    if args.train or args.all:
        print("\n=== Training rating prediction models ===")
        train_all()

    if args.recommend or args.all:
        print("\n=== Building recommendation engines ===")
        build_and_save_recommenders()


if __name__ == "__main__":
    main()
