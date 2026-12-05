import argparse
import sys
from src.train import train_model
from src.evaluate import evaluate_model


def main():
    parser = argparse.ArgumentParser(description="Titanic Pipeline CLI")
    subparsers = parser.add_subparsers(dest="command", help="Sub-command help")

    # Train subparser
    train_parser = subparsers.add_parser("train", help="Train the model pipeline")
    train_parser.add_argument("--data", default="data/h.csv", help="Path to input CSV dataset")
    train_parser.add_argument("--output", default="models/model.joblib", help="Output path for trained model")

    # Evaluate subparser
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate the trained model")
    eval_parser.add_argument("--model", default="models/model.joblib", help="Path to trained model file")
    eval_parser.add_argument("--data", default="data/h.csv", help="Path to evaluation CSV dataset")

    args = parser.parse_args()

    if args.command == "train":
        train_model(data_path=args.data, model_output_path=args.output)
    elif args.command == "evaluate":
        evaluate_model(model_path=args.model, data_path=args.data)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
