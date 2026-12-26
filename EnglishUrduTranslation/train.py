"""Training entrypoint: python train.py [--epochs N] [--batch-size N] [--limit N]"""
import argparse

from translation import config
from translation.training import train


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the English-to-Urdu model")
    parser.add_argument("--epochs", type=positive, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=positive, default=config.BATCH_SIZE)
    parser.add_argument("--limit", type=positive, help="use only N sentence pairs")
    args = parser.parse_args()
    train(args.epochs, args.batch_size, args.limit)
