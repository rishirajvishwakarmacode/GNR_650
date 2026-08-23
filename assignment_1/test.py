import argparse
import os


def create_argument_parser():
    parser = argparse.ArgumentParser(
        description="Assignment 1 Script"
    )
    parser.add_argument(
        "--test-path",
        type=str,
        required=True,
        help="Path to the test data",
    )
    return parser


def main():
    parser = create_argument_parser()
    args = parser.parse_args()

    print(f"Test data path: {args.test_path}")


if __name__ == "__main__":
    main()