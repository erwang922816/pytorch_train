import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets import StanfordOnlineProducts


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare Stanford Online Products dataset.")
    parser.add_argument(
        "--root",
        type=str,
        default="data",
        help="Directory that contains or will contain the Stanford_Online_Products folder.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download and extract the official SOP archive into the root directory.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root).expanduser().resolve()

    train_dataset = StanfordOnlineProducts(root=root, split="train", download=args.download)
    test_dataset = StanfordOnlineProducts(root=root, split="test", download=False)

    print(f"Dataset root: {train_dataset.dataset_root}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Train classes: {len(set(train_dataset.labels))}")
    print(f"Test classes: {len(set(test_dataset.labels))}")


if __name__ == "__main__":
    main()
