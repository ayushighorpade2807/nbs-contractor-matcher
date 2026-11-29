"""Train and compare the models, then save them to ./artifacts.

    python train.py                 # uses ./data (creates it if missing)
    python train.py --folds 3       # quicker
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from contractor_matcher import load_dataset, save_artifacts, train_and_evaluate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    _, offers = load_dataset(args.data)
    result = train_and_evaluate(offers, n_folds=args.folds)
    out = save_artifacts(result, args.out)
    print(f"\nSaved {len(result.models)} models (app default: {result.chosen}) and metrics to {out}")


if __name__ == "__main__":
    main()
