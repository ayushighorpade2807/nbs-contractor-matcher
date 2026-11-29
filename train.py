"""Train the acceptance model and save it to ./artifacts.

    python train.py
    python train.py --contractors 500 --offers 10000 --out artifacts
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from contractor_matcher import save_artifacts, train_and_evaluate  # noqa: E402
from contractor_matcher.config import ARTIFACT_DIR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--contractors", type=int, default=300, help="number of synthetic contractors")
    parser.add_argument("--offers", type=int, default=6000, help="number of synthetic job offers")
    parser.add_argument("--out", type=Path, default=ARTIFACT_DIR, help="output folder")
    args = parser.parse_args()

    result = train_and_evaluate(n_contractors=args.contractors, n_samples=args.offers)
    out = save_artifacts(result, args.out)
    print(f"\nSaved model, metrics and contractor directory to {out.resolve()}")


if __name__ == "__main__":
    main()
