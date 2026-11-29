"""Generate the synthetic dataset into ./data.

    python make_dataset.py
    python make_dataset.py --contractors 1000 --offers 25000 --seed 7
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from contractor_matcher import build_job_offers, generate_contractors, save_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--contractors", type=int, default=500)
    parser.add_argument("--offers", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    contractors = generate_contractors(args.contractors, seed=args.seed)
    offers = build_job_offers(contractors, args.offers, seed=args.seed)
    out = save_dataset(contractors, offers, args.out)
    print(f"{len(contractors)} contractors and {len(offers):,} job offers "
          f"({offers['accepted'].mean():.1%} accepted) saved to {out}")


if __name__ == "__main__":
    main()
