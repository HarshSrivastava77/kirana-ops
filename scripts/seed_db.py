import argparse
from pathlib import Path

from kirana.db.seed import DATA_DIR, TRUTH_PATH, seed_database
from kirana.db.session import get_engine


def main() -> None:
    parser = argparse.ArgumentParser(description="Recreate the demo ledger with seeded problems")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--truth-path", type=Path, default=TRUTH_PATH)
    args = parser.parse_args()
    seed_database(get_engine(), data_dir=args.data_dir, truth_path=args.truth_path)


if __name__ == "__main__":
    main()
