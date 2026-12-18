import argparse
from collections import Counter
from pathlib import Path

from common import cli
from linkage import crosswalk


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous-crosswalk", type=Path, required=True)
    parser.add_argument("--renumber-crosswalk", type=Path, required=True)
    parser.add_argument("--expected-subjects", type=int, default=477)
    args = parser.parse_args()
    rows = crosswalk(args.previous_crosswalk, args.renumber_crosswalk, args.expected_subjects)
    print("Validated links:", len(rows), dict(Counter(r["episode_relation"] for r in rows)))


if __name__ == "__main__":
    cli(main)
