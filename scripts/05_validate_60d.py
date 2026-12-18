import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

from common import cli, decisions, participant_table, require


def classify(a, d):
    try:
        a, d = Decimal(a), Decimal(d)
    except InvalidOperation:
        raise ValueError("Malformed temporal offset.") from None
    require(all(v.is_finite() and v == v.to_integral_value() for v in (a, d)) and a <= d,
            "Invalid temporal interval.")
    if a <= 0 <= d:
        return "IN_EPISODE"
    require(0 < a <= 60, "MRI outside the final policy.")
    return "BEFORE_ADMISSION"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids-root", type=Path, required=True)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--expected-keep", type=int, default=477)
    parser.add_argument("--published-counts", action="store_true")
    args = parser.parse_args()
    root = args.bids_root
    _, subjects = participant_table(root / "participants.tsv")
    require(len(subjects) == args.expected_keep, "Unexpected cohort size.")
    require(subjects.keys() == {p.name for p in root.glob("sub-*") if p.is_dir()},
            "Subject directory mismatch.")
    if args.decisions:
        require(subjects.keys() == decisions(args.decisions)[0], "KEEP set mismatch.")
    _, visits = participant_table(root / "phenotype/clinical.tsv", subjects,
                                  ("admission_day", "discharge_day"))
    counts = Counter(classify(r["admission_day"], r["discharge_day"]) for r in visits.values())
    if args.published_counts:
        require(counts == {"IN_EPISODE": 460, "BEFORE_ADMISSION": 17},
                "Observed timing counts differ from the manuscript.")
    print("Temporal counts:", dict(counts))


if __name__ == "__main__":
    cli(main)
