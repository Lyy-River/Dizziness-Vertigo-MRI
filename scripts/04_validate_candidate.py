import argparse
from pathlib import Path

from common import MODS, cli, decisions, inventory, require, timing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids-root", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--check-review-basis", action="store_true",
                        help="Check clinician review for days 31 to 60.")
    args = parser.parse_args()
    keep, records = decisions(args.decisions)
    data, files = inventory(args.bids_root)
    visits = data[Path("phenotype/clinical.tsv")][1]
    require(keep == visits.keys(), "Candidate differs from the KEEP set.")
    for pid, row in visits.items():
        require(timing(row) in {"IN_EPISODE", "BEFORE_ADMISSION"}, "Ineligible visit.")
        if args.check_review_basis and float(row["admission_day"]) > 30:
            require(records[pid].get("decision_basis") == "CLINICIAN_REVIEW",
                    "Missing clinician review for a retained late pre-admission case.")
    print("Participants:", len(keep), "Image pairs with sidecars:", len(keep) * len(MODS),
          "Files:", len(files))


if __name__ == "__main__":
    cli(main)
