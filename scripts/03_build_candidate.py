import argparse
import shutil
from pathlib import Path

from common import cli, decisions, inventory, require, separate, timing, write_tsv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-bids-root", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument("--output-bids-root", required=True, type=Path)
    args = parser.parse_args()
    src = args.source_bids_root
    dst = separate(args.output_bids_root, src, args.decisions)
    keep, records = decisions(args.decisions)
    data, files = inventory(src, strict=False)
    visits = data[Path("phenotype/clinical.tsv")][1]
    require(records.keys() == visits.keys(), "Decisions must cover every candidate exactly once.")
    eligible = {pid for pid, row in visits.items() if timing(row) in {"IN_EPISODE", "BEFORE_ADMISSION"}}
    require(keep == eligible, "Decisions disagree with the final temporal rule.")
    dst.mkdir(parents=True)
    for rel in files:
        if rel.parts[0].startswith("sub-") and rel.parts[0] not in keep:
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel in data:
            fields, by_id = data[rel]
            write_tsv(target, fields, [row for pid, row in by_id.items() if pid in keep])
        else:
            shutil.copyfile(src / rel, target)
    inventory(dst)
    print("Retained:", len(keep), "Excluded:", len(records) - len(keep))


if __name__ == "__main__":
    cli(main)
