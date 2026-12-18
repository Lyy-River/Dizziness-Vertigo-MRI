import argparse
import csv
import io
import re
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

DOMAINS = ("clinical", "blood", "biochemical", "ecg")
FIELDS = ("file", "variable", "n_total", "n_available", "n_missing", "missing_percent")


def table(stream, name, missing, expected):
    reader = csv.DictReader(stream, delimiter="\t", strict=True)
    fields = reader.fieldnames or []
    if len(set(fields)) != len(fields) or "participant_id" not in fields or len(fields) < 2:
        raise ValueError(f"{name}: invalid columns")
    fields = [k for k in fields if k != "participant_id"]
    if any(not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_.-]*", k) for k in fields):
        raise ValueError(f"{name}: invalid variable name")
    counts = dict.fromkeys(fields, 0)
    ids = set()
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"{name}: malformed row {reader.line_num}")
        key = row["participant_id"]
        if not re.fullmatch(r"sub-[0-9]{3,}", key) or key in ids:
            raise ValueError(f"{name}: invalid or duplicate ID at row {reader.line_num}")
        ids.add(key)
        for k in fields:
            counts[k] += row[k].strip().casefold() in missing
    if len(ids) != expected or not ids:
        raise ValueError(f"{name}: expected {expected} participants, found {len(ids)}")
    return ids, counts


def summarize(source, expected, missing):
    rows = []
    reference = None
    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(source)) if source.is_file() else None
        folder = source / "phenotype" if (source / "phenotype").is_dir() else source
        for domain in DOMAINS:
            name = domain + ".tsv"
            if archive:
                matches = [p for p in archive.infolist() if p.filename in (name, "phenotype/" + name)]
                if len(matches) != 1:
                    raise ValueError(f"Expected one {name}")
                raw = archive.open(matches[0])
            else:
                raw = (folder / name).open("rb")
            with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
                ids, counts = table(stream, name, missing, expected)
            if reference is not None and ids != reference:
                raise ValueError(f"{name}: participant set mismatch")
            reference = ids
            n = len(ids)
            for variable, count in counts.items():
                rows.append((f"phenotype/{name}", variable, n, n-count, count, f"{100*count/n:.2f}"))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "--bids-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-subjects", type=int, default=477)
    parser.add_argument("--also-missing", action="append", default=[])
    args = parser.parse_args()
    missing = {"", "n/a", "nan"} | {v.strip().casefold() for v in args.also_missing}
    rows = summarize(args.input, args.expected_subjects, missing)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
    print("Variables:", len(rows), "Denominator:", args.expected_subjects)


if __name__ == "__main__":
    main()
