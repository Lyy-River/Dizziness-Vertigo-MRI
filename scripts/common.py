from __future__ import annotations

import csv
import hashlib
import json
import itertools
import os
import re
import sys
from pathlib import Path

MODS = ("T1w", "T2w", "FLAIR")
DOMAINS = ("clinical", "blood", "biochemical", "ecg")
PID = re.compile(r"sub-[0-9]{3,}")
ROOT_FILES = ("dataset_description.json", "participants.tsv", "participants.json",
              "README", "README.md", "CHANGES", "LICENSE", ".bidsignore")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cli(main):
    os.umask(0o077)
    try:
        main()
    except (OSError, UnicodeError, csv.Error, json.JSONDecodeError, EOFError) as exc:
        sys.exit(f"Input/output error ({type(exc).__name__}). Check files and permissions.")
    except (ValueError, RuntimeError) as exc:
        sys.exit(f"Check failed: {exc}")


def separate(destination, *inputs):
    dst = destination.resolve()
    for path in inputs:
        src = path.resolve()
        require(src != dst and src not in dst.parents and dst not in src.parents,
                "Input, candidate and audit locations must be separate.")
    require(not dst.exists() and not destination.is_symlink(), "Use a new output location.")
    return dst


def no_links(root):
    require(root.is_dir(), "Expected an input directory.")
    for p in itertools.chain([root], root.rglob("*")):
        require(not p.is_symlink() and not getattr(p, "is_junction", lambda: False)(),
                "Use a materialized copy without links or junctions.")
        require(p.is_dir() or p.is_file(), "Unexpected file type.")


def read_table(path, required=()):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t" if path.suffix.lower() == ".tsv" else ",",
                                strict=True)
        fields = reader.fieldnames or []
        require(fields and len(fields) == len(set(fields)) and all(f.strip() == f and f for f in fields),
                "Missing, duplicate or malformed column names.")
        require(set(required) <= set(fields), "Missing required columns.")
        rows = list(reader)
    require(rows, "Empty input table.")
    for i, row in enumerate(rows, 2):
        require(None not in row and None not in row.values(), f"Malformed row {i}.")
    return fields, rows


def write_tsv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def index(rows, *columns):
    lookup = {}
    for i, row in enumerate(rows, 2):
        keys = tuple(row.get(col, "").strip() for col in columns)
        require(all(k and k.lower() not in {"na", "n/a", "nan", "null", "none"} for k in keys),
                f"Blank or missing key in row {i}.")
        key = keys[0] if len(keys) == 1 else keys
        require(key not in lookup, f"Duplicate key in row {i}.")
        lookup[key] = row
    return lookup


def participant_table(path, expected=None, required=()):
    fields, rows = read_table(path, ("participant_id", *required))
    by_id = index(rows, "participant_id")
    require(all(PID.fullmatch(row["participant_id"]) for row in rows),
            "Expected numeric BIDS participant labels.")
    if expected is not None:
        require(set(by_id) == set(expected), "Participant sets differ.")
    return fields, by_id


def tables(root):
    data = {}
    fields, ids = participant_table(root / "participants.tsv")
    data[Path("participants.tsv")] = (fields, ids)
    for name in DOMAINS:
        rel = Path("phenotype") / (name + ".tsv")
        data[rel] = participant_table(root / rel, ids)
        obj = json.loads((root / rel.with_suffix(".json")).read_text(encoding="utf-8-sig"))
        require(isinstance(obj, dict), "Invalid phenotype dictionary.")
    return data


def decisions(path):
    _, rows = participant_table(path, required=("final_decision",))
    labels = {p: r["final_decision"].strip().upper() for p, r in rows.items()}
    require(set(labels.values()) <= {"KEEP", "EXCLUDE"}, "Unresolved release decisions.")
    keep = {p for p, label in labels.items() if label == "KEEP"}
    require(keep, "No retained subjects.")
    return keep, rows


def timing(row):
    days = [row.get(k, "").strip() for k in ("admission_day", "discharge_day")]
    require(all(re.fullmatch(r"[+-]?[0-9]{1,6}(?:\.0+)?", s) for s in days),
            "Expected integer admission and discharge offsets.")
    a, d = (int(float(s)) for s in days)
    require(a <= d, "Admission follows discharge.")
    if d < 0:
        return "AFTER_DISCHARGE"
    if a <= 0:
        return "IN_EPISODE"
    return "BEFORE_ADMISSION" if a <= 60 else "TOO_EARLY"


def inventory(root, strict=True):
    no_links(root)
    data = tables(root)
    ids = set(data[Path("participants.tsv")][1])
    require({p.name for p in root.glob("sub-*") if p.is_dir()} == ids,
            "Subject directories and participant table differ.")
    files = {Path(name) for name in ROOT_FILES if (root / name).is_file()}
    require(Path("dataset_description.json") in files, "Missing dataset description.")
    for rel in data:
        files.add(rel)
        if rel.parent == Path("phenotype"):
            files.add(rel.with_suffix(".json"))
    for pid in ids:
        for mod in MODS:
            base = Path(pid) / "anat" / f"{pid}_{mod}"
            image = [base.with_suffix(ext) for ext in (".nii.gz", ".nii")
                     if (root / base.with_suffix(ext)).is_file()]
            sidecar = base.with_suffix(".json")
            require(len(image) == 1 and (root / sidecar).is_file(),
                    "Expected one image and sidecar per subject and modality.")
            files.update([image[0], sidecar])
    if strict:
        require(files == {p.relative_to(root) for p in root.rglob("*") if p.is_file()},
                "Unexpected files in dataset.")
    return data, sorted(files, key=lambda p: p.as_posix())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
