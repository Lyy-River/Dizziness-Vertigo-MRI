from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from common import cli, index, no_links, read_table, require, separate, write_tsv
from linkage import crosswalk


PLACEHOLDER_WORDS = {
    "", "n/a", "na", "nan", "none", "null", "unknown",
    "deidentified", "de-identified", "anonymized", "anonymous",
    "not available", "not_applicable",
}
SUBJECT_RE = re.compile(r"^sub-[a-z0-9]+$", re.I)
SCANNER_RE = re.compile(r"^scanner-\d+$", re.I)
ZERO_RE = re.compile(r"^0+$")
DATE8_RE = re.compile(r"(?<!\d)((?:19|20)\d{6})(?!\d)")
DATE14_RE = re.compile(r"(?<!\d)((?:19|20)\d{12})(?!\d)")


def clean(x: Any) -> str:
    return "" if x is None else str(x).strip()


def is_placeholder(v: Any) -> bool:
    s = clean(v)
    low = s.lower()
    if low in PLACEHOLDER_WORDS:
        return True
    if SUBJECT_RE.fullmatch(s):
        return True
    if SCANNER_RE.fullmatch(s):
        return True
    if ZERO_RE.fullmatch(s):
        return True
    return False


def normalize_sex(v: Any):
    if is_placeholder(v):
        return None
    s = clean(v).strip().upper()
    mapping = {
        "M": "M", "MALE": "M", "男": "M",
        "F": "F", "FEMALE": "F", "女": "F",
    }
    return mapping.get(s)


def parse_age(v: Any):
    if is_placeholder(v):
        return None
    s = clean(v)
    m = re.fullmatch(r"(\d{1,3})(?:[Yy岁]|\.0+)?", s)
    if not m:
        return None
    x = int(m.group(1))
    return x if 0 <= x <= 120 else None


def parse_date(v: Any):
    if is_placeholder(v):
        return None
    s = clean(v)
    for candidate in [s, s[:10], s[:19]]:
        for fmt in [
            "%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d", "%Y%m%d",
            "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
        ]:
            try:
                return datetime.strptime(candidate, fmt).date()
            except ValueError:
                pass
    m = DATE14_RE.search(s)
    if m:
        try:
            return datetime.strptime(m.group(1)[:8], "%Y%m%d").date()
        except ValueError:
            pass
    m = DATE8_RE.search(s)
    if m:
        try:
            return datetime.strptime(m.group(1), "%Y%m%d").date()
        except ValueError:
            pass
    return None


def normalize_name(v: Any):
    if is_placeholder(v):
        return None
    s = clean(v)
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[\s_\-\^,.;:/\\]+", "", s)
    return s.casefold() or None


def scripts_compatible(a: str, b: str) -> bool:
    def has_cjk(s):
        return any("\u4e00" <= ch <= "\u9fff" for ch in s)
    return has_cjk(a) == has_cjk(b)


def json_study_date(obj):
    for k in [
        "StudyDate", "AcquisitionDate", "AcquisitionDateTime",
        "SeriesDate", "ContentDate",
    ]:
        if k in obj:
            d = parse_date(obj[k])
            if d:
                return d
    return None


def unique_nonnull(values):
    return sorted({x for x in values if x is not None}, key=lambda x: str(x))


def status_equal(a, b):
    if a is None or b is None:
        return "NOT_COMPARABLE"
    return "MATCH" if a == b else "MISMATCH"


def age_status(a, b):
    if a is None or b is None:
        return "NOT_COMPARABLE"
    d = abs(int(a) - int(b))
    if d == 0:
        return "MATCH_EXACT"
    if d == 1:
        return "MATCH_WITHIN_1Y"
    return "MISMATCH"


def optional(value):
    return None if is_placeholder(value) else clean(value)


def study_values(folder):
    paths = sorted(folder.glob("*.json"))
    require(paths, "A selected study has no sidecars.")
    records = []
    for path in paths:
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
        require(isinstance(obj, dict), "Sidecar must contain an object.")
        records.append({
            "sex": normalize_sex(obj.get("PatientSex")),
            "age": parse_age(obj.get("PatientAge")),
            "name": normalize_name(obj.get("PatientName")),
            "birth_date": parse_date(obj.get("PatientBirthDate")),
            "person_key": optional(obj.get("PatientID")),
            "study_date": json_study_date(obj),
            "study_uid": optional(obj.get("StudyInstanceUID")),
        })
    result = {}
    for field in records[0]:
        vals = unique_nonnull(r[field] for r in records)
        require(len(vals) <= 1, f"Conflicting {field} within selected study.")
        result[field] = vals[0] if vals else None
    return result


def compare(clinical, raw, selected, check_id):
    name = normalize_name(clinical.get("name"))
    status = {
        "sex": status_equal(normalize_sex(clinical.get("sex")), raw["sex"]),
        "age": age_status(parse_age(clinical.get("age")), raw["age"]),
        "name": status_equal(name, raw["name"]),
        "birth_date": status_equal(parse_date(clinical.get("birth_date")), raw["birth_date"]),
    }
    if name and raw["name"] and not scripts_compatible(name, raw["name"]):
        status["name"] = "NOT_COMPARABLE_DIFFERENT_SCRIPT"
    if check_id:
        status["person_key"] = status_equal(optional(selected["person_key"]), raw["person_key"])
    has_evidence = any(v.startswith("MATCH") for v in status.values())
    status["study_date"] = status_equal(parse_date(selected["study_date"]), raw["study_date"])
    if "MISMATCH" in status.values():
        status["overall"] = "BLOCKER"
    elif not has_evidence or status["study_date"] != "MATCH":
        status["overall"] = "REVIEW"
    else:
        status["overall"] = "CONSISTENT"
    return status


def main():
    parser = argparse.ArgumentParser()
    for key in ("previous-crosswalk", "renumber-crosswalk", "clinical", "sidecars", "report"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--expected-subjects", type=int, default=477)
    parser.add_argument("--compare-person-key", action="store_true",
                        help="Compare shared person identifiers.")
    args = parser.parse_args()
    output = separate(args.report, args.sidecars, args.clinical, args.previous_crosswalk,
                      args.renumber_crosswalk)
    no_links(args.sidecars)
    selected = crosswalk(args.previous_crosswalk, args.renumber_crosswalk, args.expected_subjects)
    _, dates = read_table(args.previous_crosswalk, ("study_date",))
    dates = index(dates, "old_public_id")
    fields, rows = read_table(args.clinical)
    by_episode = "person_key" in fields and "visit_key" in fields
    lookup = index(rows, "person_key", "visit_key") if by_episode else index(rows, "participant_id")
    counts = Counter()
    seen_uids = set()
    seen_studies = set()
    for link in selected:
        link["study_date"] = dates[link["old_public_id"]]["study_date"]
        key = (link["person_key"], link["visit_key"]) if by_episode else link["participant_id"]
        require(key in lookup, "Selected clinical record absent.")
        record = lookup[key]
        if "episode_key" in record:
            require(record["episode_key"] == link["episode_key"], "Clinical episode mismatch.")
        study = args.sidecars / link["study_key"]
        require(study.resolve() not in seen_studies, "Repeated sidecar group.")
        seen_studies.add(study.resolve())
        raw = study_values(study)
        if raw["study_uid"]:
            require(raw["study_uid"] not in seen_uids, "Study reused across links.")
            seen_uids.add(raw["study_uid"])
        result = compare(record, raw, link, args.compare_person_key)
        counts.update(result.items())
    write_tsv(output, ["field", "status", "count"],
              (dict(field=k, status=s, count=n) for (k, s), n in sorted(counts.items())))
    print("Selected studies:", len(selected), "Consistent:", counts["overall", "CONSISTENT"])
    if counts["overall", "BLOCKER"] or counts["overall", "REVIEW"]:
        raise SystemExit(2)


if __name__ == "__main__":
    cli(main)
