import argparse
import gzip
import json
import re
import struct
from collections import Counter
from pathlib import Path

from common import cli, inventory, no_links, require, separate, sha256, write_tsv

FORBIDDEN_JSON_KEYS = {
    "PatientName", "PatientBirthDate", "PatientBirthTime",
    "AccessionNumber", "StudyInstanceUID", "SeriesInstanceUID",
    "SOPInstanceUID", "FrameOfReferenceUID",
    "StudyDate", "SeriesDate", "AcquisitionDate", "ContentDate",
    "StudyTime", "SeriesTime", "AcquisitionTime", "ContentTime",
}

DEIDENTIFIED_INSTITUTION_FIELDS = {
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
}


FORBIDDEN_JSON_KEYS.update({
    "AcquisitionDateTime", "ReferringPhysicianName", "OperatorsName", "OtherPatientIDs",
    "PatientAddress", "PatientTelephoneNumbers", "SourceFile", "StudyID", "PatientComments",
    "PerformingPhysicianName", "BirthDate", "dob", "name",
    "person_key", "study_key", "visit_key", "subject_key", "episode_key", "medicalrecordnumber",
    "hospital_id", "full_name", "email", "phone", "address", "patient_number", "birth_year",
})
DATE_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}[-/.]?(?:0[1-9]|1[0-2])[-/.]?(?:0[1-9]|[12]\d|3[01])(?:\d{6})?(?!\d)")
TIME_TOKEN_RE = re.compile(r"\bTime\s*=", re.I)
PATH_RE = re.compile(r"(?:[a-z]:[\\/]|\\\\|(?:^|[\s=])/(?:[^/\s]+/)+)", re.I)
NONNUMERIC_LABEL_RE = re.compile(r"\bsub-(?![0-9]+\b)[A-Za-z0-9]+", re.I)
UID_RE = re.compile(r"\b\d+(?:\.\d+){4,}\b")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}")


def norm(key):
    return re.sub("[^a-z0-9]", "", key.lower())


BLOCKED = {norm(k) for k in FORBIDDEN_JSON_KEYS}
INSTITUTION = {norm(k) for k in DEIDENTIFIED_INSTITUTION_FIELDS}


def scan_string(text, issues):
    for category, pattern in (("date", DATE_RE), ("time_token", TIME_TOKEN_RE),
                              ("path", PATH_RE), ("nonpublic_label", NONNUMERIC_LABEL_RE),
                              ("possible_uid", UID_RE), ("email", EMAIL_RE)):
        if pattern.search(str(text)):
            issues[category] += 1


def scan_field(key, value, issues, pid=None):
    k = norm(key)
    val = str(value).strip()
    if k in BLOCKED or k.endswith("instanceuid"):
        issues["restricted_field"] += 1
    if k in INSTITUTION and val != "deidentified":
        issues["institution"] += 1
    if k in {"deviceserialnumber", "stationname"} and not re.fullmatch(r"scanner-[0-9]+", val):
        issues["scanner"] += 1
    if k == "patientid" and (not pid or val != pid):
        issues["identifier"] += 1
    if k == "patientsex" and val not in {"M", "F"}:
        issues["sex"] += 1
    if k in {"patientage", "age", "ageatmri", "ageatadmission"} and val.lower() != "n/a":
        match = re.fullmatch(r"([0-9]{1,3})(?:[Yy]|\.0+)?", val)
        if not match or int(match[1]) > 89:
            issues["age"] += 1


def scan_json(obj, issues, pid):
    if isinstance(obj, dict):
        for key, value in obj.items():
            scan_string(key, issues)
            scan_field(key, value, issues, pid)
            scan_json(value, issues, pid)
    elif isinstance(obj, list):
        for value in obj:
            scan_json(value, issues, pid)
    elif isinstance(obj, (str, int)):
        scan_string(obj, issues)


def nifti_text_fields(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        hdr = stream.read(544)
    require(len(hdr) >= 352, "Truncated NIfTI header.")
    sizes = [struct.unpack(fmt, hdr[:4])[0] for fmt in ("<i", ">i")]
    if 348 in sizes:
        require(hdr[344:348] == b"n+1\x00", "Invalid single-file NIfTI-1 magic.")
        spans = [(4, 32), (148, 228), (228, 252), (328, 344)]
        offset = 348
    else:
        require(540 in sizes and len(hdr) >= 544 and hdr[4:8] == b"n+2\x00",
                "Invalid single-file NIfTI-2 header.")
        spans = [(240, 320), (320, 344), (508, 524)]
        offset = 540
    require(hdr[offset] == 0, "NIfTI extension detected.")
    return [hdr[a:b].replace(b"\x00", b" ").decode("latin1") for a, b in spans]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids-root", required=True, type=Path)
    parser.add_argument("--reference-bids-root", type=Path)
    parser.add_argument("--expected-subjects", type=int, default=477)
    parser.add_argument("--output-report", required=True, type=Path)
    args = parser.parse_args()
    root, ref = args.bids_root, args.reference_bids_root
    if ref:
        no_links(ref)
    report = separate(args.output_report, root, *([ref] if ref else []))
    data, files = inventory(root)
    require(len(data[Path("participants.tsv")][1]) == args.expected_subjects,
            "Unexpected participant count.")
    issues = Counter()
    for rel, (fields, rows) in data.items():
        for key in fields:
            scan_string(key, issues)
        for pid, row in rows.items():
            for key, value in row.items():
                scan_field(key, value, issues, pid)
                scan_string(value, issues)
    for rel in files:
        p = root / rel
        imaging = rel.parts[0].startswith("sub-")
        if p.suffix == ".json":
            obj = json.loads(p.read_text(encoding="utf-8-sig"))
            require(isinstance(obj, dict), "Invalid JSON object.")
            if imaging:
                if not {"PatientID", "PatientSex"} <= obj.keys():
                    issues["missing_release_fields"] += 1
                scan_json(obj, issues, rel.parts[0])
            else:
                for key in obj:
                    if norm(key) in BLOCKED - {"name", "age"}:
                        issues["metadata_key"] += 1
        elif imaging:
            for field in nifti_text_fields(p):
                scan_string(field, issues)
        if imaging and ref and (not (ref / rel).is_file() or sha256(p) != sha256(ref / rel)):
            issues["reference_mismatch"] += 1
    write_tsv(report, ["finding", "count"],
              [dict(finding=k, count=n) for k, n in sorted(issues.items())]
              or [dict(finding="screen_flags", count=0)])
    print("Screen flags:", sum(issues.values()))
    if issues:
        raise SystemExit(2)


if __name__ == "__main__":
    cli(main)
