from __future__ import annotations

import argparse
import gzip
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from common import MODS, cli, read_table, require, write_tsv
from example_phenotypes import nearest_result

HERE = Path(__file__).resolve().parent


def volume(changed=False):
    hdr = bytearray(352)
    struct.pack_into("<i", hdr, 0, 348)
    struct.pack_into("<8h", hdr, 40, 3, 2, 2, 2, 1, 1, 1, 1)
    struct.pack_into("<hh", hdr, 70, 2, 8)
    struct.pack_into("<8f", hdr, 76, *([1.0] * 8))
    struct.pack_into("<ff", hdr, 108, 352, 1)
    hdr[123] = 2
    struct.pack_into("<h", hdr, 254, 1)
    struct.pack_into("<12f", hdr, 280, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0)
    hdr[344:348] = b"n+1\x00"
    return bytes(hdr) + bytes([int(changed), 1, 2, 3, 4, 5, 6, 7])


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def table(path, rows):
    write_tsv(path, list(rows[0]), rows)


def fixtures(base):
    src = base / "source"
    save_json(src / "dataset_description.json",
              {"Name": "Synthetic layout test only", "BIDSVersion": "1.11.2"})
    previous, changes, visits, people, clinical, decisions = [], [], [], [], [], []
    for i, (a, d) in enumerate([(-2, 3), (60, 63), (61, 64), (-7, -1)], 1):
        pid = f"sub-{i:03d}"
        sex = "F" if i % 2 else "M"
        people.append(dict(participant_id=pid, sex=sex, age=40+i))
        clinical.append(dict(participant_id=pid, admission_day=a, discharge_day=d))
        decisions.append(dict(participant_id=pid, final_decision="KEEP" if i <= 2 else "EXCLUDE",
                              decision_basis="CLINICIAN_REVIEW" if i == 2 else "RULE"))
        for mod in MODS:
            stem = src / pid / "anat" / f"{pid}_{mod}"
            save_json(stem.with_suffix(".json"),
                      dict(PatientID=pid, PatientSex=sex, PatientAge=40+i,
                           StationName="scanner-01", InstitutionName="deidentified"))
            stem.with_suffix(".nii.gz").write_bytes(gzip.compress(volume(), mtime=0))
        if i > 2:
            continue
        key = f"DEMO{i}"
        study = f"EXAMPLE{i}"
        date = f"2000-01-0{i}"
        episode = dict(person_key=key, visit_key="V1", episode_key=f"{key}::V1")
        old = f"sub-{i*10:03d}"
        previous.append(dict(old_public_id=old, subject_key=f"TEST{i}", study_id=f"SCAN{i}",
                             study_key=study, study_date=date, **episode,
                             episode_relation="IN_EPISODE" if i == 1 else "BEFORE_ADMISSION"))
        changes.append(dict(old_public_id=old, new_public_id=pid, subject_key=f"TEST{i}"))
        visits.append(dict(**episode, sex=sex, age=40+i+(i == 2), name=f"TEST^CASE{i}"))
        for mod in MODS:
            save_json(base / "sidecars" / study / (mod + ".json"),
                      dict(PatientID=key, PatientName=f"TEST CASE{i}", PatientSex=sex,
                           PatientAge=f"{40+i:03d}Y", StudyDate=date, StudyInstanceUID=f"FAKE{i}"))
    table(base / "previous.tsv", previous[::-1])
    table(base / "renumber.tsv", changes)
    table(base / "visits.tsv", visits)
    table(base / "decisions.tsv", decisions)
    table(src / "participants.tsv", people)
    labs = [{"item": "A", "execution_minute": -5, "value": 7},
            {"item": "A", "result_minute": 5, "value": 9},
            {"item": "A", "execution_minute": 60*1440, "value": 11}]
    blood = [dict(participant_id=r["participant_id"],
                  example_test=nearest_result(labs, "A", r["admission_day"]*1440,
                                              r["discharge_day"]*1440)) for r in clinical]
    for domain, rows in (("clinical", clinical), ("blood", blood),
                         ("biochemical", [dict(participant_id=p["participant_id"], marker=0)
                                          for p in people]),
                         ("ecg", [dict(participant_id=p["participant_id"], finding="n/a")
                                  for p in people])):
        path = src / "phenotype" / (domain + ".tsv")
        table(path, rows)
        save_json(path.with_suffix(".json"), {k: {"Description": "Synthetic test column"}
                                              for k in rows[0] if k != "participant_id"})
    return src


def run(base, script, *args):
    subprocess.run([sys.executable, "-B", str(HERE / script), *map(str, args)], cwd=base,
                   check=True)


def demo(base):
    fixtures(base)
    links = ["--previous-crosswalk", "previous.tsv", "--renumber-crosswalk", "renumber.tsv",
             "--expected-subjects", "2"]
    run(base, "01_check_crosswalk.py", *links)
    run(base, "02_audit_linkage.py", *links, "--clinical", "visits.tsv", "--sidecars",
        "sidecars", "--compare-person-key", "--report", "audit.tsv")
    run(base, "03_build_candidate.py", "--source-bids-root", "source", "--decisions",
        "decisions.tsv", "--output-bids-root", "candidate")
    root = ["--bids-root", "candidate"]
    run(base, "04_validate_candidate.py", *root, "--decisions", "decisions.tsv",
        "--check-review-basis")
    run(base, "05_validate_60d.py", *root, "--decisions", "decisions.tsv", "--expected-keep", "2")
    run(base, "06_privacy_qc.py", *root, "--expected-subjects", "2", "--reference-bids-root",
        "source", "--output-report", "screen.tsv")
    run(base, "07_manifest.py", *root, "--output-dir", "hashes")
    run(base, "completeness.py", *root, "--expected-subjects", "2", "--output", "summary.tsv")
    _, rows = read_table(base / "summary.tsv")
    missing = {r["variable"]: r["missing_percent"] for r in rows}
    require(missing["example_test"] == "50.00" and missing["marker"] == "0.00"
            and missing["finding"] == "100.00", "Unexpected synthetic result.")
    print("Synthetic checks passed.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, help="Synthetic output directory.")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True)
        demo(args.out)
    else:
        with tempfile.TemporaryDirectory() as folder:
            demo(Path(folder))


if __name__ == "__main__":
    cli(main)
