import re
from common import PID, index, read_table, require

FIELDS = ("old_public_id", "subject_key", "study_id", "study_key", "person_key",
          "visit_key", "episode_key", "episode_relation")


def crosswalk(previous, renumber, expected):
    _, source = read_table(previous, FIELDS)
    _, changes = read_table(renumber, ("old_public_id", "new_public_id"))
    old = index(source, "old_public_id")
    ren = index(changes, "old_public_id")
    require(len(ren) == expected > 0 and ren.keys() <= old.keys(),
            "Invalid retained count or missing source record.")
    require(all(PID.fullmatch(k) for k in old), "Invalid original label.")
    require(len({int(k[4:]) for k in old}) == len(old), "Ambiguous numeric labels.")
    selected = []
    for i, key in enumerate(sorted(ren, key=lambda k: int(k[4:])), 1):
        row = {field: old[key][field].strip() for field in FIELDS}
        change = ren[key]
        require(change["new_public_id"] == f"sub-{i:03d}", "Noncontiguous renumbering.")
        if "subject_key" in change:
            require(change["subject_key"].strip() == row["subject_key"],
                    "Source subject does not agree with renumbering.")
        require(row["episode_key"] == f"{row['person_key']}::{row['visit_key']}"
                and row["visit_key"] and "::" not in row["person_key"] + row["visit_key"],
                "Invalid composite episode key.")
        require(re.fullmatch(r"[A-Za-z0-9_-]+", row["study_key"]), "Invalid study token.")
        require(row["episode_relation"] in {"IN_EPISODE", "BEFORE_ADMISSION"},
                "Invalid selected temporal relation.")
        row["participant_id"] = change["new_public_id"]
        selected.append(row)
    for field in ("subject_key", "study_id", "study_key", "person_key", "episode_key"):
        index(selected, field)
    return selected
