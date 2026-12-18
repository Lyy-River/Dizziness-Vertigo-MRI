from common import require


def nearest_result(records, item, admission, discharge):
    require(admission <= discharge, "Invalid hospitalization.")
    eligible = []
    for row in records:
        if row["item"] != item:
            continue
        minute = row.get("execution_minute")
        if minute is None:
            minute = row.get("result_minute")
        if minute is not None and admission <= minute <= discharge:
            eligible.append((abs(minute), row["value"]))
    if not eligible:
        return "n/a"
    minimum = min(distance for distance, _ in eligible)
    nearest = [value for distance, value in eligible if distance == minimum]
    return nearest[0] if len(nearest) == 1 else "n/a"
