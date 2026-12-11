#!/usr/bin/env python3
"""Compare offline rule replays to adjudicated truth; never connects to a store."""
import argparse
import json
import math
from pathlib import Path


FIELDS = (
    "contact_type", "valid_contact", "identity_verified", "ptp_flag",
    "ptp_amount", "ptp_deadline", "ptp_method", "compliance_violation",
    "emotion_label", "emotion_trend",
)


def indexed(rows):
    result = {}
    for row in rows:
        key = row["call_id"]
        if key in result:
            raise ValueError(f"Duplicate call_id: {key}")
        result[key] = row
    return result


def matches(field, actual, expected):
    # Core JSON uses float PHP; compare to cent-level monetary truth without
    # treating the binary representation of 945.68 as an annotation error.
    if field == "ptp_amount" and actual is not None and expected is not None:
        return math.isfinite(actual) and math.isclose(actual, expected, rel_tol=0, abs_tol=0.005)
    return actual == expected


def compare(before, after, truth):
    if before.keys() != after.keys() or before.keys() != truth.keys():
        raise ValueError("Before, after and truth must contain exactly the same call_ids")
    metrics, corrections, regressions, remaining = {}, [], [], []
    for field in FIELDS:
        totals = [0, 0]
        for key, expected in truth.items():
            old = before[key]["rule_labels"][field]
            new = after[key]["rule_labels"][field]
            old_ok = matches(field, old, expected[field])
            new_ok = matches(field, new, expected[field])
            totals[0] += old_ok
            totals[1] += new_ok
            change = {"call_id": key, "field": field, "before": old,
                      "after": new, "truth": expected[field]}
            if not old_ok and new_ok:
                corrections.append(change)
            if old_ok and not new_ok:
                regressions.append(change)
            if not new_ok:
                remaining.append(change)
        metrics[field] = {"before_correct": totals[0], "after_correct": totals[1], "total": len(truth)}
    exact = lambda replay: sum(all(matches(f, row["rule_labels"][f], truth[k][f]) for f in FIELDS)
                               for k, row in replay.items())
    return {"metrics": metrics, "exact_calls": {"before": exact(before), "after": exact(after)},
            "corrected_fields": corrections, "regressed_fields": regressions, "remaining_errors": remaining}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--truth", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    read_replay = lambda path: indexed(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    truth = indexed(row for path in args.truth for row in json.loads(path.read_text()))
    report = compare(read_replay(args.before), read_replay(args.after), truth)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for field, values in report["metrics"].items():
        print(f"{field}: {values['before_correct']}/{values['total']} -> {values['after_correct']}/{values['total']}")
    print(f"Exact calls across {len(FIELDS)} adjudicated fields: {report['exact_calls']}")
    print(f"Corrected fields: {len(report['corrected_fields'])}; regressed fields: {len(report['regressed_fields'])}")


if __name__ == "__main__":
    main()
