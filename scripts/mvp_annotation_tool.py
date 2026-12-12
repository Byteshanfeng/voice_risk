#!/usr/bin/env python3
"""Export latest MySQL labels for review and evaluate completed annotation rows."""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

GROUPS = {
    "customer": ("customer_type", "customer_type_confidence", "classification_status"),
    "lending": ("is_lending_user",),
    "gaming": ("is_gaming_user",),
    "keywords": ("matched_groups", "matched_keywords"),
}
DECISIONS = {
    "customer": ("customer_type", "customer_type in (lending, gaming, both)"),
    "lending": ("is_lending_user", "is_lending_user = true"),
    "gaming": ("is_gaming_user", "is_gaming_user = true"),
    "keywords": ("matched_groups", "non-empty matched_groups"),
}
FIELDS = tuple(field for fields in GROUPS.values() for field in fields)
BOOL = {"is_lending_user", "is_gaming_user"}
NUMERIC = {"customer_type_confidence"}
JSON_ARRAY = {"matched_groups", "matched_keywords"}
META = ["call_id", "caller_number", "callee_number", "result_version", "transcript_id"]
HEADERS = META + ["transcript_text"] + [
    prefix + field for field in FIELDS for prefix in ("pred_", "correct_")
] + ["review_status", "reviewer_notes"]


def phone(raw):
    raw = raw.strip()
    match = re.fullmatch(r"(?:\+63|0063|63|0)?(9[0-9]{9})", re.sub(r"[\s()\-]", "", raw))
    return "0" + match[1] if match else raw


def config():
    env = os.environ.copy()
    path = Path(__file__).resolve().parents[1] / ".env"
    if path.is_file():
        for line in path.read_text().splitlines():
            if not line.strip() or line.lstrip().startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.strip()
            if len(value) >= 2 and value[0] in "\"'" and value[-1] == value[0]:
                value = value[1:-1]
            env.setdefault(key.strip(), value)
    return env


def export(args):
    env = config()
    env["MYSQL_PWD"] = env.get("MYSQL_PASSWORD", "")
    mysql = ["mysql", "--protocol=tcp", "--batch", "--raw", "--skip-column-names",
             "--default-character-set=utf8mb4", "--host", env.get("MYSQL_HOST", "127.0.0.1"),
             "--port", env.get("MYSQL_PORT", "3307"), "--user", env.get("MYSQL_USER", "voice_risk"),
             "--database", env.get("MYSQL_DATABASE", "voice_risk_mvp")]
    columns = [f"'{field}',l.{field}" for field in META + list(FIELDS)]
    columns.append("'segments',t.transcript_data->'$.segments'")
    query = ("SELECT JSON_OBJECT(" + ",".join(columns) + ") FROM call_labels l "
             "JOIN call_transcripts t USING(call_id,transcript_id) WHERE NOT EXISTS "
             "(SELECT 1 FROM call_labels n WHERE n.call_id=l.call_id AND n.result_version>l.result_version)")
    for key, value in [("caller_number", phone(args.caller_number)),
                       ("callee_number", phone(args.callee_number)), ("call_id", args.call_id),
                       ("customer_type", getattr(args, "customer_type", ""))]:
        if value:
            query += f" AND l.{key}=CONVERT(X'{value.encode().hex()}' USING utf8mb4)"
    query += f" ORDER BY l.created_at DESC,l.call_id LIMIT {args.limit};"
    rows = subprocess.run(mysql, input=query, capture_output=True, encoding="utf-8", env=env)
    if rows.returncode:
        raise ValueError(rows.stderr.strip())
    count = 0
    with args.output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=HEADERS)
        writer.writeheader()
        for line in rows.stdout.split('\n'):
            if not line:
                continue
            obj = json.loads(line)
            row = {key: obj[key] for key in META}
            row["transcript_text"] = "\n".join(
                f"[{s['start_ms']/1000:.3f}–{s['end_ms']/1000:.3f}s] "
                f"{s['speaker_id']} ({s['speaker_role']}): {s['raw_text'].strip()}" for s in obj["segments"]
            )
            for field in FIELDS:
                value = obj[field]
                row["pred_" + field] = json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
            row["review_status"] = "pending"
            writer.writerow(row)
            count += 1
    print(f"{count} calls exported to {args.output}")


def typed(field, value):
    value = value.strip()
    if not value or value.lower() == "null":
        return None
    if field in BOOL:
        if value.lower() in ("true", "1", "yes"):
            return True
        if value.lower() in ("false", "0", "no"):
            return False
        raise ValueError(f"{field} expects true, false, 1 or 0")
    if field in NUMERIC:
        number = Decimal(value)
        if not number.is_finite():
            raise ValueError(f"invalid {field}")
        return number
    if field in JSON_ARRAY:
        items = json.loads(value)
        if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
            raise ValueError(f"{field} expects a JSON array of strings")
        return frozenset(items)
    return value


def ratio(a, b):
    return round(a / b, 6) if b else None


def rates(counts):
    tp, tn, fp, fn = (counts[k] for k in ("tp", "tn", "fp", "fn"))
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "false_positive_rate": ratio(fp, fp + tn), "false_negative_rate": ratio(fn, fn + tp)}


def evaluate(args):
    pairs = {field: Counter() for field in FIELDS}
    exact = Counter()
    total = reviewed = 0
    csv.field_size_limit(sys.maxsize)
    with args.input.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(HEADERS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError("missing CSV columns: " + ", ".join(sorted(missing)))
        for row in reader:
            total += 1
            if row["review_status"].strip() != "reviewed":
                continue
            reviewed += 1
            for group, fields in GROUPS.items():
                group_correct = True
                for field in fields:
                    try:
                        pred = typed(field, row["pred_" + field])
                        correction = row["correct_" + field].strip()
                        truth = typed(field, correction) if correction else pred
                    except (ValueError, InvalidOperation) as error:
                        raise ValueError(f"CSV line {reader.line_num}, {field}: {error}") from error
                    pairs[field][truth, pred] += 1
                    group_correct &= truth == pred
                exact[group] += group_correct
    report = {
        "total_rows": total, "reviewed_rows": reviewed, "unreviewed_rows": total-reviewed,
        "method": {"accuracy": "Typed exact agreement. Groups also report all-fields exact agreement.",
                   "rates": "Boolean fields use true as positive. Other fields use micro one-vs-rest "
                            "over observed values including null. Group rates use the named decision.",
                   "undefined": "Null means the denominator is zero."},
        "groups": {}, "fields": {},
    }
    for group, fields in GROUPS.items():
        for field in fields:
            table = pairs[field]
            evaluated = sum(table.values())
            correct = sum(n for (truth, pred), n in table.items() if truth == pred)
            counts = Counter()
            if field in BOOL:
                for (truth, pred), n in table.items():
                    name = ("tp" if pred is True else "fn") if truth is True else ("fp" if pred is True else "tn")
                    counts[name] += n
            else:
                classes = {value for pair in table for value in pair}
                errors = evaluated - correct
                counts.update(tp=correct, fp=errors, fn=errors,
                              tn=evaluated * len(classes) - correct - 2*errors)
            report["fields"][field] = {"evaluated": evaluated, "accuracy": ratio(correct, evaluated), **rates(counts)}
        main_field, definition = DECISIONS[group]
        decision_counts = Counter()
        for (truth, pred), count in pairs[main_field].items():
            if main_field == "customer_type":
                correct_positive = truth in ("lending", "gaming", "both")
                predicted_positive = pred in ("lending", "gaming", "both")
            elif main_field == "matched_groups":
                correct_positive = bool(truth)
                predicted_positive = bool(pred)
            else:
                correct_positive = truth is True
                predicted_positive = pred is True
            if correct_positive:
                decision_counts["tp" if predicted_positive else "fn"] += count
            else:
                decision_counts["fp" if predicted_positive else "tn"] += count
        report["groups"][group] = {
            "positive_when": definition,
            "evaluated": sum(decision_counts.values()),
            "accuracy": ratio(decision_counts["tp"] + decision_counts["tn"], sum(decision_counts.values())),
            "all_fields_accuracy": ratio(exact[group], reviewed),
            **rates(decision_counts),
        }
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    args.output.write_text(payload + "\n", encoding="utf-8")
    print(f"Reviewed {reviewed}/{total}.  准确率 (Accuracy) / 误报率 (FPR) / 漏报率 (FNR)")
    for group, result in report["groups"].items():
        values = (result[k] for k in ("accuracy", "false_positive_rate", "false_negative_rate"))
        print(group, *(f"{v:.2%}" if v is not None else "N/A" for v in values), sep="\t")
    print(f"JSON report: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    ex = subs.add_parser("export", help="export latest predictions and raw Whisper turns")
    ex.add_argument("--output", type=Path, default=Path("annotations.csv"))
    ex.add_argument("--caller-number", default="")
    ex.add_argument("--callee-number", default="")
    ex.add_argument("--call-id", default="")
    ex.add_argument("--customer-type", default="")
    ex.add_argument("--limit", type=int, default=1000)
    ev = subs.add_parser("evaluate", help="score rows marked reviewed; use null to clear a prediction")
    ev.add_argument("--input", required=True, type=Path)
    ev.add_argument("--output", type=Path, default=Path("evaluation.json"))
    args = parser.parse_args()
    if args.command == "export" and args.limit < 0:
        parser.error("--limit must be non-negative")
    try:
        (export if args.command == "export" else evaluate)(args)
    except (OSError, ValueError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
