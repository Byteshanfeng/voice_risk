import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mvp_annotation_tool as annotation


class AnnotationTest(unittest.TestCase):
    def test_export_review_and_evaluate(self):
        obj = dict.fromkeys(annotation.META + list(annotation.FIELDS))
        obj.update(
            call_id="call",
            caller_number="8001",
            callee_number="09171234567",
            result_version=2,
            transcript_id="version",
            customer_type="lending",
            customer_type_confidence=0.95,
            is_lending_user=1,
            is_gaming_user=0,
            classification_status="lending_only",
            matched_groups=["L01", "L04"],
            matched_keywords=["repayment", "GCash"],
            segments=[
                dict(
                    start_ms=0,
                    end_ms=1500,
                    speaker_id="channel-1",
                    speaker_role="customer",
                    raw_text="Magbabayad ako sa GCash.",
                )
            ],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "review.csv"
            report = Path(directory) / "metrics.json"
            args = SimpleNamespace(
                output=path,
                caller_number="8001",
                callee_number="+639171234567",
                call_id="call",
                customer_type="lending",
                limit=1,
            )
            result = SimpleNamespace(returncode=0, stdout=json.dumps(obj) + "\n")
            with patch.object(annotation.subprocess, "run", return_value=result) as query:
                annotation.export(args)
            sql = query.call_args.kwargs["input"]
            for field, value in (
                ("caller_number", "8001"),
                ("callee_number", "09171234567"),
                ("call_id", "call"),
                ("customer_type", "lending"),
            ):
                self.assertIn(f"l.{field}=CONVERT(X'{value.encode().hex()}'", sql)
            self.assertIn("LIMIT 1", sql)
            self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"))
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                expected = [
                    "call_id",
                    "caller_number",
                    "callee_number",
                    "result_version",
                    "transcript_id",
                    "transcript_text",
                ]
                for field in annotation.FIELDS:
                    expected.extend(("pred_" + field, "correct_" + field))
                self.assertEqual(reader.fieldnames, expected + ["review_status", "reviewer_notes"])
                (row,) = reader
            self.assertIn("Magbabayad ako sa GCash.", row["transcript_text"])
            with path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=annotation.HEADERS)
                writer.writeheader()
                writer.writerow(row)
                writer.writerow(
                    dict(
                        row,
                        review_status="reviewed",
                        correct_is_lending_user="false",
                        correct_customer_type="other",
                    )
                )
                writer.writerow(
                    dict(
                        row,
                        call_id="second",
                        review_status="reviewed",
                        pred_is_gaming_user="0",
                        correct_is_gaming_user="true",
                    )
                )
            annotation.evaluate(SimpleNamespace(input=path, output=report))
            scores = json.loads(report.read_text())
            self.assertEqual(scores["reviewed_rows"], 2)
            self.assertEqual(scores["groups"]["lending"]["false_positive_rate"], 1)
            self.assertEqual(scores["groups"]["gaming"]["false_negative_rate"], 1)
            self.assertEqual(scores["fields"]["matched_groups"]["accuracy"], 1)
            self.assertEqual(scores["fields"]["customer_type"]["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
