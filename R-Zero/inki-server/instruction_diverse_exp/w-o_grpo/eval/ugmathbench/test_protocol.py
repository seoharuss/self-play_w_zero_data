"""CPU checks for official grading, version metrics, cache integrity and timeouts."""

import csv
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from common import (HERE, PRECISION, aggregate, atomic_json, digest, key,
                    load_official_grader, read_json, source_fingerprint,
                    summarize, variants, verify_assets)
from grade import grade_all, grade_partition
from run_eval import collect_csv, read_responses, snapshot


def item(identifier, version=1, completion=r"\boxed{2}", answer=None, answer_type=None):
    return {"id": identifier, "version": version, "subject": "Arithmetic",
            "topic": "fixture", "subtopic": "fixture", "level": "1",
            "problem": "A synthetic smoke fixture, not a benchmark item.",
            "answer": answer or ["2"], "answer_type": answer_type or ["NV"],
            "options": [[] for _ in (answer or ["2"])], "completion": completion}


def delayed_worker(connection):
    connection.send({"ready": True})
    while True:
        row = connection.recv()
        if row is None:
            return
        if row["id"] == "slow":
            time.sleep(0.3)
        connection.send({"result": (True, ["2"], ["2"])})


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grade_item = staticmethod(load_official_grader())

    def test_official_assets_and_full_coverage(self):
        lock = verify_assets()
        rows = variants(lock)
        self.assertEqual(lock["problems"], 5061)
        self.assertEqual(len(rows), 15183)
        self.assertEqual(len({key(row) for row in rows}), 15183)
        self.assertEqual({row["subject"] for row in rows}, set(lock["subjects"]))

    def test_official_numerical_and_multiple_answers(self):
        for row, expected in [
            (item("fraction", completion=r"\boxed{\frac{1}{2}}", answer=["0.5"]), True),
            (item("wrong", completion=r"\boxed{3}"), False),
            (item("multiple", completion=r"\boxed{1,2}", answer=["1", "2"], answer_type=["NV", "NV"]), True),
            (item("missing", completion=r"\boxed{1}", answer=["1", "2"], answer_type=["NV", "NV"]), False),
        ]:
            with self.subTest(row["id"]):
                self.assertEqual(bool(self.grade_item(row, PRECISION)[0]), expected)

    def test_official_ordered_and_unordered_lists(self):
        for answer_type, expected in [("OL", False), ("UOL", True)]:
            row = item("list", completion=r"\boxed{(2,1)}", answer=["(1,2)"], answer_type=[answer_type])
            self.assertEqual(bool(self.grade_item(row, PRECISION)[0]), expected)

    def test_metric_definitions(self):
        rows = []
        for index, correct in enumerate(([True, True, True], [True, True, False],
                                         [True, False, False], [False, False, False])):
            for v, value in enumerate(correct, 1):
                rows.append(dict(item(str(index), v), correctness=value))
        result = aggregate(rows)
        self.assertEqual(result["AAcc_pct"], 50)
        self.assertEqual(result["EAcc_pct"], 25)
        self.assertEqual(result["Delta_pp"], 25)
        self.assertEqual(result["RE_pct"], 100)
        self.assertEqual(result["Acc_version_pct"], {"1": 75, "2": 50, "3": 25})

    def test_overall_is_problem_weighted(self):
        rows = [dict(item(str(i), v), subject="A" if i == 0 else "B", correctness=i == 0)
                for i in range(3) for v in (1, 2, 3)]
        result = summarize(rows)
        self.assertAlmostEqual(result["overall"]["EAcc_pct"], 100 / 3)
        self.assertEqual(result["subjects"]["A"]["EAcc_pct"], 100)
        self.assertEqual(result["subjects"]["B"]["EAcc_pct"], 0)

    def test_incomplete_or_duplicate_versions_rejected(self):
        good = [dict(item("a", v), correctness=True) for v in (1, 2, 3)]
        for rows in ([], good[:-1], good + [good[0]]):
            with self.subTest(count=len(rows)), self.assertRaises(ValueError):
                aggregate(rows)

    def test_grading_and_resume_use_same_completion(self):
        rows = [item(str(i), v, completion=r"\boxed{2}" if i == 0 else r"\boxed{3}")
                for i in range(2) for v in (1, 2, 3)]
        with tempfile.TemporaryDirectory(prefix="ugmath_grade_") as temporary:
            result = grade_all(rows, temporary, workers=2)
            self.assertEqual(aggregate(result)["EAcc_pct"], 50)
            with patch("grade.grade_partition", side_effect=AssertionError("cached item regraded")):
                self.assertEqual(grade_all(rows, temporary, workers=2), result)
            rows[0] = dict(rows[0], completion=r"\boxed{4}")
            with self.assertRaises(ValueError):
                grade_all(rows, temporary, workers=2)

    def test_timeout_cannot_be_assigned_to_next_problem(self):
        with tempfile.TemporaryDirectory(prefix="ugmath_timeout_") as temporary:
            with patch("grade.worker", delayed_worker), patch("grade.JUDGE_TIMEOUT_SECONDS", 0.05):
                result = grade_partition(0, [item("slow"), item("fast")], Path(temporary))
            self.assertFalse(result[0]["correctness"])
            self.assertEqual(result[0]["grading_status"], "timeout")
            self.assertTrue(result[1]["correctness"])
            self.assertEqual(result[1]["grading_status"], "ok")

    def test_response_cache_requires_all_variants_and_correct_metadata(self):
        expected = [item("a", v) for v in (1, 2, 3)]
        for row in expected:
            row.pop("completion")
        responses = [dict(row, completion=r"\boxed{2}", prompt="fixture",
                          prompt_sha256=digest(b"fixture")) for row in expected]
        with tempfile.TemporaryDirectory(prefix="ugmath_cache_") as temporary:
            root = Path(temporary)
            path = root / "responses/shard0/batch0000.json"
            atomic_json(path, responses)
            self.assertEqual(read_responses(root, expected), responses)
            atomic_json(path, responses[:-1])
            with self.assertRaises(ValueError):
                read_responses(root, expected)
            responses[0]["answer"] = ["3"]
            atomic_json(path, responses)
            with self.assertRaises(ValueError):
                read_responses(root, expected)

    def test_csv_keeps_each_checkpoint_and_subject(self):
        rows = [dict(item("a", v), correctness=True) for v in (1, 2, 3)]
        with tempfile.TemporaryDirectory(prefix="ugmath_csv_") as temporary:
            root = Path(temporary)
            atomic_json(root / "iter0/summary.json", summarize(rows))
            atomic_json(root / "iter4/summary.json", summarize(rows))
            collect_csv(root)
            with (root / "ugmathbench_results.csv").open() as handle:
                scores = list(csv.DictReader(handle))
            self.assertEqual([row["Model"] for row in scores], ["Iter 0", "Iter 4"])
            self.assertEqual(scores[0]["EAcc_pct"], "100.000000")

    def test_snapshot_keeps_pinned_sources(self):
        with tempfile.TemporaryDirectory(prefix="ugmath_snapshot_") as temporary:
            destination = Path(temporary) / "source"
            snapshot(destination)
            for relative, sha in source_fingerprint().items():
                self.assertEqual(digest((destination / relative).read_bytes()), sha)
            self.assertEqual(read_json(destination / "assets.lock.json"), read_json(HERE / "assets.lock.json"))


if __name__ == "__main__":
    unittest.main()
