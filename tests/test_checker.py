"""Automated unit tests for the groundedness checker and CLI."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from checker import check_groundedness, split_claims
from main import main

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestGroundednessChecker(unittest.TestCase):
    """Core verification tests for check_groundedness and CLI behavior."""

    def test_fully_supported_answer(self) -> None:
        reference = "Our support team operates Monday to Friday, from 9 AM to 6 PM."
        answer = "Our support team operates from Monday to Friday."

        result = check_groundedness(reference, answer)

        self.assertEqual(result["overall_verdict"], "supported")
        self.assertEqual(len(result["claims"]), 1)
        self.assertEqual(result["claims"][0]["verdict"], "supported")
        self.assertEqual(result["claims"][0]["evidence"], reference)

    def test_unsupported_answer_off_topic_and_unverified(self) -> None:
        reference = "Customers can return unused products within 30 days."
        answer = "All customers receive a lifetime warranty and complimentary express shipping."

        result = check_groundedness(reference, answer)

        self.assertEqual(result["overall_verdict"], "unsupported")
        self.assertTrue(all(c["verdict"] == "unsupported" for c in result["claims"]))

    def test_partially_supported_compound_answer(self) -> None:
        reference = "Customers can return unused products within 30 days."
        answer = "Customers can return unused products within 30 days and receive a full refund."

        result = check_groundedness(reference, answer)

        self.assertEqual(result["overall_verdict"], "partially_supported")
        self.assertEqual(len(result["claims"]), 2)
        self.assertEqual(result["claims"][0]["verdict"], "supported")
        self.assertEqual(result["claims"][0]["evidence"], reference)
        self.assertEqual(result["claims"][1]["verdict"], "unsupported")
        self.assertIsNone(result["claims"][1]["evidence"])

    def test_single_claim_partially_supported_with_extra_promise(self) -> None:
        reference = "Customers can return unused products within 30 days."
        answer = "Customers can return unused products within 30 days with free return shipping."

        result = check_groundedness(reference, answer)

        self.assertEqual(result["overall_verdict"], "partially_supported")
        self.assertEqual(len(result["claims"]), 1)
        self.assertEqual(result["claims"][0]["verdict"], "partially_supported")

    def test_numerical_contradiction(self) -> None:
        reference = "Customers can return unused products within 30 days."
        answer = "Customers can return products within 90 days."

        result = check_groundedness(reference, answer)

        self.assertEqual(result["overall_verdict"], "unsupported")
        self.assertEqual(len(result["claims"]), 1)
        self.assertEqual(result["claims"][0]["verdict"], "unsupported")
        self.assertTrue(result["claims"][0]["contradiction"])
        self.assertIn("90", result["claims"][0]["explanation"])

    def test_negation_contradiction(self) -> None:
        reference = "Refunds are not available for used products."
        answer = "Refunds are available for used products."

        result = check_groundedness(reference, answer)

        self.assertEqual(result["overall_verdict"], "unsupported")
        self.assertEqual(len(result["claims"]), 1)
        self.assertEqual(result["claims"][0]["verdict"], "unsupported")
        self.assertTrue(result["claims"][0]["contradiction"])

    def test_antonym_and_scope_broadening_contradictions(self) -> None:
        reference = "Customers can return unused products within 30 days."
        answer_used = "Customers can return used products within 30 days."
        answer_all = "Customers can return all products within 30 days."

        res_used = check_groundedness(reference, answer_used)
        res_all = check_groundedness(reference, answer_all)

        self.assertEqual(res_used["claims"][0]["verdict"], "unsupported")
        self.assertTrue(res_used["claims"][0]["contradiction"])
        self.assertEqual(res_all["claims"][0]["verdict"], "unsupported")
        self.assertTrue(res_all["claims"][0]["contradiction"])

    def test_empty_answer_and_empty_reference(self) -> None:
        res_empty_ans = check_groundedness(
            "Customers can return unused products within 30 days.", ""
        )
        self.assertEqual(res_empty_ans["overall_verdict"], "unsupported")
        self.assertEqual(res_empty_ans["claims"], [])
        self.assertEqual(res_empty_ans["summary"]["total_claims"], 0)

        res_empty_ref = check_groundedness("", "Customers can return products within 30 days.")
        self.assertEqual(res_empty_ref["overall_verdict"], "unsupported")
        self.assertEqual(len(res_empty_ref["claims"]), 1)
        self.assertEqual(res_empty_ref["claims"][0]["verdict"], "unsupported")

    def test_examples_json_cases(self) -> None:
        examples_path = PROJECT_ROOT / "examples" / "examples.json"
        examples = json.loads(examples_path.read_text(encoding="utf-8"))

        for case in examples:
            with self.subTest(case=case["name"]):
                result = check_groundedness(case["reference"], case["answer"])
                self.assertEqual(result["overall_verdict"], case["expected_overall_verdict"])
                actual_verdicts = [c["verdict"] for c in result["claims"]]
                self.assertEqual(actual_verdicts, case["expected_claim_verdicts"])

    def test_missing_reference_facts_and_claim_splitting(self) -> None:
        claims = split_claims("Our support team operates Monday to Friday and handles billing.")
        self.assertEqual(len(claims), 2)

        reference = (
            "Our support team operates Monday to Friday, from 9 AM to 6 PM. "
            "Phone support is closed on public holidays."
        )
        answer = "Our support team operates Monday to Friday."
        result = check_groundedness(reference, answer)

        self.assertEqual(result["overall_verdict"], "supported")
        self.assertIn(
            "Phone support is closed on public holidays.",
            result["summary"]["missing_reference_facts"],
        )

    def test_cli_text_and_json_output(self) -> None:
        ref = str(PROJECT_ROOT / "examples" / "reference.txt")
        ans = str(PROJECT_ROOT / "examples" / "answer.txt")

        stdout_text = io.StringIO()
        with redirect_stdout(stdout_text):
            exit_code = main(["--reference", ref, "--answer", ans])
        self.assertEqual(exit_code, 0)
        output = stdout_text.getvalue()
        self.assertIn("Verdict: supported", output)
        self.assertIn("Verdict: unsupported", output)

        stdout_json = io.StringIO()
        with redirect_stdout(stdout_json):
            exit_code_json = main(["--reference", ref, "--answer", ans, "--json"])
        self.assertEqual(exit_code_json, 0)
        parsed = json.loads(stdout_json.getvalue())
        self.assertEqual(parsed["overall_verdict"], "partially_supported")


if __name__ == "__main__":
    unittest.main()
