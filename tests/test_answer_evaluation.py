"""Evaluation controls and review honesty; no real model or network calls."""

import copy
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fantasy_football_ai_analyst import answers
from scripts import evaluate_answers as evaluation


def example_case(*, needs_call=True, identifier="price"):
    return {
        "id": identifier, "title": "Fictional price", "review_questions": ["Does P1 support the price and units?"],
        "evidence": {
            "schema_version": "1", "question": "What is Alex Example's price?",
            "prepared_at": "2026-12-10T12:00:00+00:00",
            "status": "ready" if needs_call else "needs_clarification",
            "dataset": {"freshness": "unknown"},
            "players": [{"citation_id": "P1", "player_id": 1, "name": "Alex Example",
                         "stats": {"price": 7.5}, "source_name": "Fictional snapshot",
                         "source_url": "https://example.org/snapshot"}] if needs_call else [],
            "passages": [], "retrieval": {}, "warnings": [], "limitations": [],
        },
        "expected": {"provider_call": needs_call,
                     "answer_statuses": ["answered" if needs_call else "needs_clarification"],
                     "required_player_citations": [1] if needs_call else [], "required_source_citations": []},
    }


def response(text="Alex Example costs GBP 7.5 million.", **changes):
    return {"answer": {"status": "answered", "claims": [{"text": text, "citation_ids": ["P1"]}], "limitations": []},
            "usage": {"input_tokens": 50, "output_tokens": 20, "total_tokens": 70}, **changes}


class AnswerEvaluationTests(unittest.TestCase):
    def test_offline_default_prepares_exact_evidence_without_model_or_configuration_calls(self):
        case = example_case()
        original = copy.deepcopy(case)
        with patch.object(answers, "generate_grounded_answer") as generate, \
                patch.object(answers, "generation_status") as configuration:
            report = evaluation.evaluate([case])
        generate.assert_not_called()
        configuration.assert_not_called()
        self.assertEqual(report["mode"], "offline")
        self.assertEqual(report["provider_calls_attempted"], 0)
        self.assertEqual(report["summary"]["completed"], 0)
        self.assertEqual(report["summary"]["mechanical_passes"], 0)
        self.assertEqual(report["cases"][0]["state"], "prepared")
        self.assertEqual(report["cases"][0]["evidence"], case["evidence"])
        self.assertIsNone(report["cases"][0]["answer"])
        self.assertEqual(case, original)

    def test_live_call_uses_real_generation_boundary_and_records_usage(self):
        case = example_case()
        with patch.object(answers, "generation_status", return_value={"ready": True}), \
                patch.object(answers, "_request_openai", return_value=response()) as transport:
            report = evaluation.evaluate([case], live=True)
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(json.loads(transport.call_args.args[0]), case["evidence"])
        self.assertEqual(report["provider_calls_attempted"], 1)
        record = report["cases"][0]
        self.assertEqual(record["state"], "completed")
        self.assertEqual(record["answer"]["evidence"], case["evidence"])
        self.assertEqual(record["answer"]["model"], answers.MODEL)
        self.assertEqual(record["review"]["rating"], "unreviewed")
        self.assertGreaterEqual(record["latency_ms"], 0)
        self.assertEqual(report["summary"]["mechanical_passes"], 1)
        self.assertEqual(report["summary"]["awaiting_human_review"], 1)
        self.assertEqual(report["summary"]["input_tokens"], 50)
        self.assertEqual(report["summary"]["output_tokens"], 20)

    def test_wrong_number_with_valid_citation_is_not_graded_as_factually_correct(self):
        with patch.object(answers, "generation_status", return_value={"ready": True}), \
                patch.object(answers, "_request_openai", return_value=response("Alex Example costs GBP 99 million.")):
            report = evaluation.evaluate([example_case()], live=True)
        self.assertEqual(report["summary"]["mechanical_passes"], 1)
        self.assertEqual(report["cases"][0]["review"]["rating"], "unreviewed")
        self.assertIn("not factual support", report["review_limit"])
        self.assertNotIn("accuracy", report["summary"])

    def test_call_limit_still_allows_no_model_cases_to_complete(self):
        cases = [example_case(), example_case(identifier="second"), example_case(needs_call=False, identifier="ambiguous")]
        with patch.object(answers, "generation_status", return_value={"ready": True}), \
                patch.object(answers, "_request_openai", return_value=response()) as transport:
            report = evaluation.evaluate(cases, live=True, max_calls=1)
        self.assertEqual(transport.call_count, 1)
        self.assertEqual([item["state"] for item in report["cases"]], ["completed", "skipped_call_limit", "completed"])
        self.assertEqual(report["provider_calls_attempted"], 1)
        self.assertEqual(report["summary"]["mechanical_passes"], 2)

    def test_generation_failure_stops_further_paid_calls_and_sanitizes_errors(self):
        cases = [example_case(), example_case(identifier="second"), example_case(needs_call=False, identifier="ambiguous")]
        with patch.object(answers, "generation_status", return_value={"ready": True}), \
                patch.object(answers, "_request_openai", side_effect=answers.AnswerError("PRIVATE PROVIDER PAYLOAD")) as transport:
            report = evaluation.evaluate(cases, live=True)
        self.assertEqual(transport.call_count, 1)
        self.assertEqual([item["state"] for item in report["cases"]], ["error", "blocked", "completed"])
        self.assertNotIn("PRIVATE PROVIDER PAYLOAD", json.dumps(report))

    def test_missing_configuration_makes_no_paid_calls_but_runs_clarification_case(self):
        with patch.object(answers, "generation_status", return_value={"ready": False, "message": "Set OPENAI_API_KEY locally."}), \
                patch.object(answers, "_request_openai") as transport:
            report = evaluation.evaluate([example_case(), example_case(needs_call=False)], live=True)
        transport.assert_not_called()
        self.assertEqual([item["state"] for item in report["cases"]], ["blocked", "completed"])
        self.assertEqual(report["provider_calls_attempted"], 0)

    def test_expected_source_document_is_resolved_independently_of_passage_order(self):
        case = example_case()
        case["evidence"]["passages"] = [{"citation_id": "S1", "source_document_id": "other"},
                                         {"citation_id": "S2", "source_document_id": "target"}]
        case["expected"]["required_source_citations"] = ["target"]
        result = {"status": "answered", "provider": "openai", "evidence": copy.deepcopy(case["evidence"]),
                  "claims": [{"text": "A saved update.", "citation_ids": ["P1", "S2"]}]}
        self.assertTrue(all(check["passed"] for check in evaluation.check_answer(case, result)))
        result["claims"][0]["citation_ids"] = ["P1", "S1"]
        checks = {item["name"]: item["passed"] for item in evaluation.check_answer(case, result)}
        self.assertFalse(checks["required_sources_cited"])

    def test_report_escapes_source_html_and_refuses_overwriting_an_existing_directory(self):
        case = example_case()
        case["title"] = '<script>alert("example")</script>'
        case["evidence"]["players"][0]["name"] = '<img src=x onerror="alert(1)">'
        report = evaluation.evaluate([case])
        with TemporaryDirectory() as temporary:
            folder = Path(temporary) / "report"
            evaluation.write_report(report, folder)
            self.assertEqual(json.loads((folder / "report.json").read_text()), report)
            page = (folder / "report.html").read_text(encoding="utf-8")
            self.assertNotIn("<script>", page)
            self.assertNotIn("<img", page)
            self.assertIn("&lt;script&gt;", page)
            self.assertIn("unreviewed", page)
            self.assertIn("Latency: Not measured", page)
            self.assertNotIn("None ms", page)
            with self.assertRaises(FileExistsError):
                evaluation.write_report(report, folder)

    def test_call_cap_is_validated_before_any_generation(self):
        with patch.object(answers, "generate_grounded_answer") as generate:
            for maximum in (0, 21, -1, True):
                with self.subTest(maximum=maximum), self.assertRaises(ValueError):
                    evaluation.evaluate([example_case()], live=True, max_calls=maximum)
        generate.assert_not_called()

    def test_inconsistent_expected_call_cannot_bypass_cap_for_direct_evaluator_users(self):
        invalid = example_case(identifier="invalid-second-case")
        invalid["expected"]["provider_call"] = False
        with patch.object(answers, "generate_grounded_answer") as generate, \
                patch.object(answers, "generation_status") as configuration, self.assertRaises(ValueError):
            evaluation.evaluate([example_case(), invalid], live=True, max_calls=1)
        generate.assert_not_called()
        configuration.assert_not_called()


class AnswerEvaluationFixtureTests(unittest.TestCase):
    def test_versioned_fixture_has_twelve_bounded_fictional_cases(self):
        cases = evaluation.load_cases()
        self.assertEqual(len(cases), 12)
        self.assertEqual(sum(not case["expected"]["provider_call"] for case in cases), 2)
        self.assertEqual(len({case["id"] for case in cases}), 12)
        for case in cases:
            self.assertTrue(case["review_questions"])
            self.assertEqual(case["evidence"]["prepared_at"], "2026-12-10T12:00:00+00:00")
            self.assertLessEqual(len(answers.build_model_input(case["evidence"])), answers.MAX_CONTEXT_CHARACTERS)

    def test_unknown_selected_source_and_duplicate_case_ids_fail_before_any_live_call(self):
        original = json.loads(evaluation.DEFAULT_FIXTURE.read_text(encoding="utf-8"))
        for change in ("unknown_source", "duplicate_id", "wrong_call_expectation", "naive_time"):
            fixture = copy.deepcopy(original)
            if change == "unknown_source":
                fixture["cases"][0]["source_document_ids"] = ["missing"]
            elif change == "duplicate_id":
                fixture["cases"][1]["id"] = fixture["cases"][0]["id"]
            elif change == "wrong_call_expectation":
                fixture["cases"][0]["expected"]["provider_call"] = False
            else:
                fixture["prepared_at"] = "2026-12-10T12:00:00"
            with self.subTest(change=change), TemporaryDirectory() as temporary:
                path = Path(temporary) / "fixture.json"
                path.write_text(json.dumps(fixture), encoding="utf-8")
                with patch.object(answers, "generate_grounded_answer") as generate, self.assertRaises(ValueError):
                    evaluation.load_cases(path)
                generate.assert_not_called()

    def test_cli_offline_report_defaults_to_no_model_and_explicit_case_selection(self):
        identifier = evaluation.load_cases()[0]["id"]
        output, errors = StringIO(), StringIO()
        with TemporaryDirectory() as temporary, patch.object(evaluation, "DEFAULT_OUTPUT", Path(temporary)), \
                patch.object(answers, "generate_grounded_answer") as generate, \
                redirect_stdout(output), redirect_stderr(errors):
            code = evaluation.main(["--case", identifier])
            reports = list(Path(temporary).glob("*/report.json"))
            self.assertEqual(len(reports), 1)
            report = json.loads(reports[0].read_text())
        self.assertEqual(code, 0)
        self.assertEqual(errors.getvalue(), "")
        self.assertEqual([case["id"] for case in report["cases"]], [identifier])
        self.assertIn("no answer-quality score", output.getvalue())
        generate.assert_not_called()

    def test_unknown_cli_case_and_blocked_live_run_report_failure_without_network(self):
        output, errors = StringIO(), StringIO()
        with TemporaryDirectory() as temporary, patch.object(evaluation, "DEFAULT_OUTPUT", Path(temporary)), \
                patch.object(answers, "_request_openai") as transport, \
                patch.object(answers, "generation_status", return_value={"ready": False, "message": "Set OPENAI_API_KEY locally."}), \
                redirect_stdout(output), redirect_stderr(errors):
            self.assertEqual(evaluation.main(["--case", "missing-case"]), 1)
            self.assertIn("Unknown evaluation case", errors.getvalue())
            self.assertEqual(evaluation.main(["--live"]), 1)
        transport.assert_not_called()


if __name__ == "__main__":
    unittest.main()
