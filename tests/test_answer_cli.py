"""Terminal generation is explicit and exercises only fake hosted calls."""

import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from unittest.mock import patch

from fantasy_football_ai_analyst.answers import AnswerBusyError, AnswerError
from fantasy_football_ai_analyst.evidence import EvidenceInputError
from fantasy_football_ai_analyst.interfaces import cli


class AnswerCliTests(unittest.TestCase):
    def test_explicit_answer_prepares_then_generates_and_prints_json(self) -> None:
        bundle = {"question": "Compare players", "players": [{"citation_id": "P1"}]}
        answer = {"status": "answered", "claims": [{"text": "A cited comparison.", "citation_ids": ["P1"]}]}
        output, errors = StringIO(), StringIO()
        with patch.object(cli, "prepare_evidence", return_value=bundle) as prepare, \
                patch.object(cli, "generate_grounded_answer", return_value=answer) as generate, \
                redirect_stdout(output), redirect_stderr(errors):
            code = cli.main(["answer", "Compare players", "--player-id", "2", "--player-id", "1",
                             "--mode", "keyword", "--limit", "3", "--source", "articles"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue()), answer)
        self.assertEqual(errors.getvalue(), "")
        self.assertEqual(prepare.call_args.args, ("Compare players",))
        self.assertEqual(prepare.call_args.kwargs["player_ids"], [2, 1])
        self.assertEqual(prepare.call_args.kwargs["mode"], "keyword")
        self.assertEqual(prepare.call_args.kwargs["source"], "articles")
        generate.assert_called_once_with(bundle)

    def test_preview_command_never_calls_generation(self) -> None:
        bundle = {"schema_version": "1", "question": "Training news", "passages": []}
        output = StringIO()
        with patch.object(cli, "prepare_evidence", return_value=bundle), \
                patch.object(cli, "generate_grounded_answer") as generate, redirect_stdout(output):
            code = cli.main(["evidence", "Training news"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue()), bundle)
        generate.assert_not_called()

    def test_configuration_and_busy_errors_are_clean_terminal_failures(self) -> None:
        for error in (AnswerError("Set OPENAI_API_KEY locally."), AnswerBusyError("An answer is already being generated.")):
            errors, output = StringIO(), StringIO()
            with self.subTest(error=type(error).__name__), patch.object(cli, "prepare_evidence", return_value={}), \
                    patch.object(cli, "generate_grounded_answer", side_effect=error), \
                    redirect_stdout(output), redirect_stderr(errors):
                code = cli.main(["answer", "Training news"])
            self.assertEqual(code, 1)
            self.assertIn(str(error), errors.getvalue())
            self.assertNotIn("Traceback", errors.getvalue())
            self.assertEqual(output.getvalue(), "")

    def test_invalid_evidence_stops_before_generation(self) -> None:
        errors, output = StringIO(), StringIO()
        with patch.object(cli, "prepare_evidence", side_effect=EvidenceInputError("Unknown player ID.")), \
                patch.object(cli, "generate_grounded_answer") as generate, \
                redirect_stdout(output), redirect_stderr(errors):
            code = cli.main(["answer", "Training news", "--player-id", "999"])
        self.assertEqual(code, 1)
        self.assertIn("Unknown player ID", errors.getvalue())
        self.assertEqual(output.getvalue(), "")
        generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
