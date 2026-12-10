"""CLI evidence output can be inspected or redirected as one JSON document."""

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from fantasy_football_ai_analyst.evidence import EvidenceInputError
from fantasy_football_ai_analyst.interfaces import cli
from tests.fpl_helpers import bootstrap, fixtures


class EvidenceCliTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.players_file = self.root / "bootstrap.json"
        self.fixtures_file = self.root / "fixtures.json"
        self.players_file.write_text(json.dumps(bootstrap()), encoding="utf-8")
        self.fixtures_file.write_text(json.dumps(fixtures()), encoding="utf-8")
        for name, value in (
            ("PLAYER_DATA_FILE", self.players_file), ("FIXTURE_DATA_FILE", self.fixtures_file),
            ("KNOWLEDGE_NOTES_FILE", self.root / "notes.json"), ("ARTICLE_DIRECTORY", self.root / "articles"),
            ("FANTASY_ARTICLES_FILE", self.root / "fantasy.json"), ("KNOWLEDGE_INDEX_DIRECTORY", self.root / "index"),
        ):
            patcher = patch.object(cli, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        stopwords = patch("fantasy_football_ai_analyst.knowledge.get_stop_words", return_value=frozenset({"is", "the", "a"}))
        stopwords.start()
        self.addCleanup(stopwords.stop)

    def test_repeated_player_ids_and_filters_reach_shared_core(self) -> None:
        bundle = {"schema_version": "1", "question": "Compare these players", "players": [{"name": "Alex Example"}]}
        output, errors = StringIO(), StringIO()
        with patch.object(cli, "prepare_evidence", return_value=bundle) as prepare, \
                redirect_stdout(output), redirect_stderr(errors):
            code = cli.main([
                "evidence", "Compare these players", "--player-id", "2", "--player-id", "1",
                "--mode", "hybrid", "--limit", "3", "--club-id", "1", "--since", "2026-12-01",
                "--source", "articles", "--scope", "all",
            ])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue()), bundle)
        self.assertEqual(errors.getvalue(), "")
        prepare.assert_called_once_with(
            "Compare these players", players_file=self.players_file,
            fixtures_file=self.fixtures_file, notes_file=None, article_files=[],
            index_directory=self.root / "index", player_ids=[2, 1],
            mode="hybrid", limit=3, club_id=1, since=date(2026, 12, 1), source="articles", scope="all",
        )

    def test_invalid_selection_is_a_clean_terminal_error(self) -> None:
        errors, output = StringIO(), StringIO()
        with patch.object(cli, "prepare_evidence", side_effect=EvidenceInputError("Choose at most two players.")), \
                redirect_stderr(errors), redirect_stdout(output):
            code = cli.main(["evidence", "Compare players", "--player-id", "1", "--player-id", "2", "--player-id", "3"])
        self.assertEqual(code, 1)
        self.assertIn("Choose at most two players", errors.getvalue())
        self.assertNotIn("Traceback", errors.getvalue())
        self.assertEqual(output.getvalue(), "")

    def test_real_preview_outputs_valid_json_without_network_or_embedding_model(self) -> None:
        output, errors = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(errors), \
                patch("urllib.request.urlopen", side_effect=AssertionError("Network access is not expected")), \
                patch.object(cli.semantic, "get_model", side_effect=AssertionError("Embedding model is not needed")):
            code = cli.main(["evidence", "Alex Example statistics and training", "--player-id", "1", "--mode", "keyword"])
        self.assertEqual(code, 0, errors.getvalue())
        bundle = json.loads(output.getvalue())
        self.assertEqual(bundle["players"][0]["name"], "Alex Example")
        self.assertEqual(bundle["players"][0]["upcoming_fixtures"][0]["opponent_id"], 2)
        self.assertNotIn("source_file", output.getvalue())

    def test_missing_fixtures_returns_failure_without_a_partial_bundle(self) -> None:
        self.fixtures_file.unlink()
        errors, output = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            code = cli.main(["evidence", "Alex Example training", "--mode", "keyword"])
        self.assertEqual(code, 1)
        self.assertIn("Error:", errors.getvalue())
        self.assertEqual(output.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
