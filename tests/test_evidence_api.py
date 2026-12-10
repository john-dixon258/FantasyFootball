"""Evidence preview accepts validated local inputs and never calls a provider."""

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from fantasy_football_ai_analyst.evidence import EvidenceInputError
from fantasy_football_ai_analyst.interfaces import api
from tests.fpl_helpers import bootstrap, fixtures


def prepared_bundle() -> dict:
    return {
        "schema_version": "1",
        "question": "How is Alex Example doing?",
        "prepared_at": "2026-12-10T12:00:00Z",
        "status": "ready",
        "dataset": {"freshness": "unknown", "fetched_at": None},
        "players": [{"citation_id": "P1", "player_id": 1, "name": "Alex Example"}],
        "passages": [{"citation_id": "S1", "text": "Fictional training update"}],
        "retrieval": {"method": "keyword", "index_status": "missing", "filters": {}},
        "warnings": ["The snapshot fetch time is unknown."],
        "limitations": ["Saved statistics describe past performance."],
    }


class EvidenceApiTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.players_file = self.root / "bootstrap.json"
        self.fixtures_file = self.root / "fixtures.json"
        self.players_file.write_text(json.dumps(bootstrap()), encoding="utf-8")
        self.fixtures_file.write_text(json.dumps(fixtures()), encoding="utf-8")
        for name, value in (
            ("PLAYER_DATA_FILE", self.players_file),
            ("FIXTURE_DATA_FILE", self.fixtures_file),
            ("KNOWLEDGE_NOTES_FILE", self.root / "notes.json"),
            ("ARTICLE_DIRECTORY", self.root / "articles"),
            ("FANTASY_ARTICLES_FILE", self.root / "fantasy.json"),
            ("KNOWLEDGE_INDEX_DIRECTORY", self.root / "index"),
        ):
            patcher = patch.object(api, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        stopwords = patch("fantasy_football_ai_analyst.knowledge.get_stop_words",
                          return_value=frozenset({"how", "is", "the", "a", "and"}))
        stopwords.start()
        self.addCleanup(stopwords.stop)
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)

    def test_preview_forwards_question_selection_and_filters(self) -> None:
        with patch.object(api, "prepare_evidence", return_value=prepared_bundle()) as prepare:
            response = self.client.post("/research/evidence", json={
                "question": "How is Alex Example doing?", "player_ids": [1, 2],
                "mode": "hybrid", "limit": 3, "club_id": 1, "since": "2026-12-01",
                "source": "articles", "scope": "all",
            })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["players"][0]["citation_id"], "P1")
        self.assertEqual(response.json()["passages"][0]["citation_id"], "S1")
        self.assertEqual(response.json()["warnings"], prepared_bundle()["warnings"])
        prepare.assert_called_once_with(
            "How is Alex Example doing?", players_file=self.players_file,
            fixtures_file=self.fixtures_file, notes_file=None, article_files=[],
            index_directory=self.root / "index", player_ids=[1, 2],
            mode="hybrid", limit=3, club_id=1, since=date(2026, 12, 1),
            source="articles", scope="all",
        )

    def test_invalid_request_never_prepares_evidence(self) -> None:
        invalid_inputs = [
            {}, {"question": ""}, {"question": "  \n "}, {"question": "x" * 401},
            {"player_ids": [1, 1]}, {"player_ids": [1, 2, 3]},
            {"player_ids": [0]}, {"player_ids": [-1]}, {"player_ids": [True]},
            {"player_ids": ["1"]}, {"mode": "invalid"}, {"limit": 0},
            {"limit": 11}, {"limit": 21}, {"club_id": 0}, {"since": "yesterday"},
            {"source": "unrecognised"}, {"scope": "unrecognised"},
            {"unexpected_setting": True},
        ]
        with patch.object(api, "prepare_evidence") as prepare:
            for inputs in invalid_inputs:
                payload = {"question": "Training news", **inputs} if inputs else {}
                with self.subTest(inputs=inputs):
                    self.assertEqual(self.client.post("/research/evidence", json=payload).status_code, 422)
            prepare.assert_not_called()

    def test_other_browser_origin_is_rejected_before_preparation(self) -> None:
        with patch.object(api, "prepare_evidence") as prepare:
            response = self.client.post("/research/evidence", json={"question": "Training news"},
                                        headers={"Origin": "https://other.example"})
        self.assertEqual(response.status_code, 403)
        prepare.assert_not_called()

    def test_application_origin_can_preview_evidence(self) -> None:
        with patch.object(api, "prepare_evidence", return_value=prepared_bundle()):
            response = self.client.post("/research/evidence", json={"question": "Training news"},
                                        headers={"Origin": "http://testserver"})
        self.assertEqual(response.status_code, 200)

    def test_core_selection_errors_are_client_errors(self) -> None:
        with patch.object(api, "prepare_evidence", side_effect=EvidenceInputError("Player ID 999 was not found.")):
            response = self.client.post("/research/evidence", json={"question": "Training news", "player_ids": [999]})
        self.assertEqual(response.status_code, 422)
        self.assertIn("not found", response.json()["detail"])

    def test_unavailable_core_does_not_expose_local_paths(self) -> None:
        for error in (ValueError("Broken private/path/file.json"), OSError("private/path/file.json")):
            with self.subTest(error=type(error).__name__), \
                    patch.object(api, "prepare_evidence", side_effect=error), \
                    self.assertLogs(api.logger, level="ERROR"):
                response = self.client.post("/research/evidence", json={"question": "Training news"})
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("private", response.json()["detail"])

    def test_real_preview_combines_saved_player_fixtures_and_news_without_network(self) -> None:
        with patch("urllib.request.urlopen", side_effect=AssertionError("Network access is not expected")), \
                patch.object(api.semantic, "get_model", side_effect=AssertionError("Embedding model is not needed")):
            response = self.client.post("/research/evidence", json={
                "question": "Show Alex Example's statistics and training news", "player_ids": [1], "mode": "keyword",
            })
        self.assertEqual(response.status_code, 200, response.text)
        bundle = response.json()
        self.assertEqual(bundle["schema_version"], "1")
        self.assertEqual(bundle["players"][0]["player_id"], 1)
        self.assertEqual(bundle["players"][0]["citation_id"], "P1")
        self.assertEqual(bundle["players"][0]["upcoming_fixtures"][0]["opponent_id"], 2)
        self.assertEqual(bundle["passages"][0]["citation_id"], "S1")
        self.assertNotIn(str(self.root), response.text)

    def test_missing_fixtures_blocks_preview_but_does_not_block_existing_search(self) -> None:
        self.fixtures_file.unlink()
        with self.assertLogs(api.logger, level="ERROR"):
            response = self.client.post("/research/evidence", json={"question": "Alex Example training", "mode": "keyword"})
        self.assertEqual(response.status_code, 503)
        search = self.client.get("/knowledge/search", params={"query": "Alex Example training", "mode": "keyword"})
        self.assertEqual(search.status_code, 200)
        self.assertTrue(search.json()["results"])

    def test_unknown_player_id_is_rejected_by_local_core(self) -> None:
        response = self.client.post("/research/evidence", json={
            "question": "Training news", "player_ids": [999], "mode": "keyword",
        })
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
