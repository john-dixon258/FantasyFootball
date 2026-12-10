"""Explicit answer actions use server-owned evidence and fake generation only."""

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from fantasy_football_ai_analyst import answers
from fantasy_football_ai_analyst.answers import AnswerBusyError, AnswerError
from fantasy_football_ai_analyst.evidence import EvidenceInputError
from fantasy_football_ai_analyst.interfaces import api
from tests.fpl_helpers import bootstrap, fixtures


def evidence_bundle() -> dict:
    return {
        "schema_version": "1", "question": "How is Alex Example doing?",
        "prepared_at": "2026-12-10T12:00:00Z", "status": "ready",
        "dataset": {"freshness": "unknown", "fetched_at": None},
        "players": [{"citation_id": "P1", "player_id": 1, "name": "Alex Example"}],
        "passages": [], "retrieval": {"method": "keyword"}, "warnings": [], "limitations": [],
    }


def generated_answer(bundle: dict) -> dict:
    return {
        "status": "answered", "claims": [{"text": "Alex Example is in the saved roster.", "citation_ids": ["P1"]}],
        "limitations": ["This is a saved snapshot."],
        "citations": [{"citation_id": "P1", "title": "Alex Example", "source_name": "Fantasy Premier League",
                       "source_url": "https://fantasy.premierleague.com/", "kind": "player_snapshot"}],
        "evidence": bundle, "provider": "openai", "model": "gpt-6-luna",
        "usage": {"input_tokens": 100, "output_tokens": 25, "total_tokens": 125},
        "generated_at": "2026-12-10T12:01:00Z",
    }


class AnswerApiTests(unittest.TestCase):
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
            patcher = patch.object(api, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        stopwords = patch("fantasy_football_ai_analyst.knowledge.get_stop_words", return_value=frozenset({"is", "the", "a"}))
        stopwords.start()
        self.addCleanup(stopwords.stop)
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)

    def test_status_returns_configuration_without_keys_or_generation(self) -> None:
        report = {"provider": "openai", "model": "gpt-6-luna", "configured": False, "sdk_installed": True,
                  "ready": False, "message": "Set OPENAI_API_KEY locally.", "shares_evidence": True,
                  "api_key": "example-private-value"}
        with patch.object(api, "generation_status", return_value=report) as status, \
                patch.object(api, "generate_grounded_answer") as generate:
            response = self.client.get("/research/status")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["ready"])
        self.assertTrue(response.json()["shares_evidence"])
        self.assertNotIn("api_key", response.json())
        self.assertNotIn("example-private-value", response.text)
        status.assert_called_once_with()
        generate.assert_not_called()

    def test_explicit_answer_prepares_server_evidence_then_generates(self) -> None:
        bundle = evidence_bundle()
        with patch.object(api, "prepare_evidence", return_value=bundle) as prepare, \
                patch.object(api, "generate_grounded_answer", return_value=generated_answer(bundle)) as generate:
            response = self.client.post("/research/answer", json={
                "question": bundle["question"], "player_ids": [1], "mode": "keyword",
            }, headers={"Origin": "http://testserver"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["claims"][0]["citation_ids"], ["P1"])
        self.assertEqual(response.json()["usage"]["total_tokens"], 125)
        self.assertEqual(response.json()["evidence"]["players"][0]["player_id"], 1)
        self.assertEqual(prepare.call_args.args, (bundle["question"],))
        self.assertEqual(prepare.call_args.kwargs["players_file"], self.players_file)
        self.assertEqual(prepare.call_args.kwargs["player_ids"], [1])
        generate.assert_called_once_with(bundle)

    def test_wrong_origin_is_rejected_before_preparation_or_generation(self) -> None:
        with patch.object(api, "prepare_evidence") as prepare, patch.object(api, "generate_grounded_answer") as generate:
            response = self.client.post("/research/answer", json={"question": "Training news"},
                                        headers={"Origin": "https://other.example"})
        self.assertEqual(response.status_code, 403)
        prepare.assert_not_called()
        generate.assert_not_called()

    def test_clients_cannot_supply_evidence_or_provider_settings(self) -> None:
        with patch.object(api, "prepare_evidence") as prepare, patch.object(api, "generate_grounded_answer") as generate:
            for name, value in (("evidence", evidence_bundle()), ("messages", []), ("model", "other-model"),
                                ("api_key", "example-private-value"), ("provider", "other-provider")):
                with self.subTest(field=name):
                    response = self.client.post("/research/answer", json={"question": "Training news", name: value})
                    self.assertEqual(response.status_code, 422)
        prepare.assert_not_called()
        generate.assert_not_called()

    def test_invalid_answer_request_never_generates(self) -> None:
        with patch.object(api, "prepare_evidence") as prepare, patch.object(api, "generate_grounded_answer") as generate:
            for inputs in ({"question": "   "}, {"player_ids": [1, 1]}, {"player_ids": [1, 2, 3]}, {"limit": 11}):
                with self.subTest(inputs=inputs):
                    response = self.client.post("/research/answer", json={"question": "Training news", **inputs})
                    self.assertEqual(response.status_code, 422)
        prepare.assert_not_called()
        generate.assert_not_called()

    def test_selection_and_data_errors_stop_before_generation(self) -> None:
        for error, expected_status in ((EvidenceInputError("Unknown player ID."), 422),
                                       (ValueError("Private missing/path.json"), 503)):
            with self.subTest(error=type(error).__name__), \
                    patch.object(api, "prepare_evidence", side_effect=error), \
                    patch.object(api, "generate_grounded_answer") as generate:
                if expected_status == 503:
                    with self.assertLogs(api.logger, level="ERROR"):
                        response = self.client.post("/research/answer", json={"question": "Training news"})
                else:
                    response = self.client.post("/research/answer", json={"question": "Training news"})
            self.assertEqual(response.status_code, expected_status)
            self.assertNotIn("missing/path", response.text)
            generate.assert_not_called()

    def test_configuration_error_is_a_clear_service_error(self) -> None:
        with patch.object(api, "prepare_evidence", return_value=evidence_bundle()), \
                patch.object(api, "generate_grounded_answer", side_effect=AnswerError("Set OPENAI_API_KEY locally.")), \
                self.assertLogs(api.logger, level="WARNING"):
            response = self.client.post("/research/answer", json={"question": "Training news"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("OPENAI_API_KEY", response.json()["detail"])

    def test_busy_generation_returns_conflict(self) -> None:
        with patch.object(api, "prepare_evidence", return_value=evidence_bundle()), \
                patch.object(api, "generate_grounded_answer", side_effect=AnswerBusyError("An answer is already being generated.")):
            response = self.client.post("/research/answer", json={"question": "Training news"})
        self.assertEqual(response.status_code, 409)

    def test_abstention_response_is_valid_without_provider_or_usage(self) -> None:
        bundle = evidence_bundle()
        bundle.update(status="insufficient_evidence", players=[])
        answer = generated_answer(bundle)
        answer.update(status="insufficient_evidence", claims=[], citations=[], provider=None, model=None, usage=None)
        with patch.object(api, "prepare_evidence", return_value=bundle), \
                patch.object(api, "generate_grounded_answer", return_value=answer):
            response = self.client.post("/research/answer", json={"question": "Training news"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "insufficient_evidence")
        self.assertIsNone(response.json()["provider"])

    def test_preview_and_search_do_not_implicitly_generate(self) -> None:
        with patch.object(api, "generate_grounded_answer") as generate:
            preview = self.client.post("/research/evidence", json={"question": "Alex Example training", "mode": "keyword"})
            search = self.client.get("/knowledge/search", params={"query": "Alex Example training", "mode": "keyword"})
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(search.status_code, 200)
        generate.assert_not_called()

    def test_real_preparation_feeds_only_the_bounded_bundle_to_fake_generation(self) -> None:
        with patch("urllib.request.urlopen", side_effect=AssertionError("Network access is not expected")), \
                patch.object(api, "generate_grounded_answer", side_effect=generated_answer) as generate:
            response = self.client.post("/research/answer", json={
                "question": "Alex Example statistics and training", "player_ids": [1], "mode": "keyword",
            })
        self.assertEqual(response.status_code, 200, response.text)
        bundle = generate.call_args.args[0]
        self.assertEqual(bundle["players"][0]["player_id"], 1)
        self.assertTrue(bundle["passages"])
        self.assertNotIn("source_file", json.dumps(bundle))
        self.assertNotIn(str(self.root), json.dumps(bundle))

    def test_full_local_pipeline_validates_fake_model_citations(self) -> None:
        model_answer = answers.ModelAnswer.model_validate({
            "status": "answered", "claims": [{"text": "Alex Example has 100 saved season points.", "citation_ids": ["P1"]}],
            "limitations": ["The snapshot fetch time is unknown."],
        })
        with patch.object(answers, "_request_openai", return_value={"answer": model_answer, "usage": None}) as transport:
            response = self.client.post("/research/answer", json={
                "question": "Alex Example statistics and training", "player_ids": [1], "mode": "keyword",
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["citations"][0]["citation_id"], "P1")
        self.assertEqual(response.json()["citations"][0]["kind"], "player_snapshot")
        submitted = json.loads(transport.call_args.args[0])
        self.assertEqual(submitted["players"][0]["stats"]["total_points"], 100)
        returned = response.json()["evidence"]
        self.assertEqual(datetime.fromisoformat(returned["prepared_at"].replace("Z", "+00:00")),
                         datetime.fromisoformat(submitted["prepared_at"]))
        self.assertEqual({key: value for key, value in returned.items() if key != "prepared_at"},
                         {key: value for key, value in submitted.items() if key != "prepared_at"})

    def test_full_local_pipeline_rejects_a_fake_model_unknown_citation(self) -> None:
        model_answer = answers.ModelAnswer.model_validate({
            "status": "answered", "claims": [{"text": "Unsupported claim.", "citation_ids": ["S999"]}], "limitations": [],
        })
        with patch.object(answers, "_request_openai", return_value={"answer": model_answer, "usage": None}), \
                self.assertLogs(api.logger, level="WARNING"):
            response = self.client.post("/research/answer", json={
                "question": "Alex Example statistics and training", "player_ids": [1], "mode": "keyword",
            })
        self.assertEqual(response.status_code, 503)
        self.assertIn("outside the supplied evidence", response.json()["detail"])
        self.assertNotIn("claims", response.json())


if __name__ == "__main__":
    unittest.main()
