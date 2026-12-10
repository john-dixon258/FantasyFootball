"""Exercise HTTP behavior against temporary snapshots, without a live server."""

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from fantasy_football_ai_analyst.interfaces import api


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.players_file = Path(temporary_directory.name) / "players.json"
        self.fixtures_file = Path(temporary_directory.name) / "fixtures.json"
        self.payload = {
            "teams": [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Man City"}],
            "elements": [
                {"id": 1, "first_name": "Alex", "second_name": "Example", "team": 1,
                 "element_type": 3, "now_cost": 75, "total_points": 120, "minutes": 1800},
                {"id": 2, "first_name": "Jamie", "second_name": "Sample", "team": 2,
                 "element_type": 4, "now_cost": 62, "total_points": 94},
                {"id": 3, "first_name": "Casey", "second_name": "Value", "team": 1,
                 "element_type": 3, "now_cost": 60, "total_points": 100, "minutes": 900},
            ],
        }
        self.players_file.write_text(json.dumps(self.payload), encoding="utf-8")
        self.fixtures_file.write_text(json.dumps([
            {"team_h": 1, "team_a": 2, "finished": False, "started": False,
             "kickoff_time": "2026-11-06T20:00:00Z"},
        ]), encoding="utf-8")
        for name, path in (("PLAYER_DATA_FILE", self.players_file),
                           ("FIXTURE_DATA_FILE", self.fixtures_file),
                           ("ARTICLE_DIRECTORY", self.players_file.parent / "articles"),
                           ("FANTASY_ARTICLES_FILE", self.players_file.parent / "fantasy.json"),
                           ("KNOWLEDGE_INDEX_DIRECTORY", self.players_file.parent / "index"),
                           ("KNOWLEDGE_NOTES_FILE", self.players_file.with_name("notes.json"))):
            patcher = patch.object(api, name, path)
            patcher.start()
            self.addCleanup(patcher.stop)
        stop_patcher = patch("fantasy_football_ai_analyst.knowledge.get_stop_words",
                             return_value=frozenset({"any", "updates", "on", "is", "the", "a"}))
        stop_patcher.start()
        self.addCleanup(stop_patcher.stop)
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)

    def test_health_does_not_require_data_files(self) -> None:
        self.players_file.unlink()
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_research_includes_collected_articles_and_date_filters(self) -> None:
        articles = self.players_file.parent / "articles"
        articles.mkdir()
        (articles / "example.json").write_text(json.dumps([{
            "document_id": "club-story", "title": "Alex Example training", "text": "Alex Example has returned to training with the squad.",
            "source_name": "Arsenal", "source_url": "https://example.org/news/training", "published_at": "2026-12-10T10:00:00Z"}]), encoding="utf-8")
        response = self.client.get("/knowledge/search", params={"query": "Alex Example training", "source": "articles", "since": "2026-12-01"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"][0]["source_type"], "club_article")
        self.assertEqual(response.json()["results"][0]["source_document_id"], "club-story")
        self.assertEqual(self.client.get("/knowledge/search?query=training&mode=semantic").status_code, 503)
        self.assertEqual(self.client.get("/knowledge/search?query=training&player_id=999").status_code, 404)
        self.assertEqual(self.client.get("/knowledge/search?query=training&since=invalid").status_code, 422)
        self.assertEqual(self.client.get("/knowledge/search?query=training&mode=invalid").status_code, 422)
        status = self.client.get("/knowledge/index")
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.json()["status"], "missing")

    def test_index_build_is_same_origin_and_does_not_implicitly_download_models(self) -> None:
        with patch.object(api.semantic, "build_index", return_value={"status": "busy", "message": "Already building"}) as build:
            self.assertEqual(self.client.post("/knowledge/index", headers={"Origin": "https://other.example"}).status_code, 403)
            build.assert_not_called()
            self.assertEqual(self.client.post("/knowledge/index").status_code, 409)
        with patch.object(api.semantic, "build_index", side_effect=ValueError("Prepare the local model first")), self.assertLogs(api.logger, level="ERROR"):
            self.assertEqual(self.client.post("/knowledge/index").status_code, 503)

    def test_team_dropdown_does_not_require_a_fixture_file(self) -> None:
        self.fixtures_file.unlink()
        self.assertEqual(self.client.get("/teams").status_code, 200)

    def test_refresh_works_without_existing_files_and_is_visible_to_all_routes(self) -> None:
        from fantasy_football_ai_analyst import fpl_sync
        from tests.fpl_helpers import bootstrap, fixtures
        self.players_file.unlink()
        self.fixtures_file.unlink()
        with patch.object(fpl_sync, "fetch_fpl_json", side_effect=[bootstrap(), fixtures()]):
            response = self.client.post("/dataset/refresh", headers={"Origin": "http://testserver"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "success")
        result = self.client.get("/players").json()["players"][0]
        self.assertEqual(result["chance_of_playing_next_round"], 0)
        self.assertEqual(result["upcoming_fixtures"][0]["difficulty"], 2)
        self.assertIsNotNone(self.client.get("/dataset").json()["fetched_at"])
        outlook = self.client.get("/teams/1/outlook").json()
        self.assertEqual(outlook["gameweeks"][0]["event"], 2)
        self.assertEqual(self.client.get("/teams/999/outlook").status_code, 404)
        self.assertEqual(self.client.get("/teams/1/outlook?horizon=0").status_code, 422)

    def test_refresh_rejects_other_browser_origins_before_download(self) -> None:
        with patch.object(api, "refresh_fpl_data") as fetch:
            response = self.client.post("/dataset/refresh", headers={"Origin": "https://other.example"})
        self.assertEqual(response.status_code, 403)
        fetch.assert_not_called()

    def test_failed_refresh_retains_the_previous_snapshot(self) -> None:
        from fantasy_football_ai_analyst import fpl_sync
        before = self.client.get("/players").json()
        with patch.object(fpl_sync, "fetch_fpl_json", side_effect=ValueError("FPL offline")), self.assertLogs(fpl_sync.logger, level="WARNING"):
            response = self.client.post("/dataset/refresh")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["status"], "failed")
        self.assertEqual(self.client.get("/players").json(), before)
        self.assertIn("last refresh failed", " ".join(self.client.get("/dataset").json()["warnings"]))

    def test_player_status_filter_and_unknown_gameweeks(self) -> None:
        self.payload["elements"][0].update(status="i", chance_of_playing_next_round=25)
        self.players_file.write_text(json.dumps(self.payload), encoding="utf-8")
        result = self.client.get("/players?availability=flagged").json()
        self.assertEqual([player["player_id"] for player in result["players"]], [1])
        self.assertEqual(self.client.get("/players?availability=fit").status_code, 422)
        result = self.client.get("/teams/1/outlook").json()
        self.assertEqual(result["gameweeks"], [])
        self.assertTrue(result["warnings"])

    def test_shortlist_filters_ranks_and_enriches_players(self) -> None:
        response = self.client.get("/players", params={
            "team": " ARSENAL ", "position": "mid", "max_price": 8,
            "min_minutes": 450, "sort_by": "points-per-million", "limit": 1,
        })
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["warnings"], [])
        player = result["players"][0]
        self.assertEqual(player["player_id"], 3)
        self.assertEqual(player["team_name"], "Arsenal")
        self.assertEqual(player["next_opponent"], "Man City")
        self.assertEqual(player["points_per_90"], 10)
        self.assertAlmostEqual(player["points_per_million"], 100 / 6)

    def test_unknown_or_blank_team_warns_and_retains_other_filters(self) -> None:
        for team in ("Arsenl", " "):
            with self.subTest(team=team):
                response = self.client.get("/players", params={"team": team, "position": "FWD"})
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertEqual([p["player_id"] for p in result["players"]], [2])
                self.assertIn("skipped", result["warnings"][0])

    def test_recognized_team_with_no_matching_players_stays_empty(self) -> None:
        result = self.client.get("/players", params={"team": "Arsenal", "position": "GK"}).json()
        self.assertEqual(result, {"players": [], "count": 0, "warnings": []})

    def test_comparison_preserves_requested_order_and_null_statistics(self) -> None:
        response = self.client.get("/compare", params={"player_one": 2, "player_two": 1})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["count"], 2)
        self.assertEqual([p["player_id"] for p in result["players"]], [2, 1])
        self.assertEqual(result["players"][0]["next_opponent"], "Arsenal")
        self.assertIsNone(result["players"][0]["points_per_90"])
        self.assertIsNone(result["players"][0]["goals"])

    def test_unknown_player_id_returns_404(self) -> None:
        response = self.client.get("/compare", params={"player_one": 999, "player_two": 1})
        self.assertEqual(response.status_code, 404)
        self.assertIn("not found", response.json()["detail"])

    def test_invalid_query_values_return_422(self) -> None:
        cases = [
            ("/players", {"position": "CB"}),
            ("/players", {"max_price": -1}),
            ("/players", {"max_price": "nan"}),
            ("/players", {"max_price": "inf"}),
            ("/players", {"min_minutes": -1}),
            ("/players", {"limit": 0}),
            ("/players", {"limit": 1001}),
            ("/players", {"sort_by": "predictions"}),
            ("/compare", {"player_one": 0, "player_two": 1}),
            ("/compare", {"player_one": "Alex", "player_two": 1}),
            ("/compare", {"player_one": 1}),
        ]
        for endpoint, params in cases:
            with self.subTest(endpoint=endpoint, params=params):
                response = self.client.get(endpoint, params=params)
                self.assertEqual(response.status_code, 422)

    def test_missing_or_invalid_snapshots_return_503_and_log_reason(self) -> None:
        for path in (self.players_file, self.fixtures_file):
            original = path.read_text(encoding="utf-8")
            for content in (None, "invalid json"):
                with self.subTest(path=path.name, content=content):
                    if content is None:
                        path.unlink()
                    else:
                        path.write_text(content, encoding="utf-8")
                    with self.assertLogs(api.logger, level="ERROR"):
                        response = self.client.get("/players")
                    self.assertEqual(response.status_code, 503)
                    self.assertIn("Local FPL data", response.json()["detail"])
                    path.write_text(original, encoding="utf-8")

    def test_empty_fixtures_leave_opponent_null(self) -> None:
        self.fixtures_file.write_text("[]", encoding="utf-8")
        response = self.client.get("/players", params={"limit": 1})
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["players"][0]["next_opponent"])

    def test_invalid_team_and_fixture_fields_return_503(self) -> None:
        for teams in (None, [{"id": 1}], [{"id": True, "name": "Arsenal"}]):
            with self.subTest(teams=teams):
                self.players_file.write_text(json.dumps({"elements": [], "teams": teams}), encoding="utf-8")
                with self.assertLogs(api.logger, level="ERROR"):
                    response = self.client.get("/players")
                self.assertEqual(response.status_code, 503)
        self.players_file.write_text(json.dumps(self.payload), encoding="utf-8")
        self.fixtures_file.write_text('[{"team_h": 1}]', encoding="utf-8")
        with self.assertLogs(api.logger, level="ERROR"):
            response = self.client.get("/compare", params={"player_one": 1, "player_two": 2})
        self.assertEqual(response.status_code, 503)

    def test_replacing_snapshot_is_visible_on_next_request(self) -> None:
        self.assertEqual(self.client.get("/players").json()["count"], 3)
        self.payload["elements"] = []
        self.players_file.write_text(json.dumps(self.payload), encoding="utf-8")
        self.assertEqual(self.client.get("/players").json()["count"], 0)

    def test_docs_and_openapi_describe_the_endpoints(self) -> None:
        self.assertEqual(self.client.get("/docs").status_code, 200)
        schema = self.client.get("/openapi.json").json()
        self.assertEqual(set(schema["paths"]), {"/health", "/players", "/compare", "/teams", "/dataset", "/knowledge/search", "/knowledge/index", "/dataset/refresh", "/teams/{team_id}/outlook", "/research/evidence", "/research/status", "/research/answer"})
        self.assertIn("PlayerResponse", schema["components"]["schemas"])

    def test_dashboard_and_assets_work_without_snapshot_files(self) -> None:
        self.players_file.unlink()
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("Touchline", response.text)
        for asset in ("app.js", "styles.css", "favicon.svg", "research.js", "research.css"):
            with self.subTest(asset=asset):
                self.assertEqual(self.client.get(f"/assets/{asset}").status_code, 200)
        self.assertEqual(self.client.get("/assets/missing.js").status_code, 404)
        self.assertEqual(self.client.get("/assets/%2e%2e/player.py").status_code, 404)

    def test_teams_return_complete_lookup_sorted_by_name(self) -> None:
        self.payload["teams"].append({"id": 9, "name": "Aston Villa"})
        self.players_file.write_text(json.dumps(self.payload), encoding="utf-8")
        response = self.client.get("/teams")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [
            {"team_id": 1, "name": "Arsenal"},
            {"team_id": 9, "name": "Aston Villa"},
            {"team_id": 2, "name": "Man City"},
        ])

    def test_dataset_reports_counts_and_actual_file_save_times(self) -> None:
        response = self.client.get("/dataset")
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["player_count"], 3)
        self.assertEqual(result["team_count"], 2)
        for field, path in (("players_file_saved_at", self.players_file),
                            ("fixtures_file_saved_at", self.fixtures_file)):
            reported = datetime.fromisoformat(result[field].replace("Z", "+00:00"))
            self.assertIsNotNone(reported.tzinfo)
            self.assertAlmostEqual(reported.timestamp(), path.stat().st_mtime, places=3)

    def test_new_data_endpoints_preserve_useful_unavailable_errors(self) -> None:
        self.players_file.unlink()
        for endpoint in ("/teams", "/dataset"):
            with self.subTest(endpoint=endpoint), self.assertLogs(api.logger, level="ERROR"):
                self.assertEqual(self.client.get(endpoint).status_code, 503)

    def test_knowledge_search_returns_attributed_evidence_and_age_warning(self) -> None:
        self.payload["elements"][0].update(news="Thigh injury. Return unknown.", news_added="2020-01-01T12:00:00Z")
        self.payload["elements"][1]["news"] = "Ankle injury."
        self.players_file.write_text(json.dumps(self.payload), encoding="utf-8")
        self.fixtures_file.unlink()
        response = self.client.get("/knowledge/search", params={"query": "Any updates on Alex Example?"})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["status"], "evidence_found")
        self.assertEqual(result["matched_players"], ["Alex Example"])
        self.assertEqual(result["results"][0]["matched_words"], ["alex", "example"])
        self.assertEqual(result["results"][0]["player_id"], 1)
        self.assertIsNone(result["results"][0]["published_at"])
        self.assertIn("14 days", " ".join(result["warnings"]))

    def test_knowledge_search_without_news_reports_insufficient_evidence(self) -> None:
        response = self.client.get("/knowledge/search", params={"query": "Is Casey Value injured?"})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["results"], [])
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["matched_players"], ["Casey Value"])

    def test_knowledge_search_validates_query_and_limits(self) -> None:
        for params in ({}, {"query": " "}, {"query": "x" * 401},
                       {"query": "injury", "limit": 0}, {"query": "injury", "limit": 21}):
            with self.subTest(params=params):
                self.assertEqual(self.client.get("/knowledge/search", params=params).status_code, 422)

    def test_knowledge_search_loads_local_curated_notes_with_source_dates(self) -> None:
        self.players_file.with_name("notes.json").write_text(json.dumps([{
            "document_id": "press-note", "title": "Alex Example training",
            "text": "Alex Example has a hamstring issue in this fictional test note.",
            "source_name": "Example club", "source_url": "https://example.org/press",
            "published_at": "2020-01-01T12:00:00Z", "retrieved_at": "2020-01-02T12:00:00Z",
            "player_names": ["Alex Example"],
        }]), encoding="utf-8")
        result = self.client.get("/knowledge/search", params={"query": "Alex Example hamstring"}).json()
        self.assertEqual(result["results"][0]["source_document_id"], "press-note")
        self.assertEqual(result["results"][0]["source_url"], "https://example.org/press")
        self.assertIsNotNone(result["results"][0]["retrieved_at"])

    def test_missing_stopwords_only_disables_search_with_setup_instructions(self) -> None:
        with patch("fantasy_football_ai_analyst.knowledge.get_stop_words", side_effect=ValueError("Install NLTK stopwords with nltk.downloader")):
            with self.assertLogs(api.logger, level="ERROR"):
                response = self.client.get("/knowledge/search", params={"query": "injury"})
            self.assertEqual(response.status_code, 503)
            self.assertIn("nltk.downloader", response.json()["detail"])
            self.assertEqual(self.client.get("/").status_code, 200)
            self.assertEqual(self.client.get("/players").status_code, 200)

    def test_malformed_local_notes_fail_explicitly(self) -> None:
        self.players_file.with_name("notes.json").write_text('[{"title": "incomplete"}]', encoding="utf-8")
        with self.assertLogs(api.logger, level="ERROR"):
            response = self.client.get("/knowledge/search", params={"query": "injury"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("curated note", response.json()["detail"])

    def test_note_age_flag_uses_elapsed_time_not_rounded_down_days(self) -> None:
        self.payload["elements"][0].update(news="Fictional test injury.", news_added="2026-10-22T00:00:00Z")
        self.players_file.write_text(json.dumps(self.payload), encoding="utf-8")
        with patch.object(api, "datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime(2026, 11, 5, 12, tzinfo=timezone.utc)
            response = self.client.get("/knowledge/search", params={"query": "Alex Example"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("more than 14 days", " ".join(response.json()["warnings"]))


if __name__ == "__main__":
    unittest.main()
