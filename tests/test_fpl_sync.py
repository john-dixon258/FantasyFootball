"""Refresh consistency, validation and freshness without contacting FPL."""

import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import URLError

from fantasy_football_ai_analyst import fpl_sync as sync
from fantasy_football_ai_analyst.data import load_players


NOW = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)


from tests.fpl_helpers import bootstrap, fixtures


class SnapshotRefreshTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.players = self.directory / "players.json"
        self.fixtures = self.directory / "fixtures.json"
        self.players.write_text(json.dumps(bootstrap()), encoding="utf-8")
        self.fixtures.write_text(json.dumps(fixtures()), encoding="utf-8")

    def refresh(self, payload=None, matches=None):
        with patch.object(sync, "fetch_fpl_json", side_effect=[bootstrap() if payload is None else payload, fixtures() if matches is None else matches]):
            return sync.refresh_fpl_data(self.players, self.fixtures)

    def test_success_activates_complete_generation_and_preserves_manual_exports(self):
        originals = self.players.read_bytes(), self.fixtures.read_bytes()
        report = self.refresh()
        self.assertEqual(report["status"], "success")
        players, matches = sync.resolve_snapshot_paths(self.players, self.fixtures)
        self.assertEqual(players.parent, matches.parent)
        self.assertTrue(players.is_file() and matches.is_file())
        self.assertEqual(load_players(players)[0][0].chance_of_playing_next_round, 0)
        self.assertEqual(originals, (self.players.read_bytes(), self.fixtures.read_bytes()))
        self.assertEqual(json.loads((self.directory / "fpl-refresh-report.json").read_text())["status"], "success")

    def test_failed_second_download_leaves_active_pair_intact(self):
        self.refresh()
        pointer = self.directory / "fpl-current.json"
        before = pointer.read_bytes()
        active = sync.resolve_snapshot_paths(self.players, self.fixtures)
        with patch.object(sync, "fetch_fpl_json", side_effect=[bootstrap(), ValueError("FPL unavailable")]), self.assertLogs(sync.logger, level="WARNING"):
            report = sync.refresh_fpl_data(self.players, self.fixtures)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(before, pointer.read_bytes())
        self.assertEqual(sync.resolve_snapshot_paths(self.players, self.fixtures), active)

    def test_failed_publication_cannot_expose_half_new_snapshot(self):
        self.refresh()
        pointer = self.directory / "fpl-current.json"
        before = pointer.read_bytes()
        real_write = sync.write_json_atomic
        def write(path, payload):
            if path.name == "fpl-current.json":
                raise ValueError("Disk denied pointer replacement")
            real_write(path, payload)
        with patch.object(sync, "write_json_atomic", side_effect=write), self.assertLogs(sync.logger, level="WARNING"):
            report = self.refresh()
        self.assertEqual(report["status"], "failed")
        self.assertEqual(before, pointer.read_bytes())

    def test_invalid_candidates_never_create_a_current_pointer(self):
        bad_player = bootstrap(); bad_player["elements"][0]["team"] = 999
        bad_event = bootstrap(); bad_event["events"].append(bad_event["events"][0])
        bad_chance = bootstrap(); bad_chance["elements"][0]["chance_of_playing_next_round"] = True
        bad_date = bootstrap(); bad_date["events"][0]["deadline_time"] = "2026-12-03"
        cases = [({}, fixtures()), (bad_player, fixtures()), (bad_event, fixtures()),
                 (bad_chance, fixtures()), (bad_date, fixtures()), (bootstrap(), []),
                 (bootstrap(), fixtures() * 2), (bootstrap(), [{**fixtures()[0], "event": 99}]),
                 (bootstrap(), [{**fixtures()[0], "team_a": 99}]),
                 (bootstrap(), [{**fixtures()[0], "team_h_difficulty": True}])]
        for payload, matches in cases:
            with self.subTest(payload=payload), self.assertLogs(sync.logger, level="WARNING"):
                self.assertEqual(self.refresh(payload, matches)["status"], "failed")
                self.assertFalse((self.directory / "fpl-current.json").exists())

    def test_same_process_overlap_returns_busy_without_network(self):
        with sync._refresh_lock, patch.object(sync, "fetch_fpl_json") as fetch:
            self.assertEqual(sync.refresh_fpl_data(self.players, self.fixtures)["status"], "busy")
        fetch.assert_not_called()

    def test_process_file_lock_prevents_other_refreshes(self):
        with sync._process_lock(self.directory / ".fpl-refresh.lock") as acquired, patch.object(sync, "fetch_fpl_json") as fetch:
            self.assertTrue(acquired)
            self.assertEqual(sync.refresh_fpl_data(self.players, self.fixtures)["status"], "busy")
        fetch.assert_not_called()
        self.assertEqual(self.refresh()["status"], "success")

    def test_invalid_pointer_fails_instead_of_silently_reading_old_exports(self):
        pointer = self.directory / "fpl-current.json"
        pointer.write_text('{"generation":"../../elsewhere"}', encoding="utf-8")
        with self.assertRaises(ValueError):
            sync.resolve_snapshot_paths(self.players, self.fixtures)

    def test_freshness_uses_fetch_time_and_passed_deadline(self):
        self.refresh()
        pointer = json.loads((self.directory / "fpl-current.json").read_text())
        fetched = datetime.fromisoformat(pointer["fetched_at"])
        # Use a fixed fixture's future deadline for the boundary checks.
        active, _ = sync.resolve_snapshot_paths(self.players, self.fixtures)
        payload = json.loads(active.read_text()); payload["events"][1]["deadline_time"] = (fetched + timedelta(days=10)).isoformat()
        active.write_text(json.dumps(payload), encoding="utf-8")
        self.assertEqual(sync.dataset_summary(self.players, self.fixtures, now=fetched + timedelta(hours=24))["freshness"], "fresh")
        self.assertEqual(sync.dataset_summary(self.players, self.fixtures, now=fetched + timedelta(hours=24, seconds=1))["freshness"], "stale")
        summary = sync.dataset_summary(self.players, self.fixtures, now=fetched + timedelta(days=11))
        self.assertIn("deadline has passed", " ".join(summary["warnings"]))
        self.assertEqual(summary["next_gameweek"], 2)
        self.assertEqual(summary["fixture_count"], 1)

    def test_manual_file_save_is_not_reported_as_a_verified_fetch(self):
        summary = sync.dataset_summary(self.players, self.fixtures, now=NOW)
        self.assertEqual(summary["freshness"], "unknown")
        self.assertIsNone(summary["fetched_at"])
        self.assertIn("manually saved", summary["warnings"][0])

    def test_future_clock_and_previous_failure_are_visible(self):
        self.refresh()
        with patch.object(sync, "fetch_fpl_json", side_effect=ValueError("Unavailable")), self.assertLogs(sync.logger, level="WARNING"):
            sync.refresh_fpl_data(self.players, self.fixtures)
        pointer = json.loads((self.directory / "fpl-current.json").read_text())
        fetched = datetime.fromisoformat(pointer["fetched_at"])
        summary = sync.dataset_summary(self.players, self.fixtures, now=fetched - timedelta(hours=1))
        self.assertIn("last refresh failed", " ".join(summary["warnings"]))
        self.assertIn("future", " ".join(summary["warnings"]))

    def test_corrupt_refresh_report_warns_without_disabling_valid_data(self):
        (self.directory / "fpl-refresh-report.json").write_text("broken", encoding="utf-8")
        with self.assertLogs(sync.logger, level="WARNING"):
            result = sync.dataset_summary(self.players, self.fixtures, now=NOW)
        self.assertEqual(result["player_count"], 1)
        self.assertIn("report is unreadable", " ".join(result["warnings"]))


class FplTransportTests(unittest.TestCase):
    def test_verified_bounded_json_request(self):
        with patch.object(sync, "urlopen") as fetch:
            response = fetch.return_value.__enter__.return_value
            response.headers.get_content_type.return_value = "application/json"
            response.read.return_value = b'{"example": true}'
            self.assertEqual(sync.fetch_fpl_json(sync.BOOTSTRAP_URL), {"example": True})
        self.assertEqual(fetch.call_args.kwargs["timeout"], 15)
        self.assertTrue(fetch.call_args.kwargs["context"].check_hostname)
        self.assertEqual(response.read.call_args.args[0], 16 * 1024 * 1024 + 1)

    def test_bad_json_wrong_content_type_and_network_failure_are_explicit(self):
        for content_type, body in [("text/html", b"error"), ("application/json", b"{invalid")]:
            with patch.object(sync, "urlopen") as fetch:
                response = fetch.return_value.__enter__.return_value
                response.headers.get_content_type.return_value = content_type
                response.read.return_value = body
                with self.assertRaises(ValueError):
                    sync.fetch_fpl_json(sync.BOOTSTRAP_URL)
        with patch.object(sync, "urlopen", side_effect=URLError("offline")), self.assertRaises(ValueError):
            sync.fetch_fpl_json(sync.BOOTSTRAP_URL)


if __name__ == "__main__":
    unittest.main()
