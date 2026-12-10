"""Optional real-browser checks: python -m unittest discover -s tests/browser -v.

Uses only a loopback server and fictional snapshots. Refresh downloads are mocked.
Install the browser extra and Edge (Windows) or Playwright Chromium (other hosts).
"""

import json
import importlib.util
import os
import socket
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import uvicorn
from playwright.sync_api import expect, sync_playwright

from fantasy_football_ai_analyst import fpl_sync
from fantasy_football_ai_analyst.interfaces import api
from tests.fpl_helpers import bootstrap, fixtures


def two_players():
    data = bootstrap()
    data["elements"].append({**data["elements"][0], "id": 2, "first_name": "Jamie", "second_name": "Sample",
                             "team": 2, "total_points": 80, "status": "a", "news": "",
                             "chance_of_playing_next_round": None})
    return data


class DashboardBrowserTests(unittest.TestCase):
    def add_article(self):
        directory = self.directory / "articles"
        directory.mkdir(exist_ok=True)
        (directory / "example.json").write_text(json.dumps([{
            "document_id": "club-training", "title": "Alex Example training", "text": "Alex Example has completed full training and is available for selection.",
            "source_name": "Example FC", "source_url": "https://example.org/news/training", "published_at": "2026-12-10T10:00:00Z"}]), encoding="utf-8")

    def test_research_reads_saved_articles_and_preserves_source_filters_in_url(self):
        self.add_article()
        self.open()
        self.page.locator("#nav-research").click()
        self.page.locator("#research-query").fill("Any updates on Alex Example?")
        self.page.locator("#research-source").select_option("articles")
        self.page.locator("#research-submit").click()
        expect(self.page.locator(".evidence-card")).to_have_count(1)
        expect(self.page.locator(".evidence-type")).to_have_text("CLUB ARTICLE")
        expect(self.page.locator(".evidence-source a")).to_have_attribute("href", "https://example.org/news/training")
        self.assertIn("research_source=articles", self.page.url)
        expect(self.page.locator("#research-result-summary")).to_contain_text("keyword")

    @unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("fastembed"), "Install semantic extra for browser vector checks")
    def test_research_builds_an_index_and_runs_semantic_search(self):
        from tests.test_semantic import FakeModel
        self.add_article()
        self.open()
        self.page.locator("#nav-research").click()
        self.page.locator("#research-source").select_option("articles")
        with patch.object(api.semantic, "get_model", return_value=FakeModel()):
            self.page.locator("#build-index").click()
            expect(self.page.locator("#index-message")).to_contain_text("Ready:", timeout=20000)
            self.page.locator("#research-mode").select_option("semantic")
            self.page.locator("#research-query").fill("Is Alex Example ready?")
            self.page.locator("#research-submit").click()
            expect(self.page.locator("#research-result-summary")).to_contain_text("local semantic vector search")
            expect(self.page.locator(".evidence-card")).to_have_count(1)
            expect(self.page.locator(".evidence-score")).to_contain_text("Vector similarity")

    @classmethod
    def setUpClass(cls):
        cls.playwright = sync_playwright().start()
        cls.browser = cls.playwright.chromium.launch(headless=True, channel=os.environ.get("TOUCHLINE_BROWSER_CHANNEL", "msedge" if os.name == "nt" else None))
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(128)
        cls.url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        cls.server = uvicorn.Server(uvicorn.Config(api.app, log_level="critical"))
        cls.thread = threading.Thread(target=cls.server.run, kwargs={"sockets": [listener]}, daemon=True)
        cls.thread.start()
        for _ in range(100):
            if cls.server.started:
                break
            time.sleep(0.05)
        if not cls.server.started:
            raise RuntimeError("Local dashboard test server did not start.")

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=5)
        cls.browser.close()
        cls.playwright.stop()

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.players = self.directory / "players.json"
        self.matches = self.directory / "fixtures.json"
        self.players.write_text(json.dumps(two_players()), encoding="utf-8")
        self.matches.write_text(json.dumps(fixtures()), encoding="utf-8")
        for name, path in [("PLAYER_DATA_FILE", self.players), ("FIXTURE_DATA_FILE", self.matches),
                           ("ARTICLE_DIRECTORY", self.directory / "articles"), ("FANTASY_ARTICLES_FILE", self.directory / "fantasy.json"),
                           ("KNOWLEDGE_INDEX_DIRECTORY", self.directory / "index"), ("KNOWLEDGE_NOTES_FILE", self.directory / "notes.json")]:
            patcher = patch.object(api, name, path)
            patcher.start()
            self.addCleanup(patcher.stop)
        stopwords = patch("fantasy_football_ai_analyst.knowledge.get_stop_words",
                          return_value=frozenset({"any", "updates", "on", "is", "the", "a", "for", "has", "what", "are"}))
        stopwords.start()
        self.addCleanup(stopwords.stop)
        self.context = self.browser.new_context(viewport={"width": 1440, "height": 1000})
        self.addCleanup(self.context.close)
        self.page = self.context.new_page()
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))

    def open(self):
        self.page.goto(self.url)
        expect(self.page.locator("#player-rows tr")).to_have_count(2)

    def tearDown(self):
        self.assertEqual(self.errors, [], "Browser runtime errors")

    def test_empty_install_can_refresh_into_a_working_dashboard(self):
        self.players.unlink()
        self.matches.unlink()
        self.page.goto(self.url)
        expect(self.page.locator("#data-freshness")).to_have_text("Snapshot unavailable")
        with patch.object(fpl_sync, "fetch_fpl_json", side_effect=[two_players(), fixtures()]):
            self.page.locator("#refresh-source").click()
            expect(self.page.locator("#refresh-message")).to_contain_text("snapshot is ready", timeout=15000)
        expect(self.page.locator("#player-rows tr")).to_have_count(2)
        expect(self.page.locator("#refresh-source")).to_be_enabled()

    def test_failed_refresh_keeps_existing_rows_and_saved_shortlist(self):
        self.open()
        self.page.locator('[data-action="save"]').first.click()
        self.page.locator("#nav-saved").click()
        expect(self.page.locator("#player-rows tr")).to_have_count(1)
        with patch.object(fpl_sync, "fetch_fpl_json", side_effect=ValueError("Fictional offline source")):
            self.page.locator("#refresh-source").click()
            expect(self.page.locator("#refresh-message")).to_contain_text("Refresh failed")
        expect(self.page.locator("#player-rows tr")).to_have_count(1)
        expect(self.page.locator("#saved-nav-count")).to_have_text("1")
        expect(self.page.locator("#refresh-source")).to_be_enabled()

    def test_keyboard_dossier_preserves_zero_and_unknown_chances(self):
        self.open()
        button = self.page.locator('[data-action="detail"]').first
        button.focus()
        self.page.keyboard.press("Enter")
        expect(self.page.locator("#player-dialog")).to_be_visible()
        expect(self.page.locator(".playing-chance")).to_have_text("FPL next-round playing chance: 0%")
        expect(self.page.locator(".fixture-card")).to_have_count(1)
        expect(self.page.locator("#player-outlook")).to_contain_text("GW 2")
        self.page.keyboard.press("Escape")
        expect(button).to_be_focused()
        self.page.locator('[data-action="detail"]').nth(1).click()
        expect(self.page.locator(".playing-chance")).to_contain_text("Unknown")

    def test_availability_filter_and_share_url_agree(self):
        self.open()
        self.page.locator("#availability-filter").select_option("flagged")
        self.page.get_by_role("button", name="Find players", exact=True).click()
        expect(self.page.locator("#player-rows tr")).to_have_count(1)
        self.assertIn("availability=flagged", self.page.url)
        expect(self.page.locator("#player-rows")).to_contain_text("Alex Example")

    def test_mobile_has_no_horizontal_page_overflow(self):
        self.context.close()
        self.context = self.browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        self.addCleanup(self.context.close)
        self.page = self.context.new_page()
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.open()
        self.assertLessEqual(self.page.evaluate("document.documentElement.scrollWidth"), 391)
        self.page.locator('[data-action="detail"]').first.click()
        expect(self.page.locator(".playing-chance")).to_contain_text("0%")
        self.assertLessEqual(self.page.evaluate("document.documentElement.scrollWidth"), 391)
        self.page.keyboard.press("Escape")
        self.page.locator("#nav-research").click()
        expect(self.page.locator("#research-mode")).to_be_visible()
        self.assertLessEqual(self.page.evaluate("document.documentElement.scrollWidth"), 391)
        self.page.screenshot(path=".cache/touchline-mobile.png", full_page=True)


if __name__ == "__main__":
    unittest.main()
