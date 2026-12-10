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
    def answer_service(self, ready=True):
        patcher = patch.object(api, "generation_status", return_value={
            "provider": "openai", "model": "gpt-6-luna", "configured": ready,
            "sdk_installed": True, "ready": ready, "shares_evidence": True,
            "message": "GPT-6 Luna is ready." if ready else "Configure the answer service on the Python server; local preview remains available."})
        patcher.start()
        self.addCleanup(patcher.stop)

    def answer_result(self):
        response = self.page.request.post(f"{self.url}/research/evidence", data={
            "question": "Any updates on Alex Example?", "mode": "keyword", "source": "articles"})
        self.assertEqual(response.status, 200)
        bundle = response.json()
        # Deliberately differ from a prior preview to verify the returned context is rendered.
        bundle["players"][0]["stats"]["total_points"] = 987
        return {
            "status": "answered", "claims": [{
                "text": 'Alex Example has a saved training update. <img src=x onerror="window.answerExecuted=true">',
                "citation_ids": ["P1", "S1"]}],
            "limitations": ["Saved sources are not a live fitness check."],
            "citations": [
                {"citation_id": "P1", "title": "Alex Example", "source_name": "Saved FPL snapshot",
                 "source_url": "https://untrusted.example/ignored-model-link", "kind": "player_snapshot"},
                {"citation_id": "S1", "title": "Training update", "source_name": "Example FC",
                 "source_url": "https://untrusted.example/ignored-model-link", "kind": "passage"}],
            "evidence": bundle, "provider": "openai", "model": "gpt-6-luna",
            "usage": {"input_tokens": 150, "output_tokens": 40, "total_tokens": 190},
            "generated_at": "2026-12-10T12:00:00Z"}

    def add_article(self, text=None):
        directory = self.directory / "articles"
        directory.mkdir(exist_ok=True)
        (directory / "example.json").write_text(json.dumps([{
            "document_id": "club-training", "title": "Alex Example training", "text": text or "Alex Example has completed full training and is available for selection.",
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

    def test_evidence_preview_combines_snapshot_fixtures_and_escaped_cited_passages(self):
        self.add_article('Alex Example has completed full training. <img src=x onerror="window.articleExecuted=true">')
        self.open()
        self.page.locator("#nav-research").click()
        self.page.locator("#research-query").fill("Any updates on Alex Example?")
        self.page.locator("#research-mode").select_option("keyword")
        self.page.locator("#research-source").select_option("articles")
        self.page.locator("#preview-evidence").click()
        expect(self.page.locator("#evidence-preview")).to_be_visible()
        expect(self.page.locator("#evidence-preview-status")).to_contain_text("No model was called")
        expect(self.page.locator("#evidence-preview-dataset")).to_contain_text("Freshness unverified")
        expect(self.page.locator(".bundle-player-heading")).to_contain_text("[P1]")
        expect(self.page.locator(".bundle-player-heading")).to_contain_text("Alex Example")
        expect(self.page.locator(".bundle-availability")).to_contain_text("playing chance: 0%")
        expect(self.page.locator(".bundle-fixtures")).to_contain_text("Sample United")
        expect(self.page.locator(".bundle-passage .evidence-reference")).to_have_text("[S1]")
        expect(self.page.locator(".bundle-passage .evidence-source a")).to_have_attribute("href", "https://example.org/news/training")
        expect(self.page.locator(".bundle-passage .evidence-text")).to_contain_text("<img src=x")
        expect(self.page.locator(".bundle-passage img")).to_have_count(0)
        self.assertFalse(self.page.evaluate("Boolean(window.articleExecuted)"))
        bundle = json.loads(self.page.locator("#evidence-preview-json").text_content())
        self.assertEqual(bundle["schema_version"], "1")
        self.assertEqual(bundle["players"][0]["player_id"], 1)
        self.assertEqual(bundle["players"][0]["stats"]["total_points"], 100)
        self.assertEqual(bundle["passages"][0]["source_document_id"], "club-training")
        self.assertEqual(bundle["retrieval"]["filters"]["source"], "articles")
        self.page.locator(".bundle-payload summary").click()
        expect(self.page.locator("#evidence-preview-json")).to_be_visible()
        self.page.screenshot(path=".cache/evidence-preview-desktop.png", full_page=True)
        self.page.set_viewport_size({"width": 390, "height": 844})
        self.assertLessEqual(self.page.evaluate("document.documentElement.scrollWidth"), 391)
        self.page.screenshot(path=".cache/evidence-preview-mobile.png", full_page=True)

    def test_evidence_preview_clears_when_question_or_any_research_filter_changes(self):
        self.add_article()
        self.open()
        self.page.locator("#nav-research").click()
        self.page.locator("#research-query").fill("Any updates on Alex Example?")
        self.page.locator("#research-mode").select_option("keyword")
        self.page.locator("#preview-evidence").click()
        expect(self.page.locator("#evidence-preview")).to_be_visible()
        self.page.locator("#research-query").fill("Alex Example availability")
        expect(self.page.locator("#evidence-preview")).to_be_hidden()
        expect(self.page.locator("#evidence-preview-json")).to_be_empty()
        for selector, value in [("research-source", "articles"), ("research-days", "7"),
                                ("research-club", "1"), ("research-scope", "all"),
                                ("research-limit", "3"), ("research-mode", "auto")]:
            with self.subTest(filter=selector):
                self.page.locator("#preview-evidence").click()
                expect(self.page.locator("#evidence-preview")).to_be_visible()
                self.page.locator(f"#{selector}").select_option(value)
                expect(self.page.locator("#evidence-preview")).to_be_hidden()
                expect(self.page.locator("#evidence-preview-json")).to_be_empty()

    def test_evidence_preview_failure_keeps_the_action_available(self):
        self.open()
        self.page.locator("#nav-research").click()
        self.page.locator("#research-query").fill("Alex Example")
        self.page.route("**/research/evidence", lambda route: route.fulfill(
            status=503, content_type="application/json", body=json.dumps({"detail": "Fictional offline snapshot"})))
        self.page.locator("#preview-evidence").click()
        expect(self.page.locator("#evidence-preview-status")).to_have_text("Fictional offline snapshot")
        expect(self.page.locator("#preview-evidence")).to_be_enabled()
        expect(self.page.locator("#evidence-preview")).to_be_hidden()

    def test_changing_question_aborts_an_in_flight_evidence_preview(self):
        self.open()
        self.page.locator("#nav-research").click()
        self.page.locator("#research-query").fill("Alex Example")
        pending = []
        self.page.route("**/research/evidence", lambda route: pending.append(route))
        self.page.locator("#preview-evidence").click()
        expect(self.page.locator("#evidence-preview-status")).to_contain_text("Preparing")
        with self.page.expect_event("requestfailed", predicate=lambda request: request.url.endswith("/research/evidence")):
            self.page.locator("#research-query").fill("Jamie Sample")
        self.assertEqual(len(pending), 1)
        expect(self.page.locator("#evidence-preview")).to_be_hidden()
        expect(self.page.locator("#evidence-preview-json")).to_be_empty()
        expect(self.page.locator("#preview-evidence")).to_be_enabled()

    def test_answer_requires_an_explicit_click_and_links_to_exact_escaped_evidence(self):
        self.add_article()
        self.answer_service()
        with patch.object(api, "generate_grounded_answer") as generate:
            self.page.goto(f"{self.url}/?view=research&question=Alex%20Example&research_mode=keyword")
            expect(self.page.locator("#answer-service-status")).to_have_text("GPT-6 Luna is ready.")
            result = self.answer_result()
            generate.return_value = result
            expect(self.page.locator("#research-results .evidence-card")).to_have_count(2)
            self.page.locator("#research-source").select_option("articles")
            expect(self.page.locator("#research-results .evidence-card")).to_have_count(1)
            self.page.locator("#preview-evidence").click()
            expect(self.page.locator("#evidence-preview")).to_be_visible()
            generate.assert_not_called()
            expect(self.page.locator("#answer-disclosure")).to_contain_text("OpenAI")
            self.page.locator("#generate-answer").click()
            expect(self.page.locator("#research-answer")).to_be_visible()
            generate.assert_called_once()
            expect(self.page.locator("#answer-claims")).to_contain_text("<img src=x")
            expect(self.page.locator("#answer-claims img")).to_have_count(0)
            self.assertFalse(self.page.evaluate("Boolean(window.answerExecuted)"))
            expect(self.page.locator("#answer-claims a")).to_have_count(2)
            expect(self.page.locator("#answer-claims a").first).to_have_attribute("href", "#bundle-citation-P1")
            expect(self.page.locator("#answer-claims a").nth(1)).to_have_attribute("href", "#bundle-citation-S1")
            expect(self.page.locator("#answer-metadata")).to_contain_text("150 input / 40 output / 190 total")
            self.assertEqual(json.loads(self.page.locator("#evidence-preview-json").text_content()), result["evidence"])
            expect(self.page.locator(".bundle-stats")).to_contain_text("987")
            self.page.locator("#answer-claims a").nth(1).click()
            expect(self.page.locator("#bundle-citation-S1")).to_be_focused()
            self.page.set_viewport_size({"width": 390, "height": 844})
            self.assertLessEqual(self.page.evaluate("document.documentElement.scrollWidth"), 391)
            self.page.screenshot(path=".cache/grounded-answer-mobile.png", full_page=True)
            self.page.locator("#research-source").select_option("all")
            expect(self.page.locator("#research-answer")).to_be_hidden()
            expect(self.page.locator("#answer-claims")).to_be_empty()
            generate.assert_called_once()

    def test_unconfigured_answer_service_keeps_local_preview_available(self):
        self.answer_service(ready=False)
        self.open()
        self.page.locator("#nav-research").click()
        self.page.locator("#research-query").fill("Alex Example")
        expect(self.page.locator("#answer-service-status")).to_contain_text("Configure the answer service")
        expect(self.page.locator("#generate-answer")).to_be_disabled()
        self.page.locator("#preview-evidence").click()
        expect(self.page.locator("#evidence-preview")).to_be_visible()

    def test_research_download_keeps_exact_evidence_local_and_clears_stale_exports(self):
        self.add_article()
        self.answer_service()
        self.open()
        self.page.locator("#nav-research").click()
        result = self.answer_result()
        title = '<img src=x onerror="window.exportExecuted=true">'
        result["evidence"]["passages"][0]["title"] = title
        no_model = {**result, "status": "insufficient_evidence", "claims": [], "citations": [],
                    "provider": None, "model": None, "usage": None,
                    "evidence": {**result["evidence"], "question": "Any updates on Unknown Person?",
                                 "status": "insufficient_evidence", "players": [], "passages": []}}
        self.page.evaluate("""() => {
            window.exportUrls = {created: [], revoked: []};
            const create = URL.createObjectURL.bind(URL);
            const revoke = URL.revokeObjectURL.bind(URL);
            URL.createObjectURL = (blob) => { const url = create(blob); window.exportUrls.created.push(url); return url; };
            URL.revokeObjectURL = (url) => { window.exportUrls.revoked.push(url); revoke(url); };
        }""")
        with patch.object(api, "generate_grounded_answer") as generate:
            for number, answer in enumerate([result, no_model], 1):
                with self.subTest(status=answer["status"]):
                    self.page.locator("#research-query").fill(answer["evidence"]["question"])
                    generate.return_value = answer
                    self.page.locator("#generate-answer").click()
                    expect(self.page.locator("#download-research")).to_be_enabled()
                    self.assertEqual(self.page.evaluate("window.exportUrls.created.length"), number - 1)
                    with self.page.expect_download() as download_info:
                        self.page.locator("#download-research").click()
                    download = download_info.value
                    self.assertEqual(download.suggested_filename, "touchline-research.json")
                    raw = Path(download.path()).read_text(encoding="utf-8")
                    record = json.loads(raw)
                    self.assertEqual(set(record), {"schema_version", "exported_at", "question", "answer", "review"})
                    self.assertEqual(record["schema_version"], "1")
                    self.assertTrue(record["exported_at"].endswith("Z"))
                    self.assertEqual(record["question"], answer["evidence"]["question"])
                    self.assertEqual(record["answer"], answer)
                    self.assertEqual(record["review"], {"rating": "unreviewed", "supported_claims": [], "notes": ""})
                    self.assertNotIn("OPENAI_API_KEY", raw)
                    self.assertNotIn('"source_file"', raw)
                    if number == 1:
                        self.assertEqual(record["answer"]["evidence"]["passages"][0]["title"], title)
                    expect(self.page.locator(".bundle-passage img")).to_have_count(0)
                    self.assertFalse(self.page.evaluate("Boolean(window.exportExecuted)"))
                    self.page.wait_for_function("window.exportUrls.created.length === window.exportUrls.revoked.length")
                    self.assertEqual(generate.call_count, number, "Downloading must not ask the provider for another answer")
                    self.page.locator("#research-query").fill("A changed question")
                    expect(self.page.locator("#download-research")).to_be_disabled()
                    expect(self.page.locator("#download-research")).to_be_hidden()
                    expect(self.page.locator("#research-export-status")).to_be_empty()

    def test_answer_failure_recovers_without_retry_and_question_change_cancels_request(self):
        self.answer_service()
        self.open()
        self.page.locator("#nav-research").click()
        self.page.locator("#research-query").fill("Alex Example")
        expect(self.page.locator("#generate-answer")).to_be_enabled()
        failed = []

        def unavailable(route):
            failed.append(route.request)
            route.fulfill(status=503, content_type="application/json", body=json.dumps({"detail": "Fictional answer provider unavailable"}))

        self.page.route("**/research/answer", unavailable)
        self.page.locator("#generate-answer").click()
        expect(self.page.locator("#answer-request-status")).to_have_text("Fictional answer provider unavailable")
        expect(self.page.locator("#generate-answer")).to_be_enabled()
        self.assertEqual(len(failed), 1)
        self.page.unroute("**/research/answer", unavailable)
        pending = []
        self.page.route("**/research/answer", lambda route: pending.append(route))
        self.page.locator("#generate-answer").click()
        expect(self.page.locator("#answer-request-status")).to_contain_text("asking OpenAI")
        with self.page.expect_event("requestfailed", predicate=lambda request: request.url.endswith("/research/answer")):
            self.page.locator("#research-query").fill("Jamie Sample")
        self.assertEqual(len(pending), 1)
        expect(self.page.locator("#research-answer")).to_be_hidden()
        expect(self.page.locator("#generate-answer")).to_be_enabled()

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
        no_paid_calls = patch.object(api, "generate_grounded_answer", side_effect=AssertionError("Browser tests must mock answer generation"))
        no_paid_calls.start()
        self.addCleanup(no_paid_calls.stop)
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
