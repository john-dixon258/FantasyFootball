import { fixturesMarkup, availabilityLabel } from '/assets/data-desk.js';

/* Evidence presentation only. Retrieval, scoring, and player matching live in Python. */
export function setupResearch({ request, escape, onChange }) {
  const $ = (selector) => document.querySelector(selector);
  let activeRequest = null;
  let requestId = 0;
  let previewController = null;
  let previewRequestId = 0;
  let answerController = null;
  let answerRequestId = 0;
  let generationReady = false;
  let currentAnswer = null;
  const dates = new Intl.DateTimeFormat('en-GB', { dateStyle: 'medium' });
  const url = new URLSearchParams(location.search);
  $('#research-query').value = url.get('question') || '';
  let building = false;
  if (/^[1-9]\d*$/.test(url.get('research_club') || '')) {
    $('#research-club').append(new Option(`Club ${url.get('research_club')}`, url.get('research_club'), true, true));
  }
  for (const [id, key] of [['research-mode', 'research_mode'], ['research-source', 'research_source'], ['research-days', 'research_days'], ['research-scope', 'research_scope']]) {
    const value = url.get(key);
    if ([...$(`#${id}`).options].some((option) => option.value === value)) $(`#${id}`).value = value;
  }

  function displayDate(value) {
    const parsed = value ? new Date(value) : null;
    return parsed && !Number.isNaN(parsed.getTime()) ? dates.format(parsed) : 'Not recorded';
  }

  function highlight(text, words) {
    // Escape the source before adding our own markup, including literal HTML in notes.
    const safeWords = words.map((word) => word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    if (!safeWords.length) return escape(text);
    const pattern = new RegExp(`(${safeWords.join('|')})`, 'giu');
    return String(text).split(pattern).map((part, index) => (
      index % 2 ? `<mark>${escape(part)}</mark>` : escape(part)
    )).join('');
  }

  function card(result, index) {
    const isNews = result.source_type === 'fpl_news';
    const timestamp = isNews ? result.news_added : result.published_at;
    const old = timestamp && Date.now() - new Date(timestamp).getTime() > 14 * 86400000;
    const future = timestamp && new Date(timestamp).getTime() > Date.now();
    const tag = isNews ? 'FPL NEWS NOTE' : result.source_type === 'club_article' ? 'CLUB ARTICLE' : result.source_type === 'fpl_article' ? 'FPL ARTICLE' : result.source_name === 'Touchline methodology' ? 'METHODOLOGY' : 'CURATED NOTE';
    const dateLabel = isNews ? 'News added' : 'Published';
    const sourceUrl = result.source_url && /^https?:\/\//i.test(result.source_url) ? result.source_url : null;
    return `<article class="evidence-card" aria-labelledby="evidence-title-${index}">
      <div class="evidence-top"><span class="evidence-reference">[${index + 1}]</span><span class="evidence-type">${tag}</span><span class="evidence-date ${old || future || !timestamp ? 'uncertain' : ''}">${dateLabel} ${escape(displayDate(timestamp))}${old ? ' · Over 14 days old' : ''}${future ? ' · Future-dated' : ''}</span></div>
      <h3 id="evidence-title-${index}">${escape(result.title)}</h3>
      <p class="evidence-text">${highlight(result.text, result.matched_words)}</p>
      <div class="evidence-matches"><span>${result.matched_words.length ? 'MATCHED WORDS' : 'SEMANTIC MATCH'}</span>${result.matched_words.map((word) => `<span class="evidence-word">${escape(word)}</span>`).join('')}<span class="evidence-score" title="Relevance ranking, not factual confidence">Ranking score ${Number.isInteger(result.score) ? result.score : result.score.toFixed(3)}${result.similarity == null ? '' : ` · Vector similarity ${result.similarity.toFixed(3)}`}</span></div>
      <div class="evidence-source"><span>${escape(result.source_name)}</span>${sourceUrl ? `<a href="${escape(sourceUrl)}" target="_blank" rel="noopener noreferrer">Open source ↗</a>` : '<span>Local reference</span>'}</div>
      <details class="evidence-details"><summary>Source details</summary><dl><div><dt>Source record</dt><dd>${escape(result.source_document_id)}</dd></div><div><dt>Saved file / reference</dt><dd>${escape(result.source_file || 'Not recorded')}</dd></div><div><dt>Publication date</dt><dd>${escape(displayDate(result.published_at))}</dd></div><div><dt>Retrieval date</dt><dd>${escape(displayDate(result.retrieved_at))}</dd></div></dl>${isNews ? '<p>The linked FPL endpoint changes over time. This passage comes from your saved snapshot; the news-added date is not an article publication date.</p>' : ''}</details>
    </article>`;
  }

  function showState(title, message, loading = false) {
    $('#research-state').hidden = false;
    $('#research-state').innerHTML = `${loading ? '<div class="loading-spinner"></div>' : '<div class="research-state-mark" aria-hidden="true">?</div>'}<h3>${escape(title)}</h3><p>${escape(message)}</p>`;
  }

  function researchOptions(question) {
    const options = { question, limit: Number($('#research-limit').value),
      mode: $('#research-mode').value, source: $('#research-source').value, scope: $('#research-scope').value };
    if ($('#research-club').value) options.club_id = Number($('#research-club').value);
    if ($('#research-days').value) options.since = new Date(Date.now() - Number($('#research-days').value) * 86400000).toISOString().slice(0, 10);
    return options;
  }

  function invalidatePreview() {
    invalidateAnswer();
    const hadPreview = previewController !== null || !$('#evidence-preview').hidden;
    previewController?.abort();
    previewController = null;
    previewRequestId += 1;
    $('#evidence-preview').hidden = true;
    $('#evidence-preview').setAttribute('aria-busy', 'false');
    $('#evidence-preview-json').textContent = '';
    $('#preview-evidence').disabled = !$('#research-query').value.trim();
    $('#evidence-preview-status').textContent = hadPreview ? 'The question or data selection changed. Preview the evidence again to inspect the current bundle.' : '';
  }

  function updateAnswerButton() {
    $('#generate-answer').disabled = !generationReady || !$('#research-query').value.trim() || answerController !== null;
    $('#download-research').disabled = !currentAnswer || answerController !== null;
  }

  function invalidateAnswer() {
    const hadAnswer = answerController !== null || !$('#research-answer').hidden;
    answerController?.abort();
    answerController = null;
    answerRequestId += 1;
    $('#research-answer').hidden = true;
    $('#research-answer').setAttribute('aria-busy', 'false');
    $('#answer-claims').replaceChildren();
    currentAnswer = null;
    $('#download-research').disabled = true;
    $('#research-export-status').textContent = '';
    $('#answer-request-status').textContent = hadAnswer ? 'The question or data selection changed. Generate a new answer for the current selection.' : '';
    updateAnswerButton();
  }

  function citationTarget(identifier) {
    return /^[PS][1-9]\d*$/.test(identifier) ? `bundle-citation-${identifier}` : null;
  }

  function sourceLink(name, value) {
    return value && /^https?:\/\//i.test(value)
      ? `<a href="${escape(value)}" target="_blank" rel="noopener noreferrer">${escape(name)} &#8599;</a>`
      : `<span>${escape(name || 'Source not recorded')}</span>`;
  }

  function displayNumber(value, digits = 1) {
    return value == null ? 'Unknown' : Number(value).toLocaleString('en-GB', { maximumFractionDigits: digits });
  }

  function bundlePlayer(player) {
    const stats = player.stats || {};
    const availability = player.availability || {};
    const metrics = [
      ['Price', stats.price == null ? 'Unknown' : `\u00a3${displayNumber(stats.price)}m`],
      ['Total points', displayNumber(stats.total_points, 0)], ['Minutes', displayNumber(stats.minutes, 0)],
      ['Form', displayNumber(stats.form)], ['Points / game', displayNumber(stats.points_per_game)],
      ['xGI / 90', displayNumber(stats.expected_involvements_per_90, 2)],
    ];
    return `<article class="bundle-player" id="${escape(citationTarget(player.citation_id) || '')}" tabindex="-1"><div class="bundle-player-heading"><span class="evidence-reference">[${escape(player.citation_id)}]</span><h4>${escape(player.name)}</h4><span>${escape(player.team_name || `Club ${player.team_id}`)} &middot; ${escape(player.position)}</span></div>
      <dl class="bundle-stats">${metrics.map(([label, value]) => `<div><dt>${label}</dt><dd>${escape(value)}</dd></div>`).join('')}</dl>
      <p class="bundle-availability">${escape(availabilityLabel(availability))} &middot; FPL next-round playing chance: ${availability.chance_of_playing_next_round == null ? 'Unknown' : `${escape(availability.chance_of_playing_next_round)}%`}</p>
      ${availability.news ? `<p class="bundle-news">${escape(availability.news)} <span>News added ${escape(displayDate(availability.news_added))}</span></p>` : ''}
      <div class="bundle-fixtures">${fixturesMarkup(player.upcoming_fixtures, escape)}</div>
      ${(player.next_gameweeks || []).some((week) => week.kind === 'blank') ? '<p class="bundle-caution">A blank gameweek is recorded in the selected outlook. Check the exact bundle for gameweek details.</p>' : ''}
      <div class="evidence-source">${sourceLink(player.source_name, player.source_url)}<span>Saved FPL snapshot</span></div></article>`;
  }

  function bundlePassage(passage) {
    const timestamp = passage.source_type === 'fpl_news' ? passage.news_added : passage.published_at;
    return `<article class="evidence-card bundle-passage" id="${escape(citationTarget(passage.citation_id) || '')}" tabindex="-1"><div class="evidence-top"><span class="evidence-reference">[${escape(passage.citation_id)}]</span><span class="evidence-type">${escape(passage.source_type.replaceAll('_', ' ').toUpperCase())}</span><span class="evidence-date">${passage.source_type === 'fpl_news' ? 'News added' : 'Published'} ${escape(displayDate(timestamp))}</span></div>
      <h4>${escape(passage.title)}</h4><p class="evidence-text">${escape(passage.text)}</p><div class="evidence-source">${sourceLink(passage.source_name, passage.source_url)}</div></article>`;
  }

  function renderBundle(bundle, usedForAnswer = false) {
    const status = { ready: 'Evidence prepared', needs_clarification: 'Clarification needed', insufficient_evidence: 'Evidence is limited' };
    const freshness = { fresh: 'Recently fetched', stale: 'Update recommended', unknown: 'Freshness unverified' };
    $('#evidence-preview-state').textContent = status[bundle.status] || bundle.status;
    $('#evidence-preview-question').textContent = bundle.question;
    $('#evidence-preview-explanation').textContent = usedForAnswer
      ? 'This is the exact evidence supplied for this answer. Follow a citation to its saved player snapshot or passage below.'
      : 'This is prepared evidence, not a generated answer. Citation IDs connect each player snapshot and passage to its source.';
    $('#evidence-preview-dataset').innerHTML = [
      ['FPL snapshot', freshness[bundle.dataset.freshness] || 'Freshness unverified'],
      ['Fetched from FPL', displayDate(bundle.dataset.fetched_at)],
      ['Next gameweek', bundle.dataset.next_gameweek == null ? 'Unknown' : `GW ${bundle.dataset.next_gameweek}`],
      ['Next deadline', displayDate(bundle.dataset.next_deadline)],
    ].map(([label, value]) => `<div><dt>${label}</dt><dd>${escape(value)}</dd></div>`).join('');
    const warnings = bundle.warnings;
    $('#evidence-preview-warnings').hidden = !warnings.length;
    $('#evidence-preview-warnings').innerHTML = warnings.map((warning) => `<p>${escape(warning)}</p>`).join('');
    $('#evidence-preview-limitations').innerHTML = bundle.limitations.map((limitation) => `<li>${escape(limitation)}</li>`).join('');
    $('#evidence-preview-players').innerHTML = bundle.players.length ? bundle.players.map(bundlePlayer).join('') : '<p class="bundle-empty">No individual player was selected or identified in this question.</p>';
    $('#evidence-preview-passages').innerHTML = bundle.passages.length ? bundle.passages.map(bundlePassage).join('') : '<p class="bundle-empty">No supporting source passage was found. Player statistics alone do not establish current availability.</p>';
    // textContent preserves the exact payload without interpreting article text as HTML.
    $('#evidence-preview-json').textContent = JSON.stringify(bundle, null, 2);
    $('#evidence-preview').hidden = false;
  }

  function renderAnswer(result) {
    const supplied = new Set([...result.evidence.players, ...result.evidence.passages].map((entry) => entry.citation_id));
    const citations = new Map(result.citations.map((entry) => [entry.citation_id, entry]));
    $('#answer-result-state').textContent = { answered: 'Evidence explained', insufficient_evidence: 'Evidence is limited', needs_clarification: 'Clarification needed' }[result.status];
    $('#answer-claims').innerHTML = result.claims.map((claim) => `<li><p>${escape(claim.text)}</p><div class="answer-citations">${claim.citation_ids.map((identifier) => {
      const target = citationTarget(identifier);
      const citation = citations.get(identifier);
      return target && supplied.has(identifier)
        ? `<a href="#${target}" title="${escape(citation ? `${citation.title} — ${citation.source_name}` : 'Inspect supplied evidence')}">[${escape(identifier)}]</a>`
        : `<span>Reference unavailable: ${escape(identifier)}</span>`;
    }).join('')}</div></li>`).join('');
    $('#answer-limitations').innerHTML = result.limitations.map((limitation) => `<li>${escape(limitation)}</li>`).join('');
    $('#answer-empty').hidden = result.claims.length !== 0;
    $('#answer-empty').textContent = result.status === 'needs_clarification'
      ? 'The question needs clarification before a supported answer can be prepared.'
      : 'The saved evidence does not support an answer to this question. Try a clearer player name or add a relevant, dated source.';
    const usage = result.usage;
    $('#answer-metadata').textContent = result.provider
      ? `${result.model} · ${displayDate(result.generated_at)}${usage ? ` · Tokens: ${displayNumber(usage.input_tokens, 0)} input / ${displayNumber(usage.output_tokens, 0)} output / ${displayNumber(usage.total_tokens, 0)} total` : ' · Token usage not reported'}`
      : 'No model was called for this result.';
    $('#research-answer').hidden = false;
    currentAnswer = result;
    updateAnswerButton();
  }

  function downloadResearch() {
    if (!currentAnswer || answerController !== null) return;
    const record = { schema_version: '1', exported_at: new Date().toISOString(),
      question: currentAnswer.evidence.question, answer: currentAnswer,
      review: { rating: 'unreviewed', supported_claims: [], notes: '' } };
    const blob = new Blob([`${JSON.stringify(record, null, 2)}\n`], { type: 'application/json;charset=utf-8' });
    const objectUrl = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = objectUrl;
    link.download = 'touchline-research.json';
    link.hidden = true;
    document.body.append(link);
    try {
      link.click();
      $('#research-export-status').textContent = 'Research JSON download requested locally. No model was called.';
    } finally {
      link.remove();
      // Let the browser start its download before releasing the temporary URL.
      setTimeout(() => URL.revokeObjectURL(objectUrl), 0);
    }
  }

  async function generateAnswer() {
    const question = $('#research-query').value.trim();
    if (!generationReady || !question || answerController) return;
    invalidatePreview();
    const id = ++answerRequestId;
    const controller = new AbortController();
    answerController = controller;
    const timeout = setTimeout(() => controller.abort(), 70000);
    updateAnswerButton();
    $('#research-answer').setAttribute('aria-busy', 'true');
    $('#answer-request-status').textContent = 'Preparing the evidence and asking OpenAI to explain it. This may take up to a minute.';
    onChange();
    try {
      const response = await fetch('/research/answer', { method: 'POST', credentials: 'same-origin', signal: controller.signal,
        headers: { Accept: 'application/json', 'Content-Type': 'application/json' }, body: JSON.stringify(researchOptions(question)) });
      const result = await response.json();
      if (!response.ok) {
        const detail = Array.isArray(result.detail) ? result.detail.map((item) => item.msg).join(' ') : result.detail;
        throw new Error(detail || 'The answer could not be generated.');
      }
      if (id !== answerRequestId) return;
      renderBundle(result.evidence, result.provider !== null);
      renderAnswer(result);
      $('#answer-request-status').textContent = result.provider ? 'The answer is ready. Its citations open the exact evidence used below.' : 'The evidence needs attention. No model was called.';
      $('#evidence-preview-status').textContent = 'Showing the exact evidence returned with this result.';
    } catch (error) {
      if (id !== answerRequestId) return;
      $('#answer-request-status').textContent = error.name === 'AbortError'
        ? 'The answer took too long. It may still be processing on the server. No automatic retry was made.'
        : error.message || 'The answer could not be generated.';
    } finally {
      clearTimeout(timeout);
      if (id === answerRequestId) {
        answerController = null;
        $('#research-answer').setAttribute('aria-busy', 'false');
        updateAnswerButton();
      }
    }
  }

  async function previewEvidence() {
    const question = $('#research-query').value.trim();
    if (!question) return;
    invalidatePreview();
    const id = ++previewRequestId;
    const controller = new AbortController();
    previewController = controller;
    const timeout = setTimeout(() => controller.abort(), 20000);
    $('#preview-evidence').disabled = true;
    $('#evidence-preview').setAttribute('aria-busy', 'true');
    $('#evidence-preview-status').textContent = 'Preparing the question, saved player statistics, fixtures and source passages locally...';
    onChange();
    try {
      const response = await fetch('/research/evidence', { method: 'POST', credentials: 'same-origin', signal: controller.signal,
        headers: { Accept: 'application/json', 'Content-Type': 'application/json' }, body: JSON.stringify(researchOptions(question)) });
      const bundle = await response.json();
      if (!response.ok) {
        const detail = Array.isArray(bundle.detail) ? bundle.detail.map((item) => item.msg).join(' ') : bundle.detail;
        throw new Error(detail || 'The evidence bundle could not be prepared.');
      }
      if (id !== previewRequestId) return;
      renderBundle(bundle);
      $('#evidence-preview-status').textContent = `Prepared ${bundle.players.length} player snapshots and ${bundle.passages.length} cited passages. No model was called.`;
    } catch (error) {
      if (id !== previewRequestId) return;
      $('#evidence-preview-status').textContent = error.name === 'AbortError' ? 'Preparing the evidence took too long. Please try again.' : error.message || 'The evidence could not be prepared.';
    } finally {
      clearTimeout(timeout);
      if (id === previewRequestId) {
        previewController = null;
        $('#preview-evidence').disabled = !$('#research-query').value.trim();
        $('#evidence-preview').setAttribute('aria-busy', 'false');
      }
    }
  }

  async function search(question = $('#research-query').value) {
    const query = question.trim();
    $('#research-query').value = query;
    invalidatePreview();
    activeRequest?.abort();
    const id = ++requestId;
    if (!query) {
      $('#research-results').replaceChildren();
      $('#research-warnings').hidden = true;
      $('#research-focus').hidden = true;
      $('#research-results').setAttribute('aria-busy', 'false');
      $('#research-submit').disabled = false;
      $('#research-result-summary').textContent = 'Enter a question to get started.';
      showState('Start with a player or a topic.', 'For example: “Any updates on Saka?” or “Why use a minutes filter?”');
      onChange();
      return;
    }
    const controller = new AbortController();
    activeRequest = controller;
    const timeout = setTimeout(() => controller.abort(), 15000);
    $('#research-results').replaceChildren();
    $('#research-results').setAttribute('aria-busy', 'true');
    $('#research-submit').disabled = true;
    $('#research-focus').hidden = true;
    $('#research-warnings').hidden = true;
    $('#research-result-summary').textContent = 'Looking through your saved sources…';
    showState('Following the evidence.', 'Searching saved notes and retaining their original source information.', true);
    onChange();
    try {
      const { question: unusedQuestion, ...options } = researchOptions(query);
      const params = new URLSearchParams({ query, ...options });
      const result = await request(`/knowledge/search?${params}`, controller.signal);
      if (id !== requestId) return;
      $('#research-result-summary').textContent = `${result.count} ${result.count === 1 ? 'passage' : 'passages'} found · ${result.document_count} saved passages · ${result.retrieval_method}`;
      $('#research-focus').hidden = result.matched_players.length === 0;
      $('#research-focus').textContent = `Matched player names: ${result.matched_players.join(', ')}`;
      $('#research-warnings').hidden = false;
      $('#research-warnings').innerHTML = result.warnings.map((warning) => `<p>${escape(warning)}</p>`).join('');
      if (!result.results.length) {
        showState('Not enough evidence. That matters, too.', 'No supporting saved passage was found. A missing note does not mean a player is fit. Try a full player name, different wording, or add a sourced note.');
        return;
      }
      $('#research-state').hidden = true;
      $('#research-results').innerHTML = result.results.map(card).join('');
    } catch (error) {
      if (id !== requestId) return;
      $('#research-result-summary').textContent = 'Search unavailable';
      showState('A pause in the research.', error.name === 'AbortError'
        ? 'The search took too long. Please try again.'
        : error.message || 'The saved sources could not be reached. Please try again.');
    } finally {
      clearTimeout(timeout);
      if (id === requestId) {
        $('#research-results').setAttribute('aria-busy', 'false');
        $('#research-submit').disabled = false;
      }
    }
  }

  $('#research-form').addEventListener('submit', (event) => { event.preventDefault(); search(); });
  $('#research-query').addEventListener('input', invalidatePreview);
  $('#preview-evidence').addEventListener('click', previewEvidence);
  $('#generate-answer').addEventListener('click', generateAnswer);
  $('#download-research').addEventListener('click', downloadResearch);
  $('#preview-evidence').disabled = !$('#research-query').value.trim();
  for (const id of ['refresh-source', 'refresh-data']) $(`#${id}`).addEventListener('click', invalidatePreview);
  for (const id of ['research-mode', 'research-source', 'research-days', 'research-club', 'research-scope']) {
    $(`#${id}`).addEventListener('change', () => { invalidatePreview(); onChange(); if ($('#research-query').value.trim()) search(); });
  }

  async function refreshStatus() {
    refreshGenerationStatus();
    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 15000);
      try {
        const [status, teams] = await Promise.all([request('/knowledge/index', controller.signal), request('/teams', controller.signal)]);
        const currentClub = $('#research-club').value || url.get('research_club') || '';
        $('#research-club').innerHTML = '<option value="">All clubs</option>' + teams.map((team) => `<option value="${team.team_id}">${escape(team.name)}</option>`).join('');
        if ([...$('#research-club').options].some((option) => option.value === currentClub)) $('#research-club').value = currentClub;
        $('#index-heading').textContent = status.status === 'ready' ? 'Local semantic search is ready.' : status.status === 'stale' ? 'Your collection has new evidence.' : 'Make your sources searchable.';
        $('#index-summary').textContent = `${status.document_count} source documents · ${status.passage_count} passages. ${status.message}`;
        $('#build-index').textContent = status.status === 'ready' ? 'Update search index' : 'Build search index';
      } finally { clearTimeout(timeout); }
    } catch { $('#index-summary').textContent = 'The collection status is unavailable. Check your saved data and try again.'; }
  }

  async function refreshGenerationStatus() {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 15000);
    try {
      const status = await request('/research/status', controller.signal);
      generationReady = status.ready === true;
      $('#answer-disclosure').textContent = `Generate answer sends your question, selected player facts and retrieved passages to OpenAI using ${status.model}. Your API key stays on the Python server.`;
      $('#answer-service-status').textContent = status.message;
      $('#answer-service-status').classList.toggle('is-ready', generationReady);
    } catch {
      generationReady = false;
      $('#answer-service-status').textContent = 'Answer availability could not be checked. Reopen research to try again; local evidence preview is still available.';
    } finally { clearTimeout(timeout); updateAnswerButton(); }
  }

  $('#build-index').addEventListener('click', async () => {
    if (building) return;
    building = true;
    $('#build-index').disabled = true;
    $('#index-message').textContent = 'Embedding saved passages on this computer. The first build may take a few minutes.';
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 240000);
    try {
      const response = await fetch('/knowledge/index', { method: 'POST', signal: controller.signal });
      const result = await response.json();
      if (!response.ok || result.status !== 'ready') throw new Error(result.detail || result.message || 'The index could not be built.');
      $('#index-message').textContent = `Ready: ${result.indexed_passage_count} passages. Reused ${result.reused} unchanged embeddings; generated ${result.embedded}. Your source text stays on this computer.`;
      await refreshStatus();
      if ($('#research-query').value.trim()) search();
    } catch (error) {
      $('#index-message').textContent = error.name === 'AbortError' ? 'The build is taking longer than expected. Reopen research to check its status.' : error.message;
    } finally { clearTimeout(timeout); building = false; $('#build-index').disabled = false; }
  });
  $('#research-limit').addEventListener('change', () => { invalidatePreview(); if ($('#research-query').value.trim()) search(); });
  document.querySelectorAll('[data-research-question]').forEach((button) => button.addEventListener('click', () => search(button.dataset.researchQuestion)));
  if (url.get('view') === 'research') refreshStatus();
  return { search, refreshStatus, getUrlState() {
    return { research_mode: $('#research-mode').value === 'auto' ? '' : $('#research-mode').value,
      research_source: $('#research-source').value === 'all' ? '' : $('#research-source').value,
      research_days: $('#research-days').value, research_club: $('#research-club').value,
      research_scope: $('#research-scope').value === 'first_team' ? '' : $('#research-scope').value };
  } };
}
