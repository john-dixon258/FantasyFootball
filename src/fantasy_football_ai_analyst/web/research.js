/* Evidence presentation only. Retrieval, scoring, and player matching live in Python. */
export function setupResearch({ request, escape, onChange }) {
  const $ = (selector) => document.querySelector(selector);
  let activeRequest = null;
  let requestId = 0;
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

  async function search(question = $('#research-query').value) {
    const query = question.trim();
    $('#research-query').value = query;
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
      const params = new URLSearchParams({ query, limit: $('#research-limit').value,
        mode: $('#research-mode').value, source: $('#research-source').value, scope: $('#research-scope').value });
      if ($('#research-club').value) params.set('club_id', $('#research-club').value);
      if ($('#research-days').value) params.set('since', new Date(Date.now() - Number($('#research-days').value) * 86400000).toISOString().slice(0, 10));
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
  for (const id of ['research-mode', 'research-source', 'research-days', 'research-club', 'research-scope']) {
    $(`#${id}`).addEventListener('change', () => { onChange(); if ($('#research-query').value.trim()) search(); });
  }

  async function refreshStatus() {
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
  $('#research-limit').addEventListener('change', () => { if ($('#research-query').value.trim()) search(); });
  document.querySelectorAll('[data-research-question]').forEach((button) => button.addEventListener('click', () => search(button.dataset.researchQuestion)));
  if (url.get('view') === 'research') refreshStatus();
  return { search, refreshStatus, getUrlState() {
    return { research_mode: $('#research-mode').value === 'auto' ? '' : $('#research-mode').value,
      research_source: $('#research-source').value === 'all' ? '' : $('#research-source').value,
      research_days: $('#research-days').value, research_club: $('#research-club').value,
      research_scope: $('#research-scope').value === 'first_team' ? '' : $('#research-scope').value };
  } };
}
