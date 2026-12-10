const $ = (selector) => document.querySelector(selector);
const date = new Intl.DateTimeFormat('en-GB', { dateStyle: 'medium', timeStyle: 'short' });
const kickoff = new Intl.DateTimeFormat('en-GB', { weekday: 'short', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });

export function formatDate(value, formatter = date) {
  if (!value) return 'Unknown';
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? 'Unknown' : formatter.format(parsed);
}

export function availabilityLabel(player) {
  return ({ a: 'FPL: available', d: 'Doubtful', i: 'Injured', s: 'Suspended', u: 'Unavailable', n: 'Not available' })[player.status] || 'Availability unknown';
}

export function availabilityMarkup(player, escape) {
  const tone = player.status === 'a' ? 'available' : player.status ? 'flagged' : 'unknown';
  return `<span class="availability-badge ${tone}">${escape(availabilityLabel(player))}</span>`;
}

export function fixturesMarkup(fixtures, escape) {
  if (!fixtures?.length) return '<p class="fixture-empty">No upcoming fixtures recorded in this snapshot.</p>';
  return `<div class="fixture-cards">${fixtures.map((fixture) => `<article class="fixture-card">
    <div class="fixture-card-top"><span>${fixture.event == null ? 'GW unassigned' : `GW ${escape(fixture.event)}`}</span><span>${fixture.is_home ? 'HOME' : 'AWAY'}</span></div>
    <strong>${escape(fixture.opponent_name || `Club ${fixture.opponent_id}`)}</strong>
    <time>${fixture.kickoff_time ? escape(formatDate(fixture.kickoff_time, kickoff)) : 'Kickoff to be confirmed'}</time>
    <span class="fixture-difficulty difficulty-${fixture.difficulty || 'unknown'}">${fixture.difficulty == null ? 'Difficulty unknown' : `FPL difficulty ${escape(fixture.difficulty)} / 5`}</span>
  </article>`).join('')}</div>`;
}

export function setupDataDesk({ escape, onRefresh }) {
  let refreshing = false;
  function message(text, error = false) {
    $('#refresh-message').textContent = text;
    $('#refresh-message').classList.toggle('is-error', error);
  }
  function setRefreshing(value) {
    refreshing = value;
    $('#data-desk').setAttribute('aria-busy', String(value));
    $('#refresh-source').disabled = value;
    $('#refresh-data').disabled = value;
    $('#refresh-source-label').textContent = value ? 'Updating data…' : 'Update FPL data';
  }
  function render(dataset) {
    const freshness = dataset.freshness || 'unknown';
    const label = { fresh: 'Recently fetched', stale: 'Update recommended', unknown: 'Freshness unverified' }[freshness];
    $('#data-freshness').textContent = label;
    $('#data-freshness').className = `data-freshness ${freshness}`;
    $('#gameweek-heading').textContent = dataset.next_gameweek == null ? 'Your gameweek, in focus.' : `Get ready for Gameweek ${dataset.next_gameweek}.`;
    $('#current-gameweek').textContent = dataset.current_gameweek == null ? 'Unknown' : `GW ${dataset.current_gameweek}`;
    $('#next-deadline').textContent = formatDate(dataset.next_deadline);
    $('#next-deadline').title = dataset.next_deadline || 'No next deadline supplied';
    $('#data-fetched-at').textContent = dataset.fetched_at ? formatDate(dataset.fetched_at) : 'Manual export';
    $('#data-fetched-at').title = dataset.fetched_at || 'A file save time does not establish when its source was updated.';
    $('#dataset-warnings').textContent = (dataset.warnings || []).join(' ');
    $('#dataset-warnings').hidden = !dataset.warnings?.length;
    $('#snapshot-status').classList.toggle('error', freshness !== 'fresh');
    $('#snapshot-status span:last-child').textContent = label;
    if (!refreshing && dataset.last_refresh_attempt?.status === 'failed') message(dataset.last_refresh_attempt.message, true);
  }
  function unavailable() {
    $('#data-freshness').textContent = 'Snapshot unavailable';
    $('#data-freshness').className = 'data-freshness stale';
    message('Use Update FPL data to download a validated player and fixture snapshot.');
  }
  async function refresh() {
    if (refreshing) return;
    setRefreshing(true);
    message('Downloading and validating players and fixtures. This may take up to a minute.');
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 55000);
    try {
      const response = await fetch('/dataset/refresh', { method: 'POST', signal: controller.signal, headers: { Accept: 'application/json' } });
      const report = await response.json();
      if (report.status === 'success') {
        const loaded = await onRefresh();
        message(loaded ? `Updated ${report.player_count.toLocaleString('en-GB')} players and ${report.fixture_count.toLocaleString('en-GB')} fixtures. Your snapshot is ready.`
          : 'The new snapshot was saved, but the browser could not reload it. Reload this page to try again.', !loaded);
      } else {
        message(report.message || report.detail || 'Refresh failed. Please try again.', report.status !== 'busy');
      }
    } catch (error) {
      message(error.name === 'AbortError'
        ? 'The update is taking longer than expected. Reload the snapshot to check whether it finished.'
        : 'Could not complete the update. Check the server connection and try again.', true);
    } finally {
      clearTimeout(timeout);
      setRefreshing(false);
    }
  }
  $('#refresh-source').addEventListener('click', refresh);
  return { render, unavailable, refresh, get refreshing() { return refreshing; } };
}
