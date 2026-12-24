import { api } from '../api/client';
import type { HealthCheck } from '../api/client';
import { useAsync } from '../api/hooks';

/** Plain-language names for the monitoring checks in `footballml.monitoring`. */
const CHECK_LABELS: Record<string, string> = {
  results: 'Match results',
  xg: 'Shot data (xG)',
  model: 'Model retraining',
  live_rps: 'Live accuracy',
  backtest: 'Published accuracy',
};

const COLOURS = {
  ok: '#00e676',
  warn: '#ffb300',
  fail: '#ff5252',
} as const;

function useHealth() {
  return useAsync(() => api.health(), []);
}

/**
 * The header badge: green "LIVE" when every check passes, amber or red when
 * one does not, and grey when the API cannot be reached at all. It used to say
 * LIVE unconditionally, including through a month-long xG outage.
 */
export function HealthBadge() {
  const { data, error } = useHealth();
  const overall = error ? 'fail' : (data?.overall ?? 'ok');
  const colour = data || error ? COLOURS[overall] : 'var(--muted-foreground)';
  const label = error ? 'OFFLINE' : overall === 'ok' ? 'LIVE' : 'DEGRADED';
  const title = error
    ? `The API could not be reached: ${error}`
    : (data?.checks ?? []).map(c => `${CHECK_LABELS[c.name] ?? c.name}: ${c.status} — ${c.detail}`).join('\n');

  return (
    <div
      className="flex items-center gap-2 px-3 py-1.5 rounded-full ml-4 flex-shrink-0"
      style={{ background: `${colour}1a`, border: `1px solid ${colour}40` }}
      title={title}
    >
      <div
        className="w-1.5 h-1.5 rounded-full"
        style={{ background: colour, boxShadow: `0 0 6px ${colour}`, animation: 'pulse 2s infinite' }}
      />
      <span className="text-xs font-display font-bold" style={{ color: colour }}>
        {label}
      </span>
    </div>
  );
}

/** A strip under the header naming each check that is not `ok`, and why. */
export function HealthBanner() {
  const { data } = useHealth();
  const problems: HealthCheck[] = (data?.checks ?? []).filter(c => c.status !== 'ok');
  if (problems.length === 0) return null;

  return (
    <div
      className="px-6 py-2 text-xs"
      style={{ background: 'rgba(255,179,0,0.08)', borderBottom: '1px solid rgba(255,179,0,0.25)' }}
      role="status"
    >
      <div className="max-w-7xl mx-auto flex flex-wrap gap-x-6 gap-y-1">
        {problems.map(c => (
          <span key={c.name} style={{ color: COLOURS[c.status] }}>
            <strong>{CHECK_LABELS[c.name] ?? c.name}:</strong>{' '}
            <span style={{ color: 'var(--muted-foreground)' }}>{c.detail}</span>
          </span>
        ))}
      </div>
    </div>
  );
}
