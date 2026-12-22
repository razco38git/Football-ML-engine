import { api, type AdvancedMetricValue } from '../api/client';
import { getRatingBg } from '../api/display';
import { useAsync } from '../api/hooks';

/** A figure for display: whole numbers when large, two decimals when small. */
export function formatValue(value: number | null): string {
  if (value == null) return '–';
  const abs = Math.abs(value);
  if (abs >= 100) return value.toFixed(0);
  if (abs >= 10) return value.toFixed(1);
  return value.toFixed(2);
}

/** What the tilde means, said once so every page says the same thing. */
export const NOISY_NOTE =
  '~ marks a figure that barely repeats from one season to the next (correlation under 0.40 ' +
  'between 2025/26 and 2026/27), so its percentile says more about this season than about the player.';

function MetricRow({ m }: { m: AdvancedMetricValue }) {
  const p = m.percentile;
  const color = p == null ? 'var(--muted-foreground)' : getRatingBg(p);
  return (
    <div className="flex items-center gap-2" style={{ opacity: p == null ? 0.45 : 1 }}>
      <span
        className="text-xs w-44 shrink-0"
        style={{ color: 'var(--muted-foreground)' }}
        title={m.definition}
      >
        {m.label}
        {m.noisy && (
          <span style={{ color: '#ffea00' }} title={NOISY_NOTE}>
            {' '}~
          </span>
        )}
      </span>
      <div className="flex-1 h-1.5 rounded-full" style={{ background: 'var(--secondary)' }}>
        <div className="h-full rounded-full" style={{ width: `${p ?? 0}%`, background: color }} />
      </div>
      <span
        className="text-xs font-data w-12 text-right"
        style={{ color: 'var(--foreground)' }}
        title={m.higher_is_better ? undefined : 'Lower is better; the bar is already turned round'}
      >
        {formatValue(m.value)}
      </span>
      <span className="text-xs font-data font-bold w-8 text-right" style={{ color }}>
        {p ?? '–'}
      </span>
    </div>
  );
}

function Chips({ title, items }: { title: string; items: AdvancedMetricValue[] }) {
  if (items.length === 0) return null;
  return (
    <div className="mb-3">
      <div className="text-xs mb-1" style={{ color: 'var(--muted-foreground)' }}>
        {title}
      </div>
      <div className="flex flex-wrap gap-1.5">
        {items.map(m => (
          <span
            key={m.slug}
            className="text-xs px-2 py-0.5 rounded-full font-data"
            style={{ background: (getRatingBg(m.percentile ?? 0)) + '22', color: getRatingBg(m.percentile ?? 0) }}
            title={m.definition}
          >
            {m.label} {m.percentile}
          </span>
        ))}
      </div>
    </div>
  );
}

/**
 * Every measured figure for one player and season, ranked inside their role.
 *
 * Descriptive only: it is not part of OVR, and the panel says so. Renders nothing
 * visible when the player has no profile (an older season, or a player the
 * statistics source did not cover) rather than an error in the middle of a panel
 * that is otherwise fine.
 */
export default function AdvancedProfile({
  name,
  season,
  team,
}: {
  name: string;
  season: string;
  team: string;
}) {
  const { data, loading, error } = useAsync(() => api.advancedProfile(name, season, team), [name, season, team]);

  if (loading) return null;
  if (error || !data) {
    return (
      <div className="text-xs mb-6" style={{ color: 'var(--muted-foreground)' }}>
        No advanced profile for this season: the extra statistics cover 2025/26 and 2026/27 only.
      </div>
    );
  }

  const groups = data.groups.filter(g => g.metrics.some(m => m.percentile != null));
  return (
    <div className="mb-6">
      <div className="text-xs font-display font-bold uppercase tracking-wider mb-1" style={{ color: 'var(--muted-foreground)' }}>
        Advanced profile
      </div>
      <div className="text-xs mb-3" style={{ color: 'var(--muted-foreground)', opacity: 0.8 }}>
        {data.compared_with} Not part of the rating.
      </div>
      <Chips title="Strongest" items={data.strongest} />
      <Chips title="Weakest" items={data.weakest} />
      {groups.map(g => (
        <div key={g.name} className="mb-4">
          <div className="flex items-center gap-2 mb-1.5">
            <span className="text-xs font-display font-bold" style={{ color: 'var(--foreground)' }}>
              {g.name}
            </span>
            {g.score != null && (
              <span
                className="text-xs font-data font-bold px-1.5 rounded"
                style={{ background: getRatingBg(g.score), color: '#000' }}
                title="Average percentile of the figures below, each weighted by how well it repeats from one season to the next, so ~ figures count for little"
              >
                {g.score}
              </span>
            )}
          </div>
          <div className="flex flex-col gap-1.5">
            {g.metrics.map(m => (
              <MetricRow key={m.slug} m={m} />
            ))}
          </div>
        </div>
      ))}
      <div className="text-xs" style={{ color: 'var(--muted-foreground)', opacity: 0.8 }}>
        {NOISY_NOTE}
      </div>
    </div>
  );
}
