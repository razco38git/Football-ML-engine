import { useState } from 'react';
import {
  api,
  LEAGUE_NAMES,
  seasonLabel,
  type AdvancedCatalogue,
  type AdvancedComparison,
  type AdvancedMetricInfo,
} from '../api/client';
import { getRatingBg } from '../api/display';
import { useAsync } from '../api/hooks';
import { formatValue, NOISY_NOTE } from './AdvancedProfile';

type Mode = 'compare' | 'squad' | 'rank';

const ROLES: Record<string, string> = {
  CB: 'Centre back',
  FB: 'Full back',
  DM: 'Defensive midfielder',
  MID: 'Central midfielder',
  AMW: 'Attacking mid / winger',
  FWD: 'Forward',
  GK: 'Goalkeeper',
};

const COLORS = ['#00e676', '#00b0ff', '#ffea00', '#ff5252'];

const card = { background: 'var(--card)', border: '1px solid var(--border)' };
const field = {
  background: 'var(--secondary)',
  color: 'var(--foreground)',
  border: '1px solid var(--border)',
};

function Cell({ value }: { value: number | null }) {
  return (
    <td
      className="text-center text-xs font-data font-bold px-2 py-1.5"
      style={{
        background: value == null ? 'transparent' : getRatingBg(value),
        color: value == null ? 'var(--muted-foreground)' : '#000',
        minWidth: 52,
      }}
    >
      {value ?? '–'}
    </td>
  );
}

function MetricSelect({
  catalogue,
  value,
  onChange,
  goalkeeper,
}: {
  catalogue: AdvancedCatalogue;
  value: string;
  onChange: (slug: string) => void;
  goalkeeper: boolean;
}) {
  const metrics = catalogue.metrics.filter(m => m.goalkeeper === goalkeeper);
  const groups = [...new Set(metrics.map(m => m.group))];
  return (
    <select value={value} onChange={e => onChange(e.target.value)} className="rounded-lg px-3 py-2 text-sm" style={field}>
      {groups.map(g => (
        <optgroup key={g} label={g}>
          {metrics
            .filter(m => m.group === g)
            .map(m => (
              <option key={m.slug} value={m.slug}>
                {m.label}
                {m.noisy ? ' ~' : ''}
              </option>
            ))}
        </optgroup>
      ))}
    </select>
  );
}

// --- compare -------------------------------------------------------------------

function Radar({ data }: { data: AdvancedComparison }) {
  const axes = data.groups.filter(g => data.players.some(p => p.groups[g] != null));
  const size = 340;
  const c = size / 2;
  const r = 118;
  const n = axes.length;
  if (n < 3) return null;
  const point = (i: number, v: number) => {
    const a = (Math.PI * 2 * i) / n - Math.PI / 2;
    return [c + ((r * v) / 99) * Math.cos(a), c + ((r * v) / 99) * Math.sin(a)];
  };
  return (
    <svg viewBox={`0 0 ${size} ${size}`} className="w-full max-w-sm mx-auto" role="img" aria-label="Group scores, compared">
      {[25, 50, 75, 99].map(ring => (
        <polygon
          key={ring}
          points={axes.map((_, i) => point(i, ring).join(',')).join(' ')}
          fill="none"
          stroke="var(--border)"
          strokeWidth={1}
        />
      ))}
      {axes.map((g, i) => {
        const [x, y] = point(i, 112);
        return (
          <text key={g} x={x} y={y} fontSize={9} textAnchor="middle" fill="var(--muted-foreground)">
            {g.length > 16 ? g.split(' ')[0] : g}
          </text>
        );
      })}
      {data.players.map((p, k) => (
        <polygon
          key={p.player}
          points={axes.map((g, i) => point(i, p.groups[g] ?? 0).join(',')).join(' ')}
          fill={COLORS[k % COLORS.length] + '33'}
          stroke={COLORS[k % COLORS.length]}
          strokeWidth={2}
        />
      ))}
    </svg>
  );
}

function Compare({ catalogue }: { catalogue: AdvancedCatalogue }) {
  const seasons = catalogue.seasons;
  const [season, setSeason] = useState(seasons[seasons.length - 1]);
  const [names, setNames] = useState<string[]>([]);
  const [query, setQuery] = useState('');
  const [open, setOpen] = useState(false);

  const found = useAsync(
    () => (query.length >= 2 ? api.players({ search: query, season, limit: 8 }) : Promise.resolve(null)),
    [query, season],
  );
  const comparison = useAsync(
    () => (names.length >= 2 ? api.advancedCompare(names, season) : Promise.resolve(null)),
    [names.join('|'), season],
  );
  const data = comparison.data;
  const metrics: AdvancedMetricInfo[] = data
    ? catalogue.metrics.filter(m => m.goalkeeper === (data.players[0].role === 'GK'))
    : [];

  return (
    <div className="flex flex-col gap-5">
      <div className="rounded-xl p-4 flex flex-wrap gap-3 items-start" style={card}>
        <div className="relative">
          <input
            value={query}
            onChange={e => {
              setQuery(e.target.value);
              setOpen(true);
            }}
            placeholder="Add a player (two to four)…"
            className="rounded-lg px-3 py-2 text-sm w-64"
            style={field}
            disabled={names.length >= 4}
          />
          {open && found.data && found.data.players.length > 0 && (
            <div className="absolute z-10 mt-1 w-72 rounded-lg overflow-hidden" style={card}>
              {found.data.players.map(p => (
                <button
                  key={`${p.player}-${p.team}`}
                  className="block w-full text-left px-3 py-2 text-xs hover:bg-white/10"
                  style={{ color: 'var(--foreground)' }}
                  onClick={() => {
                    if (!names.includes(p.player)) setNames([...names, p.player]);
                    setQuery('');
                    setOpen(false);
                  }}
                >
                  {p.player} <span style={{ color: 'var(--muted-foreground)' }}>· {p.team} · {ROLES[p.position] ?? p.position}</span>
                </button>
              ))}
            </div>
          )}
        </div>
        <select value={season} onChange={e => setSeason(e.target.value)} className="rounded-lg px-3 py-2 text-sm" style={field}>
          {[...seasons].reverse().map(s => (
            <option key={s} value={s}>
              {seasonLabel(s)}
            </option>
          ))}
        </select>
        <div className="flex flex-wrap gap-2">
          {names.map((n, k) => (
            <button
              key={n}
              onClick={() => setNames(names.filter(x => x !== n))}
              className="text-xs px-2.5 py-1 rounded-full font-bold"
              style={{ background: COLORS[k % COLORS.length] + '22', color: COLORS[k % COLORS.length] }}
              title="Remove"
            >
              {n} ✕
            </button>
          ))}
        </div>
      </div>

      {names.length < 2 && (
        <div className="text-sm" style={{ color: 'var(--muted-foreground)' }}>
          Pick two to four players. Each is ranked against players in their own role, so a winger and a centre back can be
          laid side by side, but read each line as &ldquo;how good for their role&rdquo;.
        </div>
      )}
      {comparison.error && (
        <div className="text-sm" style={{ color: '#ff9100' }}>
          {comparison.error}
        </div>
      )}
      {data && (
        <>
          {data.mixed_roles && (
            <div className="text-xs" style={{ color: '#ffea00' }}>
              These players are in different roles; each percentile is against their own role.
            </div>
          )}
          <div className="rounded-xl p-4 grid md:grid-cols-2 gap-4 items-center" style={card}>
            <Radar data={data} />
            <div className="flex flex-col gap-2">
              {data.players.map((p, k) => (
                <div key={p.player} className="text-sm" style={{ color: COLORS[k % COLORS.length] }}>
                  <span className="font-display font-bold">{p.player}</span>{' '}
                  <span style={{ color: 'var(--muted-foreground)' }}>
                    · {p.team} · {ROLES[p.role] ?? p.role} · {p.minutes.toLocaleString()} min
                  </span>
                </div>
              ))}
            </div>
          </div>
          <div className="rounded-xl overflow-x-auto" style={card}>
            <table className="w-full text-xs">
              <thead>
                <tr style={{ color: 'var(--muted-foreground)' }}>
                  <th className="text-left px-3 py-2">Figure</th>
                  {data.players.map((p, k) => (
                    <th key={p.player} className="px-2 py-2 text-center" style={{ color: COLORS[k % COLORS.length] }}>
                      {p.player.split(' ').slice(-1)[0]}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.groups.map(g => (
                  <GroupRows key={g} group={g} metrics={metrics.filter(m => m.group === g)} data={data} />
                ))}
              </tbody>
            </table>
          </div>
          <div className="text-xs" style={{ color: 'var(--muted-foreground)', opacity: 0.8 }}>
            {NOISY_NOTE}
          </div>
        </>
      )}
    </div>
  );
}

function GroupRows({
  group,
  metrics,
  data,
}: {
  group: string;
  metrics: AdvancedMetricInfo[];
  data: AdvancedComparison;
}) {
  const shown = metrics.filter(m => data.players.some(p => p.metrics[m.slug] != null));
  if (shown.length === 0) return null;
  return (
    <>
      <tr>
        <td className="px-3 pt-3 pb-1 font-display font-bold" style={{ color: 'var(--foreground)' }}>
          {group}
        </td>
        {data.players.map(p => (
          <Cell key={p.player} value={p.groups[group] ?? null} />
        ))}
      </tr>
      {shown.map(m => (
        <tr key={m.slug}>
          <td className="px-3 py-1" style={{ color: 'var(--muted-foreground)' }} title={m.definition}>
            {m.label}
            {m.noisy && <span style={{ color: '#ffea00' }}> ~</span>}
          </td>
          {data.players.map(p => (
            <td key={p.player} className="text-center px-2 py-1 font-data" title={`${formatValue(p.values[m.slug])} per 90 / %`}>
              <span style={{ color: p.metrics[m.slug] == null ? 'var(--muted-foreground)' : getRatingBg(p.metrics[m.slug] as number) }}>
                {p.metrics[m.slug] ?? '–'}
              </span>
              <span style={{ color: 'var(--muted-foreground)' }}> · {formatValue(p.values[m.slug])}</span>
            </td>
          ))}
        </tr>
      ))}
    </>
  );
}

// --- squad ---------------------------------------------------------------------

function Squad({ catalogue }: { catalogue: AdvancedCatalogue }) {
  const seasons = catalogue.seasons;
  const [season, setSeason] = useState(seasons[seasons.length - 1]);
  const [league, setLeague] = useState('E0');
  const [team, setTeam] = useState('');

  const clubs = useAsync(() => api.advancedTable({ metrics: ['xt'], season, league, limit: 500, min_minutes: 0 }), [season, league]);
  const names = [...new Set((clubs.data?.rows ?? []).map(r => r.team))].sort();
  const chosen = team && names.includes(team) ? team : (names[0] ?? '');
  const squad = useAsync(() => (chosen ? api.advancedSquad(chosen, season) : Promise.resolve(null)), [chosen, season]);

  return (
    <div className="flex flex-col gap-5">
      <div className="rounded-xl p-4 flex flex-wrap gap-3" style={card}>
        <select value={league} onChange={e => setLeague(e.target.value)} className="rounded-lg px-3 py-2 text-sm" style={field}>
          {['E0', 'SP1', 'D1', 'I1', 'F1'].map(l => (
            <option key={l} value={l}>
              {LEAGUE_NAMES[l]}
            </option>
          ))}
        </select>
        <select value={chosen} onChange={e => setTeam(e.target.value)} className="rounded-lg px-3 py-2 text-sm" style={field}>
          {names.map(t => (
            <option key={t}>{t}</option>
          ))}
        </select>
        <select value={season} onChange={e => setSeason(e.target.value)} className="rounded-lg px-3 py-2 text-sm" style={field}>
          {[...seasons].reverse().map(s => (
            <option key={s} value={s}>
              {seasonLabel(s)}
            </option>
          ))}
        </select>
      </div>
      {squad.error && (
        <div className="text-sm" style={{ color: '#ff9100' }}>
          {squad.error}
        </div>
      )}
      {squad.data && (
        <div className="rounded-xl overflow-x-auto" style={card}>
          <table className="w-full text-xs">
            <thead>
              <tr style={{ color: 'var(--muted-foreground)' }}>
                <th className="text-left px-3 py-2">Player</th>
                <th className="px-2 py-2">Role</th>
                <th className="px-2 py-2">Min</th>
                <th className="px-2 py-2">OVR</th>
                {squad.data.groups.map(g => (
                  <th key={g} className="px-2 py-2 text-center font-normal" style={{ maxWidth: 72 }}>
                    {g}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {squad.data.players.map(p => (
                <tr key={p.player}>
                  <td className="px-3 py-1.5" style={{ color: 'var(--foreground)' }}>
                    {p.player}
                  </td>
                  <td className="text-center px-2" style={{ color: 'var(--muted-foreground)' }}>
                    {p.role}
                  </td>
                  <td className="text-center px-2 font-data" style={{ color: 'var(--muted-foreground)' }}>
                    {p.minutes}
                  </td>
                  <td className="text-center px-2 font-data" style={{ color: 'var(--foreground)' }}>
                    {p.rating ?? '–'}
                  </td>
                  {squad.data!.groups.map(g => (
                    <Cell key={g} value={p.groups[g] ?? null} />
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <div className="text-xs" style={{ color: 'var(--muted-foreground)', opacity: 0.8 }}>
        Each cell is the average percentile of that group&rsquo;s figures, weighted by how well each repeats from one season to the next (so ~ figures count for little), against the player&rsquo;s own role in the top five
        leagues. Goalkeepers are scored on goalkeeping only, so their outfield columns are empty.
      </div>
    </div>
  );
}

// --- ranking and scatter -------------------------------------------------------

function Ranking({ catalogue }: { catalogue: AdvancedCatalogue }) {
  const seasons = catalogue.seasons;
  const [season, setSeason] = useState(seasons[seasons.length - 1]);
  const [role, setRole] = useState('AMW');
  const [league, setLeague] = useState('');
  const [metric, setMetric] = useState('prog_carries');
  const [other, setOther] = useState('xa');
  const [minPct, setMinPct] = useState(0);
  const gk = role === 'GK';
  const byRole = catalogue.metrics.filter(m => m.goalkeeper === gk);
  const valid = (slug: string) => (byRole.some(m => m.slug === slug) ? slug : byRole[0].slug);
  const x = valid(metric);
  const y = valid(other);
  const info = (slug: string) => catalogue.metrics.find(m => m.slug === slug);

  const table = useAsync(
    () => api.advancedTable({ metrics: [x, y], season, role, league: league || undefined, min_percentile: minPct, limit: 300 }),
    [x, y, season, role, league, minPct],
  );
  const rows = table.data?.rows ?? [];
  const xs = rows.map(r => r.values[x]).filter((v): v is number => v != null);
  const ys = rows.map(r => r.values[y]).filter((v): v is number => v != null);
  const [xmin, xmax] = [Math.min(...xs), Math.max(...xs)];
  const [ymin, ymax] = [Math.min(...ys), Math.max(...ys)];

  return (
    <div className="flex flex-col gap-5">
      <div className="rounded-xl p-4 flex flex-wrap gap-3 items-center" style={card}>
        <select value={role} onChange={e => setRole(e.target.value)} className="rounded-lg px-3 py-2 text-sm" style={field}>
          {Object.entries(ROLES).map(([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ))}
        </select>
        <select value={league} onChange={e => setLeague(e.target.value)} className="rounded-lg px-3 py-2 text-sm" style={field}>
          <option value="">All five leagues</option>
          {['E0', 'SP1', 'D1', 'I1', 'F1'].map(l => (
            <option key={l} value={l}>
              {LEAGUE_NAMES[l]}
            </option>
          ))}
        </select>
        <select value={season} onChange={e => setSeason(e.target.value)} className="rounded-lg px-3 py-2 text-sm" style={field}>
          {[...seasons].reverse().map(s => (
            <option key={s} value={s}>
              {seasonLabel(s)}
            </option>
          ))}
        </select>
        <MetricSelect catalogue={catalogue} value={x} onChange={setMetric} goalkeeper={gk} />
        <MetricSelect catalogue={catalogue} value={y} onChange={setOther} goalkeeper={gk} />
        <label className="text-xs flex items-center gap-2" style={{ color: 'var(--muted-foreground)' }}>
          Finder: first figure at or above percentile
          <input type="range" min={0} max={95} step={5} value={minPct} onChange={e => setMinPct(Number(e.target.value))} />
          <span className="font-data" style={{ color: 'var(--foreground)' }}>
            {minPct}
          </span>
        </label>
      </div>

      {table.error && (
        <div className="text-sm" style={{ color: '#ff9100' }}>
          {table.error}
        </div>
      )}

      {rows.length > 1 && xs.length > 1 && (
        <div className="rounded-xl p-4" style={card}>
          <div className="text-xs mb-2" style={{ color: 'var(--muted-foreground)' }}>
            {info(y)?.label} (up) against {info(x)?.label} (right) · {rows.length} players · hover a point
          </div>
          <svg viewBox="0 0 640 320" className="w-full max-w-3xl mx-auto" role="img" aria-label="Scatter of two figures">
            <rect x={40} y={10} width={580} height={280} fill="none" stroke="var(--border)" />
            {rows.map(r => {
              const vx = r.values[x];
              const vy = r.values[y];
              if (vx == null || vy == null) return null;
              const px = 40 + (xmax === xmin ? 0.5 : (vx - xmin) / (xmax - xmin)) * 580;
              const py = 290 - (ymax === ymin ? 0.5 : (vy - ymin) / (ymax - ymin)) * 280;
              return (
                <circle key={`${r.player}-${r.team}`} cx={px} cy={py} r={4} fill="#00b0ff" fillOpacity={0.7}>
                  <title>
                    {r.player} ({r.team}): {formatValue(vx)}, {formatValue(vy)}
                  </title>
                </circle>
              );
            })}
          </svg>
        </div>
      )}

      <div className="rounded-xl overflow-x-auto" style={card}>
        <table className="w-full text-xs">
          <thead>
            <tr style={{ color: 'var(--muted-foreground)' }}>
              <th className="text-left px-3 py-2">#</th>
              <th className="text-left px-3 py-2">Player</th>
              <th className="px-2 py-2">Min</th>
              <th className="px-2 py-2">{info(x)?.label}{info(x)?.noisy ? ' ~' : ''}</th>
              <th className="px-2 py-2">Pct</th>
            </tr>
          </thead>
          <tbody>
            {rows.slice(0, 25).map((r, i) => (
              <tr key={`${r.player}-${r.team}`}>
                <td className="px-3 py-1.5 font-data" style={{ color: 'var(--muted-foreground)' }}>
                  {i + 1}
                </td>
                <td className="px-3 py-1.5" style={{ color: 'var(--foreground)' }}>
                  {r.player} <span style={{ color: 'var(--muted-foreground)' }}>· {r.team}</span>
                </td>
                <td className="text-center font-data" style={{ color: 'var(--muted-foreground)' }}>
                  {r.minutes}
                </td>
                <td className="text-center font-data" style={{ color: 'var(--foreground)' }}>
                  {formatValue(r.values[x])}
                </td>
                <Cell value={r.percentiles[x]} />
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="text-xs" style={{ color: 'var(--muted-foreground)', opacity: 0.8 }}>
        {NOISY_NOTE} Ranked highest first; for figures where less is better, the percentile is already turned round, so a high
        percentile is always good.
      </div>
    </div>
  );
}

// --- page ----------------------------------------------------------------------

export default function PlayerLab() {
  const [mode, setMode] = useState<Mode>('compare');
  const catalogue = useAsync(() => api.advancedMetrics(), []);

  const modes: { id: Mode; label: string }[] = [
    { id: 'compare', label: 'Compare players' },
    { id: 'squad', label: 'Squad table' },
    { id: 'rank', label: 'Ranking, finder and scatter' },
  ];

  return (
    <div className="flex flex-col gap-5">
      <div>
        <h1 className="font-display font-black text-3xl" style={{ color: 'var(--foreground)' }}>
          Player Lab
        </h1>
        <p className="text-sm mt-1 max-w-3xl" style={{ color: 'var(--muted-foreground)' }}>
          {catalogue.data ? catalogue.data.metrics.length : 'Dozens of'} measured figures per player &mdash; value of every action,
          chance creation, progression, duels, goalkeeping &mdash; each ranked against the same role in the same season. They
          describe what a player did; none of them is part of the rating or of the match predictions.
        </p>
      </div>
      <div className="flex gap-2 flex-wrap">
        {modes.map(m => (
          <button
            key={m.id}
            onClick={() => setMode(m.id)}
            className="px-4 py-2 rounded-lg text-sm font-display font-bold"
            style={{
              background: mode === m.id ? '#00e67622' : 'var(--secondary)',
              color: mode === m.id ? '#00e676' : 'var(--muted-foreground)',
            }}
          >
            {m.label}
          </button>
        ))}
      </div>
      {catalogue.error && (
        <div className="text-sm" style={{ color: '#ff9100' }}>
          {catalogue.error} — the profiles are built by <code>python -m pipelines.build_advanced</code>.
        </div>
      )}
      {catalogue.data && mode === 'compare' && <Compare catalogue={catalogue.data} />}
      {catalogue.data && mode === 'squad' && <Squad catalogue={catalogue.data} />}
      {catalogue.data && mode === 'rank' && <Ranking catalogue={catalogue.data} />}
    </div>
  );
}
