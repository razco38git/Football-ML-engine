import { useState } from 'react';
import { api, LEAGUE_NAMES, seasonLabel, type PlayerRating, type TeamStrength } from '../api/client';
import { getRatingBg, getRatingTextColor, teamColor } from '../api/display';
import { useAsync } from '../api/hooks';
import { EloPanel } from './EloPanel';
import { LeagueStrengthPanel } from './LeagueStrength';

const LINES: { key: keyof TeamStrength; label: string }[] = [
  { key: 'strength_goalkeeper', label: 'GK' },
  { key: 'strength_defence', label: 'DEF' },
  { key: 'strength_midfield', label: 'MID' },
  { key: 'strength_attack', label: 'ATT' },
];

/**
 * The same four lines from the pre-season rating.
 *
 * A row shows one or the other, never a mix: the two are built from different
 * squads, so a defence from the measured rating beside an attack from the
 * pre-season one would be a team that never existed. Which one a row is
 * showing is on the row, next to the overall.
 */
const PRE_LINES: { key: keyof TeamStrength; label: string }[] = [
  { key: 'squad_goalkeeper', label: 'GK' },
  { key: 'squad_defence', label: 'DEF' },
  { key: 'squad_midfield', label: 'MID' },
  { key: 'squad_attack', label: 'ATT' },
];

function Badge({ value, size = 34 }: { value: number | null; size?: number }) {
  if (value == null) {
    return (
      <span
        className="inline-flex items-center justify-center rounded font-display"
        style={{
          width: size, height: size * 0.78, background: 'var(--secondary)',
          color: 'var(--muted-foreground)', fontSize: size * 0.36,
        }}
      >
        –
      </span>
    );
  }
  const rounded = Math.round(value);
  return (
    <span
      className="inline-flex items-center justify-center rounded font-display font-bold"
      style={{
        width: size, height: size * 0.78, fontSize: size * 0.38,
        background: getRatingBg(rounded), color: getRatingTextColor(rounded),
      }}
    >
      {rounded}
    </span>
  );
}

/**
 * Elo, match by match.
 *
 * The only rating here that moves *within* a season. The squad rating beside it
 * is a whole-season number, fixed from one August to the next, so charting that
 * would draw a staircase with one step a year. Elo updates on every result,
 * which is what makes a trend line mean something — and it is also the single
 * largest input to the match model, so this is the closest thing the site has
 * to "what does the model currently think of this team".
 */
function EloTrend({ team }: { team: string }) {
  const { data } = useAsync(() => api.teamElo(team, 3), [team]);
  if (!data || data.points.length < 3) return null;

  const values = data.points.map(p => p.elo);
  const low = Math.min(...values);
  const high = Math.max(...values);
  const first = values[0];
  const change = data.current - first;

  return (
    <div className="mb-6">
      <div className="flex items-baseline justify-between mb-2">
        <div className="text-xs font-display font-bold uppercase tracking-wider" style={{ color: 'var(--muted-foreground)' }}>
          Elo · last {data.points.length} matches
        </div>
        <div className="flex items-baseline gap-2">
          <span className="font-data font-bold text-sm" style={{ color: 'var(--foreground)' }}>
            {Math.round(data.current)}
          </span>
          <span
            className="font-data text-xs"
            style={{ color: change >= 0 ? '#00e676' : '#f44336' }}
          >
            {change >= 0 ? '+' : '−'}{Math.abs(Math.round(change))}
          </span>
        </div>
      </div>
      <svg width="100%" height={70} viewBox={`0 0 ${data.points.length} 70`} preserveAspectRatio="none">
        <polyline
          points={values
            .map((v, i) => `${i},${68 - ((v - low) / (high - low || 1)) * 64}`)
            .join(' ')}
          fill="none"
          stroke={change >= 0 ? '#00e676' : '#f44336'}
          strokeWidth={0.6}
          vectorEffect="non-scaling-stroke"
        />
      </svg>
      <div className="flex justify-between" style={{ fontSize: 9, color: 'var(--muted-foreground)' }}>
        <span>{data.points[0].date}</span>
        <span>a rating only moves when a result surprises it</span>
        <span>{data.points[data.points.length - 1].date}</span>
      </div>
    </div>
  );
}

function SquadPanel({ team, onClose }: { team: TeamStrength; onClose: () => void }) {
  // The season the row came from, not whatever the player file's newest is:
  // those differ, and the panel header and the squad under it disagreed.
  const { data, loading, error } = useAsync(
    () => api.squad(team.team, team.season),
    [team.team, team.season],
  );
  const color = teamColor(team.team);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ background: 'rgba(0,0,0,0.8)' }}
      onClick={onClose}
    >
      <div
        className="rounded-2xl w-full max-w-2xl max-h-[90vh] overflow-y-auto"
        style={{ background: 'var(--card)', border: '1px solid var(--border)' }}
        onClick={e => e.stopPropagation()}
      >
        <div
          className="p-6 relative"
          style={{ background: 'linear-gradient(135deg, #0d1a2e 0%, #1a0d2e 100%)', borderBottom: '1px solid var(--border)' }}
        >
          <button
            onClick={onClose}
            className="absolute top-4 right-4 w-8 h-8 rounded-full flex items-center justify-center text-sm hover:bg-white/10"
            style={{ color: 'var(--muted-foreground)' }}
          >
            ✕
          </button>
          <div className="flex items-center gap-4">
            <div
              className="w-16 h-16 rounded-xl flex items-center justify-center text-xl font-display font-black"
              style={{ background: color + '33', border: `2px solid ${color}66`, color }}
            >
              {team.team.slice(0, 2).toUpperCase()}
            </div>
            <div className="flex-1">
              <div className="font-display font-black text-2xl" style={{ color: 'var(--foreground)' }}>
                {team.team}
              </div>
              <div className="text-sm" style={{ color: 'var(--muted-foreground)' }}>
                {LEAGUE_NAMES[team.league] ?? team.league} · {team.season.slice(0, 2)}/{team.season.slice(2)}
                {' · '}built from {team.n_players} players
                {team.strength_overall == null && team.squad_overall != null
                  && team.squad_from_history != null
                  ? ` · ${team.squad_from_history} of them rated by us`
                  : ''}
              </div>
            </div>
            <Badge value={team.strength_overall ?? team.squad_overall} size={54} />
          </div>
        </div>

        <div className="p-6">
          <EloTrend team={team.team} />

          <div className="text-xs font-display font-bold uppercase tracking-wider mb-3" style={{ color: 'var(--muted-foreground)' }}>
            Squad by minutes played
          </div>

          {/* The two can disagree about who is in the squad, and saying so is
              the only honest option: this list is our rated players, and a
              pre-season rating was built from EA's September roster instead.
              Early in a season that list is nearly empty, which is exactly why
              the rating above it had to come from somewhere else. */}
          {team.strength_overall == null && team.squad_overall != null && (
            <div className="text-xs mb-3 leading-relaxed" style={{ color: 'var(--muted-foreground)' }}>
              The {team.squad_overall.toFixed(0)} above is the{' '}
              <strong style={{ color: '#a78bfa' }}>pre-season</strong> rating, built from
              EA&rsquo;s September squad with last season&rsquo;s ratings. The list below is
              something else: the players who have passed 450 minutes for this club{' '}
              <em>this</em> season and so have a rating of their own yet. It will be short, and
              it fills up as the season does.
            </div>
          )}

          {loading && (
            <div className="text-sm py-6 text-center" style={{ color: 'var(--muted-foreground)' }}>Loading…</div>
          )}
          {error && <div className="text-sm py-6 text-center" style={{ color: '#f44336' }}>{error}</div>}

          {data && (
            <div className="flex flex-col gap-1">
              {data.slice(0, 22).map((p: PlayerRating, i) => (
                <div
                  key={`${p.player}-${i}`}
                  className="flex items-center gap-3 py-1.5"
                  style={{ borderBottom: i < Math.min(data.length, 22) - 1 ? '1px solid var(--border)' : undefined }}
                >
                  <Badge value={p.rating} size={30} />
                  <span
                    className="text-xs font-display font-bold px-1.5 py-0.5 rounded"
                    style={{ background: 'var(--secondary)', color: 'var(--muted-foreground)', minWidth: 32, textAlign: 'center' }}
                  >
                    {p.position}
                  </span>
                  <span className="text-sm flex-1 truncate" style={{ color: 'var(--foreground)' }}>{p.player}</span>
                  <span className="text-xs font-data" style={{ color: 'var(--muted-foreground)' }}>
                    {p.minutes.toLocaleString()} min
                  </span>
                </div>
              ))}
            </div>
          )}

          <div className="mt-4 pt-3 text-xs" style={{ borderTop: '1px solid var(--border)', color: 'var(--muted-foreground)' }}>
            The rating uses the likely starting eleven — the highest-minute player in each
            formation slot. Minutes are the best available evidence of who a manager picks:
            predicted line-ups for unplayed matches are not published anywhere readable.
          </div>
        </div>
      </div>
    </div>
  );
}

export default function TeamStrength() {
  const [league, setLeague] = useState('All');
  const [season, setSeason] = useState('');
  const [selected, setSelected] = useState<TeamStrength | null>(null);

  const { data, loading, error, reload } = useAsync(
    () => api.teams(league === 'All' ? undefined : league, 100, season || undefined),
    [league, season],
  );

  const rows = data?.teams ?? [];
  const preSeasonOrder = data?.ordered_by === 'pre-season';
  const value = (t: TeamStrength) =>
    preSeasonOrder ? t.squad_overall : t.strength_overall;
  const best = (rows.length > 0 ? value(rows[0]) : null) ?? 100;
  // A squad is rated from the season's own players, so an earlier season shows
  // that season's team -- which is the point of being able to pick one, and
  // worth saying out loud rather than leaving the reader to infer it.
  const isPrevious = Boolean(
    data?.season && data.seasons.length > 0 && data.seasons[0] !== data.season,
  );

  return (
    <div>
      <div className="mb-6">
        <h2 className="font-display font-bold text-3xl" style={{ color: 'var(--foreground)' }}>
          Team Strength
        </h2>
        <p className="mt-1 text-sm" style={{ color: 'var(--muted-foreground)' }}>
          Built from the top fifteen players by rating, weighted by line. Click a team to see
          the squad behind it, or a league to filter to it.
        </p>
        <p className="mt-2 text-xs leading-relaxed" style={{ color: 'var(--muted-foreground)' }}>
          Two ratings, and they are not interchangeable.{' '}
          <strong style={{ color: 'var(--foreground)' }}>OVR</strong> is measured: the players who
          actually turned out, rated on what they did.{' '}
          <strong style={{ color: 'var(--foreground)' }}>PRE</strong> is the pre-season squad EA
          listed in September, each player carrying last season&rsquo;s rating — so it exists from
          matchweek one, misses every January transfer, and is measurably the weaker of the two
          wherever both exist (it predicts next season&rsquo;s points at 0.70 against 0.76). We
          measured why: swapping to EA&rsquo;s squad list costs almost nothing, and the whole gap
          is last season&rsquo;s ratings being last season&rsquo;s.
        </p>
      </div>

      {data?.provisional && data.season && (
        <div role="note" className="mb-5 text-sm leading-relaxed rounded-xl p-4"
             style={{ background: 'var(--card)', border: '1px solid #ffb300',
                      color: 'var(--muted-foreground)' }}>
          <strong style={{ color: '#ffb300' }}>
            Provisional {seasonLabel(data.season)} ratings.
          </strong>{' '}
          Understat cannot be reached, so OVR and the four line ratings for this season are
          built from stand-in player ratings
          {data.provisional_source === 'bzzoiro'
            ? ' (Bzzoiro for expected goals, FBref for the rest)'
            : ' (FBref, without expected goals)'}.
          Tested against Understat, team ratings made this way differ by about{' '}
          {data.provisional_source === 'bzzoiro' ? '0.7' : '1.4'} points on average. Match
          predictions are not affected: they use last season&rsquo;s ratings.
        </div>
      )}

      {/* Clicking a league filters the table below it. */}
      <LeagueStrengthPanel onPick={setLeague} />

      {/* Elo sits above the squad table rather than inside a team's panel: the
          two ratings disagree often, and a reader who meets the squad numbers
          first without being told what the other one measures will try to
          reconcile them. */}
      <EloPanel />

      <div className="flex flex-wrap gap-3 mb-5 items-center">
        <select
          value={league}
          onChange={e => setLeague(e.target.value)}
          className="px-3 py-2 rounded-lg text-sm"
          style={{ background: 'var(--card)', border: '1px solid var(--border)', color: 'var(--foreground)' }}
        >
          <option value="All">All leagues</option>
          {Object.entries(LEAGUE_NAMES).map(([code, name]) => (
            <option key={code} value={code}>{name}</option>
          ))}
        </select>
        <select
          value={data?.season ?? season}
          onChange={e => setSeason(e.target.value)}
          className="px-3 py-2 rounded-lg text-sm"
          style={{ background: 'var(--card)', border: '1px solid var(--border)', color: 'var(--foreground)' }}
        >
          {(data?.seasons ?? []).map(s => (
            <option key={s} value={s}>{seasonLabel(s)}</option>
          ))}
        </select>
        {rows.length > 0 && (
          <span className="text-xs ml-auto" style={{ color: 'var(--muted-foreground)' }}>
            {rows.length} teams{isPrevious ? ` · ${seasonLabel(data!.season!)}` : ''}
          </span>
        )}
      </div>

      {preSeasonOrder && rows.length > 0 && (
        <div
          className="rounded-xl p-3 mb-4 text-xs leading-relaxed"
          style={{ background: 'rgba(167,139,250,0.08)', border: '1px solid rgba(167,139,250,0.25)', color: 'var(--muted-foreground)' }}
        >
          Ordered by the <strong style={{ color: '#a78bfa' }}>pre-season</strong> rating, because
          this season is too young for the measured one: a club needs eleven players past the
          450-minute gate before it gets rated at all. Expect this table to re-order as the
          measured column fills in.
        </div>
      )}

      {error && (
        <div className="rounded-xl p-6 text-center" style={{ background: 'rgba(244,67,54,0.08)', border: '1px solid rgba(244,67,54,0.25)' }}>
          <div className="text-sm mb-3" style={{ color: '#f44336' }}>{error}</div>
          <button
            onClick={reload}
            className="px-4 py-2 rounded-lg text-sm font-display font-bold"
            style={{ background: 'rgba(244,67,54,0.15)', color: '#f44336' }}
          >
            Retry
          </button>
        </div>
      )}

      {loading && !data && (
        <div className="text-center py-16 text-sm" style={{ color: 'var(--muted-foreground)' }}>
          Loading team ratings…
        </div>
      )}

      {data && (
        <div className="flex flex-col gap-2">
          {rows.map((t, i) => {
            // One rating per row. Measured when it exists, pre-season when it
            // does not -- which is every club early in a season.
            const usePre = t.strength_overall == null && t.squad_overall != null;
            const lines = usePre ? PRE_LINES : LINES;
            const overall = usePre ? t.squad_overall : t.strength_overall;
            return (
            <div
              key={`${t.team}-${i}`}
              onClick={() => setSelected(t)}
              className="rounded-xl p-4 cursor-pointer transition-colors hover:bg-white/5"
              style={{ background: 'var(--card)', border: '1px solid var(--border)' }}
            >
              <div className="flex items-center gap-4">
                <span className="text-xs font-data w-6 text-right" style={{ color: 'var(--muted-foreground)' }}>
                  {i + 1}
                </span>
                <div
                  className="w-9 h-9 rounded-lg flex items-center justify-center text-xs font-display font-bold flex-shrink-0"
                  style={{ background: teamColor(t.team) + '22', color: teamColor(t.team) }}
                >
                  {t.team.slice(0, 2).toUpperCase()}
                </div>
                <div style={{ minWidth: 0, flex: '0 0 180px' }}>
                  <div className="font-display font-bold text-base truncate" style={{ color: 'var(--foreground)' }}>
                    {t.team}
                  </div>
                  <div className="text-xs" style={{ color: 'var(--muted-foreground)' }}>
                    {LEAGUE_NAMES[t.league] ?? t.league}
                  </div>
                </div>

                <div className="flex-1 min-w-0">
                  <div className="h-2 rounded-full" style={{ background: 'var(--secondary)' }}>
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${((value(t) ?? overall ?? 0) / best) * 100}%`,
                        background: usePre
                          ? 'linear-gradient(90deg, #a78bfa, #3b82f6)'
                          : 'linear-gradient(90deg, #00e676, #3b82f6)',
                      }}
                    />
                  </div>
                </div>

                <div className="flex items-center gap-3 flex-shrink-0">
                  {lines.map(line => (
                    <div key={String(line.key)} className="flex flex-col items-center gap-0.5">
                      <Badge value={t[line.key] as number | null} size={30} />
                      <span style={{ fontSize: 9, color: 'var(--muted-foreground)' }}>{line.label}</span>
                    </div>
                  ))}
                  <div className="flex flex-col items-center gap-0.5 ml-1">
                    <Badge value={overall} size={40} />
                    <span
                      style={{ fontSize: 9, color: usePre ? '#a78bfa' : 'var(--muted-foreground)' }}
                      title={usePre
                        ? 'Pre-season: September squad, last season’s ratings'
                        : 'Measured: the players who actually turned out'}
                    >
                      {usePre ? 'PRE' : 'OVR'}
                    </span>
                  </div>
                  {/* Both, where both exist, so the two can be compared on one
                      row rather than on two different pages. */}
                  {!usePre && t.squad_overall != null && (
                    <div className="flex flex-col items-center gap-0.5" style={{ opacity: 0.55 }}>
                      <Badge value={t.squad_overall} size={30} />
                      <span style={{ fontSize: 9, color: '#a78bfa' }}>PRE</span>
                    </div>
                  )}
                </div>
              </div>
            </div>
            );
          })}
        </div>
      )}

      {selected && <SquadPanel team={selected} onClose={() => setSelected(null)} />}
    </div>
  );
}
