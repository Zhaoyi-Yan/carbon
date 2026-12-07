// Local self-play for trusted Python submissions using the public arena engine.
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { once } from 'node:events';
import { parseArgs } from 'node:util';

const { positionals, values } = parseArgs({
  allowPositionals: true,
  options: { 'fixed-candidate': { type: 'string' }, 'fixed-baseline': { type: 'string' } },
});
const [engineFile, seed, countText, candidateSeatText, candidate, baseline, filler] = positionals;
const hulls = ['scout', 'assault', 'sniper', 'barrage', 'heavy', 'cruiser'];
for (const hull of Object.values(values)) {
  if (!hulls.includes(hull)) throw new Error('Unknown fixed hull: ' + hull);
}
const count = Number(countText);
const candidateSeat = Number(candidateSeatText);
if (!baseline || positionals.length > 7 || ![2, 4, 6].includes(count) || ![0, count / 2].includes(candidateSeat)) {
  throw new Error('Usage: node selfplay.mjs ENGINE_JS SEED COUNT CANDIDATE_SEAT CANDIDATE_PY BASELINE_PY [FILLER_PY] [--fixed-candidate HULL] [--fixed-baseline HULL]');
}
const { ArenaEngine } = await import(pathToFileURL(resolve(engineFile)).href);
const python = `
import json, math, random, runpy, sys, time
random.seed(sys.argv[2])
agent = runpy.run_path(sys.argv[1])["agent"]
arena_map = None
for line in sys.stdin:
    obs = json.loads(line)
    if "map" in obs:
        arena_map = obs["map"]
    obs["map"] = arena_map
    config = dict(obs.pop("configuration"), playerId=obs["self"]["id"], tankType=obs["self"]["tankType"],
                  rules=obs["rules"], tankTypes=obs["rules"]["tankTypes"])
    start = time.perf_counter()
    action = agent(obs, config)
    elapsed = (time.perf_counter() - start) * 1000
    assert isinstance(action, dict)
    for key in ("move", "turn"):
        value = action.get(key, 0)
        assert type(value) in (float, int) and math.isfinite(value) and abs(value) <= 1
    assert type(action.get("fire", False)) is bool
    if "tankType" in action:
        assert action["tankType"] in {t["id"] for t in config["tankTypes"]}
    print(json.dumps([action, elapsed], allow_nan=False), flush=True)
`;
const baselineSeat = (candidateSeat + count / 2) % count;
// Without a separate filler file, the baseline also fills the remaining seats.
const fixedHulls = Array.from({ length: count }, (_, seat) => {
  if (seat === candidateSeat) return values['fixed-candidate'];
  if (seat === baselineSeat || !filler) return values['fixed-baseline'];
  return undefined;
});
const seats = Array.from({ length: count }, (_, seat) => ({
  id: String(seat), name: String(seat), tankType: fixedHulls[seat] ?? 'barrage',
}));
const arena = new ArenaEngine({ seed, participants: seats, style: 'rooms', size: 'xl',
  centerStyle: 'random', storm: true });
const workers = [];
let firstWithin120 = null;
try {
  for (const [i] of seats.entries()) {
    const strategy = i === candidateSeat ? candidate : i === baselineSeat ? baseline : (filler || baseline);
    const child = spawn(process.env.PYTHON || 'python3', ['-u', '-c', python, strategy, seed + '/' + i],
      { stdio: ['pipe', 'pipe', 'inherit'] });
    workers.push({ child, lines: createInterface({ input: child.stdout })[Symbol.asyncIterator](),
      maximumMs: 0, over100ms: 0, exit: once(child, 'exit') });
  }
  while (arena.status !== 'finished') {
    if (count === 2 && arena.time >= arena.config.preparationSeconds && firstWithin120 === null) {
      const [a, b] = arena.players.map(player => player.tank);
      if (Math.hypot(a.x - b.x, a.y - b.y) <= 120) firstWithin120 = arena.time;
    }
    const actions = Object.fromEntries(await Promise.all(arena.players.filter(p => p.alive).map(async p => {
      const w = workers[Number(p.id)];
      const obs = arena.observation(p.id, { includeMap: arena.tick === 0 });
      const configuration = { ...arena.config, physicsHz: 60, decisionHz: 15, decisionTimeoutMs: 100 };
      delete configuration.participants;
      w.child.stdin.write(JSON.stringify({ ...obs, configuration }) + '\n');
      const { done, value } = await w.lines.next();
      if (done) throw new Error('Agent at seat ' + p.id + ' exited before match end');
      const [action, ms] = JSON.parse(value);
      if (fixedHulls[Number(p.id)] && ('tankType' in action || obs.self.tankType !== fixedHulls[Number(p.id)])) {
        throw new Error('Fixed hull changed or strategy requested a hull at seat ' + p.id);
      }
      w.maximumMs = Math.max(w.maximumMs, ms);
      w.over100ms += Number(ms > 100);
      return [p.id, action];
    })));
    for (let i = 0; i < 4 && arena.status !== 'finished'; i++) arena.step(actions);
  }
  workers.forEach(w => w.child.stdin.end());
  const exits = await Promise.all(workers.map(w => w.exit));
  if (exits.some(([code]) => code !== 0)) throw new Error('Worker failed');
  const standings = arena.standings();
  const rows = standings.map(p => ({
    seat: +p.id, rank: p.rank, score: 100 * standings.reduce((sum, other) =>
      sum + (other.rank > p.rank ? 1 : other.rank === p.rank && other.id !== p.id ? 0.5 : 0), 0) / (count - 1),
    type: p.tankType, kills: p.kills, cause: p.cause, hp: p.hp, eliminatedTick: p.eliminatedTick,
    maximumMs: +workers[+p.id].maximumMs.toFixed(2), over100ms: workers[+p.id].over100ms,
  }));
  const firstHit = count === 2 ? arena.events.find(e => e.type === 'damage') : undefined;
  const duel = count === 2 ? { firstWithin120, firstDamageTick: firstHit?.tick ?? null,
    firstDamagedSeats: firstHit ? [...new Set(arena.events.filter(e => e.type === 'damage' &&
      e.tick === firstHit.tick).map(e => Number(e.playerId)))] : [] } : undefined;
  console.log(JSON.stringify({ duel, seed, count, ...(Object.keys(values).length ? { fixedHulls } : {}), centerStyle: arena.maze.centerStyle, candidateSeat,
    baselineSeat, finish: arena.finishReason, tick: arena.tick, rows }));
} finally {
  for (const { child } of workers) if (child.exitCode === null) child.kill();
}
