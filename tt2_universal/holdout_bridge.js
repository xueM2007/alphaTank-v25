"use strict";

const E = require("../web_arena/tt2_engine.js");
const { UnifiedMatch, BOT_DEFS } = require("./bridge_unified.js");

const MAX_PLAYERS = 9;
const arenas = new WeakMap();
const cellOf = (p) => Math.floor(p.y / E.CELL) * E.COLS + Math.floor(p.x / E.CELL);
const center = (id) => ({ x: (id % E.COLS + 0.5) * E.CELL, y: (Math.floor(id / E.COLS) + 0.5) * E.CELL });

function arenaFor(maze) {
  if (arenas.has(maze)) return arenas.get(maze);
  const bins = maze.adj.map((_, i) => {
    const p = center(i);
    const reach = E.CELL / 2 + 36;
    return maze.wallSegs.filter(
      (w) => w.x2 >= p.x - reach && w.x1 <= p.x + reach && w.y2 >= p.y - reach && w.y1 <= p.y + reach
    );
  });
  const arena = {
    distances: maze.adj.map((_, i) => E.computeBFSFrom(maze, Math.floor(i / E.COLS), i % E.COLS)),
    tracks: new WeakMap(),
    walls(x, y) {
      const c = Math.max(0, Math.min(E.COLS - 1, Math.floor(x / E.CELL)));
      const r = Math.max(0, Math.min(E.ROWS - 1, Math.floor(y / E.CELL)));
      return bins[r * E.COLS + c];
    },
  };
  arenas.set(maze, arena);
  return arena;
}

function clearDrive(a, b, maze) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const pad = E.TANK_RADIUS + 2.8;
  for (const w of maze.wallSegs) {
    const x1 = w.x1 - pad;
    const x2 = w.x2 + pad;
    const y1 = w.y1 - pad;
    const y2 = w.y2 + pad;
    if (Math.max(a.x, b.x) < x1 || Math.min(a.x, b.x) > x2 || Math.max(a.y, b.y) < y1 || Math.min(a.y, b.y) > y2) {
      continue;
    }
    const tx1 = dx ? (x1 - a.x) / dx : -Infinity;
    const tx2 = dx ? (x2 - a.x) / dx : Infinity;
    const ty1 = dy ? (y1 - a.y) / dy : -Infinity;
    const ty2 = dy ? (y2 - a.y) / dy : Infinity;
    if (Math.max(0, Math.min(tx1, tx2), Math.min(ty1, ty2)) <= Math.min(1, Math.max(tx1, tx2), Math.max(ty1, ty2))) {
      return false;
    }
  }
  return true;
}

function waypoint(me, goal, maze, arena) {
  if (clearDrive(me, goal, maze)) return goal;
  const start = cellOf(me);
  const dest = cellOf(goal);
  const field = arena.distances[dest];
  let id = start;
  const route = [center(start)];
  while (id !== dest && route.length < 8) {
    id = maze.adj[id].find((n) => field[n] < field[id]);
    if (id === undefined) break;
    route.push(center(id));
  }
  for (let i = route.length - 1; i >= 1; i--) {
    const a = route[i - 1];
    const b = route[i];
    const after = route[i + 1] || goal;
    const nx = (b.x - a.x) / E.CELL;
    const ny = (b.y - a.y) / E.CELL;
    const x = (a.x + b.x) / 2 + nx * 19;
    const y = (a.y + b.y) / 2 + ny * 19;
    const side = Math.max(-25, Math.min(25, (after.x - x) * ny + (after.y - y) * nx));
    for (const t of [side, 0, 24, -24]) {
      const p = { x: x + ny * t, y: y + nx * t };
      if (clearDrive(me, p, maze)) return p;
    }
  }
  return route[0];
}

function glide(me, action, arena) {
  if (!action.mov) return action;
  const speed = action.mov > 0 ? E.TANK_SPEED : -E.TANK_BACK_SPEED;
  const angle = me.angle + action.rot * E.ROT_SPEED;
  const dx = Math.cos(angle) * speed * 8;
  const dy = Math.sin(angle) * speed * 8;
  const probe = { x: me.x + dx, y: me.y + dy };
  E.resolveTankWalls(probe, arena.walls(probe.x, probe.y));
  const slipX = probe.x - me.x;
  const slipY = probe.y - me.y;
  if (Math.hypot(dx - slipX, dy - slipY) < 1.3) return action;
  if (Math.hypot(slipX, slipY) < 1.6) return { rot: action.rot, mov: 0 };
  const tangent = Math.atan2(slipY * action.mov, slipX * action.mov);
  const turn = E.angleDiff(tangent, me.angle);
  return { rot: Math.abs(turn) > 0.04 ? Math.sign(turn) : action.rot, mov: action.mov };
}

function threats(me, bullets, arena, horizon) {
  const result = [];
  for (const b of bullets) {
    if (Math.hypot(b.x - me.x, b.y - me.y) > horizon * (E.BULLET_SPEED + E.TANK_SPEED) + 32) continue;
    let trail = arena.tracks.get(b);
    if (!trail) {
      const xs = new Float64Array(E.BULLET_LIFETIME + 1);
      const ys = new Float64Array(xs.length);
      let p = b;
      for (let t = b.age + 1; t <= E.BULLET_LIFETIME; t++) {
        p = E.stepBulletPoint(p.x, p.y, p.vx, p.vy, arena.walls(p.x, p.y));
        xs[t] = p.x;
        ys[t] = p.y;
      }
      trail = { xs, ys };
      arena.tracks.set(b, trail);
    }
    const first = b.ownerIdx === me.idx ? Math.max(1, E.BULLET_ARM_FRAMES - b.age) : 1;
    const last = Math.min(horizon, E.BULLET_LIFETIME - b.age);
    for (let t = first; t <= last; t++) {
      if ((trail.xs[b.age + t] - me.x) ** 2 + (trail.ys[b.age + t] - me.y) ** 2 < (t * E.TANK_SPEED + 32) ** 2) {
        result.push({ ...trail, first, last, age: b.age });
        break;
      }
    }
  }
  return result;
}

function dodge(me, paths, arena, horizon, preferred) {
  if (!paths.length) return preferred;
  function cost(rot, mov) {
    const p = { x: me.x, y: me.y };
    let angle = me.angle;
    let penalty = 0;
    const speed = mov > 0 ? E.TANK_SPEED : mov < 0 ? -E.TANK_BACK_SPEED : 0;
    for (let t = 1; t <= horizon; t++) {
      if (t < 12) angle += rot * E.ROT_SPEED;
      p.x += Math.cos(angle) * speed;
      p.y += Math.sin(angle) * speed;
      E.resolveTankWalls(p, arena.walls(p.x, p.y));
      for (const path of paths) {
        if (t < path.first || t > path.last) continue;
        const d2 = (p.x - path.xs[path.age + t]) ** 2 + (p.y - path.ys[path.age + t]) ** 2;
        if (d2 < 29 ** 2) penalty += ((29 - Math.sqrt(d2)) ** 2 + (d2 < 17 ** 2 ? 8500 : 0)) / (t + 3);
      }
    }
    return penalty;
  }
  let best = preferred;
  let min = cost(best.rot, best.mov);
  if (min < 1) return best;
  for (const mov of [1, -1, 0]) {
    for (const rot of [preferred.rot, 0, -1, 1]) {
      if (!mov && rot !== preferred.rot) continue;
      const score = cost(rot, mov) + (mov !== preferred.mov ? 2 : 0) + (rot !== preferred.rot ? 1 : 0);
      if (score < min) {
        best = { rot, mov };
        min = score;
      }
    }
  }
  return best;
}

function evaluateShot(me, angle, tanks, maze, maxDist, maxBounces) {
  const mx = me.x + Math.cos(angle) * (E.TANK_RADIUS + 4);
  const my = me.y + Math.sin(angle) * (E.TANK_RADIUS + 4);
  const segs = E.traceRay(mx, my, angle, maxDist, maxBounces, maze);
  const selfR2 = (E.TANK_RADIUS + 4.5) * (E.TANK_RADIUS + 4.5);
  const hitR2 = (E.TANK_RADIUS + 2.2) * (E.TANK_RADIUS + 2.2);

  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    if (s.t1 / E.BULLET_SPEED < E.BULLET_ARM_FRAMES) continue;
    const { d2 } = E.pointToSegDistSq(me.x, me.y, s.x1, s.y1, s.x2, s.y2);
    if (d2 < selfR2) return { hit: false, selfKill: true };
  }

  let bestHit = null;
  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    for (let t = 0; t < tanks.length; t++) {
      const e = tanks[t];
      if (!e.alive || e.idx === me.idx) continue;
      const travel = (s.t0 + s.len * 0.5) / E.BULLET_SPEED;
      const lx = e.x + e.vx * Math.min(travel * 0.55, 10);
      const ly = e.y + e.vy * Math.min(travel * 0.55, 10);
      const res = E.pointToSegDistSq(lx, ly, s.x1, s.y1, s.x2, s.y2);
      const resCur = E.pointToSegDistSq(e.x, e.y, s.x1, s.y1, s.x2, s.y2);
      const minD2 = Math.min(res.d2, resCur.d2);
      if (minD2 < hitR2) {
        const dist = s.t0 + res.u * s.len;
        if (!bestHit || dist < bestHit.dist) {
          bestHit = { hit: true, selfKill: false, dist, bounces: s.bounce, enemyIdx: e.idx };
        }
      }
    }
    if (bestHit) return bestHit;
  }
  return { hit: false, selfKill: false };
}

function makeParameterizedHoldoutBot(cfgFactoryOrObj) {
  return function createBot() {
    let arena, goalId, nav, nextRoute, lock, nextScan, random, cfg;
    return {
      onRoundStart(maze, me) {
        arena = arenaFor(maze);
        let seed = (maze.seed ^ Math.imul((me?.idx || 0) + 1, 2654435761)) >>> 0;
        random = () => {
          seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
          return seed / 4294967296;
        };
        cfg = typeof cfgFactoryOrObj === "function" ? cfgFactoryOrObj(random) : cfgFactoryOrObj;
        goalId = -1;
        nav = null;
        nextRoute = 0;
        lock = null;
        nextScan = 0;
      },
      act(me, state) {
        const curCfg = typeof cfg.dynamic === "function" ? cfg.dynamic(state, random) : cfg;
        const { maze, tanks, bullets, roundFrames } = state;
        const here = cellOf(me);
        let target = null;
        let best = Infinity;
        let own = 0;
        for (const b of bullets) if (b.ownerIdx === me.idx) own++;
        for (const e of tanks) {
          if (!e.alive || e.idx === me.idx) continue;
          const score =
            Math.hypot(e.x - me.x, e.y - me.y) + 40 * arena.distances[here][cellOf(e)] - (e.idx === goalId ? 18 : 0);
          if (score < best) {
            best = score;
            target = e;
          }
        }
        let action = { rot: 0, mov: 0 };
        const canFire = me.cooldown === 0 && own < E.MAX_CLIP;
        if (target) {
          if (roundFrames >= nextRoute || target.idx !== goalId || !nav || Math.hypot(nav.x - me.x, nav.y - me.y) < 9) {
            nav = waypoint(me, target, maze, arena);
            nextRoute = roundFrames + 7;
          }
          goalId = target.idx;
          const dist = Math.hypot(target.x - me.x, target.y - me.y);
          const travel = Math.min(19, (dist / E.BULLET_SPEED) * 0.63);
          const lead = Math.atan2(target.y + target.vy * travel - me.y, target.x + target.vx * travel - me.x);
          const heading = Math.atan2(nav.y - me.y, nav.x - me.x);
          if (roundFrames >= nextScan && own < E.MAX_CLIP) {
            nextScan = roundFrames + (curCfg.scanAngles ? 9 : 6);
            lock = null;
            let min = Infinity;
            for (let k = -1; k < curCfg.scanAngles; k++) {
              const angle =
                k < 0 ? lead : me.angle + (k % 2 ? -1 : 1) * Math.ceil(k / 2) * ((2 * Math.PI) / curCfg.scanAngles);
              const shot = evaluateShot(me, angle, tanks, maze, curCfg.rayDist, curCfg.maxBounces);
              if (!shot.hit) continue;
              const score = shot.dist + 42 * Math.abs(E.angleDiff(angle, me.angle));
              if (score < min) {
                min = score;
                lock = angle;
              }
            }
          }
          const aiming = lock !== null && own < E.MAX_CLIP;
          let diff = E.angleDiff(aiming ? lock : heading, me.angle);
          let mov = 1;
          if (!aiming && curCfg.bidirectional && Math.abs(diff) > 2.16) {
            diff = E.angleDiff(heading + Math.PI, me.angle);
            mov = -1;
          }
          if (aiming && dist < curCfg.keepDist && Math.abs(E.angleDiff(lead, me.angle)) < 0.9) mov = -1;
          else if (aiming && Math.abs(E.angleDiff(heading, me.angle)) > 1.22) mov = 0;
          else if (!aiming && Math.abs(diff) > 1.32) mov = 0;
          action = glide(me, { rot: Math.abs(diff) > 0.032 ? Math.sign(diff) : 0, mov }, arena);
          if (aiming && action.rot !== Math.sign(diff) && Math.abs(diff) > 0.05) {
            action = { rot: Math.sign(diff), mov: 0 };
          }
        }
        if (bullets.length && curCfg.dodgeHorizon) {
          const paths = threats(me, bullets, arena, curCfg.dodgeHorizon);
          action = dodge(me, paths, arena, curCfg.dodgeHorizon, action);
        }
        let shoot = false;
        if (target && canFire) {
          const angle = me.angle + action.rot * E.ROT_SPEED;
          const speed = action.mov > 0 ? E.TANK_SPEED : action.mov < 0 ? -E.TANK_BACK_SPEED : 0;
          const pose = { idx: me.idx, x: me.x + Math.cos(angle) * speed, y: me.y + Math.sin(angle) * speed };
          E.resolveTankWalls(pose, arena.walls(pose.x, pose.y));
          const probe = evaluateShot(pose, angle, tanks, maze, curCfg.rayDist, curCfg.maxBounces);
          shoot = probe.hit || (!probe.selfKill && best < 200 && random() < curCfg.sprayProb);
          if (shoot) {
            lock = null;
            nextScan = roundFrames + 4;
          }
        }
        return { ...action, shoot };
      },
    };
  };
}

const HOLDOUT_DEFS = [
  {
    id: "holdout_sniper_ricochet",
    createBot: makeParameterizedHoldoutBot({
      dodgeHorizon: 24,
      rayDist: 520,
      maxBounces: 3,
      scanAngles: 24,
      bidirectional: true,
      keepDist: 140,
      sprayProb: 0.0,
    }),
  },
  {
    id: "holdout_rush_suppressor",
    createBot: makeParameterizedHoldoutBot({
      dodgeHorizon: 8,
      rayDist: 200,
      maxBounces: 1,
      scanAngles: 6,
      bidirectional: false,
      keepDist: 30,
      sprayProb: 0.12,
    }),
  },
  {
    id: "holdout_defensive_kiter",
    createBot: makeParameterizedHoldoutBot({
      dodgeHorizon: 42,
      rayDist: 300,
      maxBounces: 1,
      scanAngles: 12,
      bidirectional: true,
      keepDist: 160,
      sprayProb: 0.0,
    }),
  },
  {
    id: "holdout_stochastic_mixer",
    createBot: makeParameterizedHoldoutBot((random) => {
      const wAmbush = random();
      const period = 90 + Math.floor(random() * 90);
      const rush = {
        dodgeHorizon: 10,
        rayDist: 210,
        maxBounces: 1,
        scanAngles: 8,
        bidirectional: false,
        keepDist: 35,
        sprayProb: 0.1,
      };
      const ambush = {
        dodgeHorizon: 32,
        rayDist: 440,
        maxBounces: 2,
        scanAngles: 24,
        bidirectional: true,
        keepDist: 135,
        sprayProb: 0.0,
      };
      return {
        dynamic(state, rng) {
          const flip = ((Math.floor(state.roundFrames / period) + (wAmbush > 0.5 ? 1 : 0)) % 2) === 1;
          return flip || rng() < wAmbush ? ambush : rush;
        },
      };
    }),
  },
];

for (const def of HOLDOUT_DEFS) {
  if (!BOT_DEFS.some((b) => b.id === def.id)) {
    BOT_DEFS.push(def);
  }
}

function runWorker() {
  const arena = new UnifiedMatch();
  const lengths = { 1: 20, 2: 29, 3: 1 };
  let pending = Buffer.alloc(0);

  function fail(error) {
    process.stdin.pause();
    process.stderr.write(`${error.stack || error}\n`, () => process.exit(1));
  }

  process.stdin.on("data", (chunk) => {
    pending = pending.length ? Buffer.concat([pending, chunk]) : chunk;
    let offset = 0;
    try {
      while (offset < pending.length) {
        const cmd = pending[offset];
        const length = lengths[cmd];
        if (!length) throw new Error(`Unknown command ${cmd}`);
        if (pending.length - offset < length) break;
        if (cmd === 3) {
          process.stdin.pause();
          process.stdout.end(() => process.exit(0));
          return;
        }
        if (cmd === 1) {
          const n = pending[offset + 5];
          if (n < 2 || n > MAX_PLAYERS) throw new Error(`Invalid player count ${n}`);
          const roles = Array.from({ length: n }, (_, seat) => pending.readInt8(offset + 11 + seat));
          arena.reset(pending.readInt32LE(offset + 1), roles, pending.readInt32LE(offset + 6), pending[offset + 10]);
        } else {
          for (const seat of arena.externalSeats ?? []) {
            const pos = offset + 2 + seat * 3;
            const rot = pending.readInt8(pos);
            const mov = pending.readInt8(pos + 1);
            const shoot = pending[pos + 2];
            if (Math.abs(rot) > 1 || Math.abs(mov) > 1 || shoot > 1) throw new Error(`Invalid action for seat ${seat}`);
            arena.nextActions[seat] = { rot, mov, shoot: shoot === 1 };
          }
          arena.step(pending[offset + 1]);
        }
        process.stdout.write(arena.packet());
        offset += length;
      }
      pending = pending.subarray(offset);
    } catch (error) {
      fail(error);
    }
  });
  process.stdin.on("end", () => {
    if (pending.length) fail(new Error("Incomplete command at end of input"));
  });
  process.stdin.on("error", fail);
}

if (require.main === module) runWorker();
