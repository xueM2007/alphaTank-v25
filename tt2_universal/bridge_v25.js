"use strict";

const E = require("../web_arena/tt2_engine.js");
const gpt62 = require("../web_arena/bots/gpt_god.js");
const { RIVAL_DEFS } = require("../web_arena/bots/rivals.js");

const IDLE = { rot: 0, mov: 0, shoot: false };

function mazeSignature(maze) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < maze.wallSegs.length; i++) {
    const w = maze.wallSegs[i];
    h = Math.imul(h ^ ((w.x1 | 0) + (w.y1 | 0) * 131 + (w.x2 | 0) * 17), 16777619) >>> 0;
  }
  return h;
}

function rng32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const sparArenas = new WeakMap();
function getSparArena(maze) {
  if (sparArenas.has(maze)) return sparArenas.get(maze);
  const binSize = E.CELL / 2;
  const binCols = E.W / binSize;
  const binRows = E.H / binSize;
  const bins = Array.from({ length: binCols * binRows }, (_, i) => {
    const x = (i % binCols) * binSize;
    const y = Math.floor(i / binCols) * binSize;
    return maze.wallSegs.filter(
      (w) => w.x2 >= x - 36 && w.x1 <= x + binSize + 36 && w.y2 >= y - 36 && w.y1 <= y + binSize + 36
    );
  });
  const arena = {
    distances: maze.adj.map((_, i) => E.computeBFSFrom(maze, Math.floor(i / E.COLS), i % E.COLS)),
    tracks: new WeakMap(),
    walls(x, y) {
      const c = Math.max(0, Math.min(binCols - 1, Math.floor(x / binSize)));
      const r = Math.max(0, Math.min(binRows - 1, Math.floor(y / binSize)));
      return bins[r * binCols + c];
    },
  };
  sparArenas.set(maze, arena);
  return arena;
}

function sparCheckShot(me, angle, enemies, maze, maxDist, maxBounces) {
  const cos = Math.cos(angle), sin = Math.sin(angle);
  const segs = E.traceRay(me.x + cos * (E.TANK_RADIUS + 4), me.y + sin * (E.TANK_RADIUS + 4), angle, maxDist, maxBounces, maze);
  const hitR2 = (E.TANK_RADIUS + E.BULLET_RADIUS + 1.5) ** 2;
  const armDist = E.BULLET_ARM_FRAMES * E.BULLET_SPEED;
  let minDist = Infinity;
  let hitBounce = 0;
  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    if (s.t1 > armDist) {
      const { d2 } = E.pointToSegDistSq(me.x, me.y, s.x1, s.y1, s.x2, s.y2);
      if (d2 < (E.TANK_RADIUS + 5.5) ** 2) return { hit: false, selfRisk: true, dist: Infinity, bounce: 0 };
    }
    for (let j = 0; j < enemies.length; j++) {
      const e = enemies[j];
      const { d2, t } = E.pointToSegDistSq(e.x, e.y, s.x1, s.y1, s.x2, s.y2);
      if (d2 < hitR2) {
        const total = s.t0 + t * s.len;
        if (total < minDist) { minDist = total; hitBounce = s.bounce; }
      }
    }
  }
  return { hit: minDist < Infinity, selfRisk: false, dist: minDist, bounce: hitBounce };
}

function sparNearbyDodge(me, bullets, arena, horizon, preferred) {
  const paths = [];
  for (let i = 0; i < bullets.length; i++) {
    const b = bullets[i];
    if (Math.hypot(b.x - me.x, b.y - me.y) > horizon * (E.BULLET_SPEED + E.TANK_SPEED) + 28) continue;
    let trail = arena.tracks.get(b);
    if (!trail) {
      const xs = new Float64Array(E.BULLET_LIFETIME + 1);
      const ys = new Float64Array(E.BULLET_LIFETIME + 1);
      let p = b;
      for (let t = b.age + 1; t <= E.BULLET_LIFETIME; t++) {
        p = E.stepBulletPoint(p.x, p.y, p.vx, p.vy, arena.walls(p.x, p.y));
        xs[t] = p.x; ys[t] = p.y;
      }
      trail = { xs, ys };
      arena.tracks.set(b, trail);
    }
    const first = b.ownerIdx === me.idx ? Math.max(1, E.BULLET_ARM_FRAMES - b.age) : 1;
    const last = Math.min(horizon, E.BULLET_LIFETIME - b.age);
    for (let t = first; t <= last; t++) {
      const dx = trail.xs[b.age + t] - me.x, dy = trail.ys[b.age + t] - me.y;
      if (dx * dx + dy * dy < (t * E.TANK_SPEED + 28) ** 2) {
        paths.push({ xs: trail.xs, ys: trail.ys, first, last, age: b.age });
        break;
      }
    }
  }
  if (!paths.length) return preferred;
  const evalCost = (rot, mov) => {
    const p = { x: me.x, y: me.y };
    let angle = me.angle, cost = 0;
    const speed = mov > 0 ? E.TANK_SPEED : (mov < 0 ? -E.TANK_BACK_SPEED : 0);
    for (let t = 1; t <= horizon; t++) {
      if (t < 10) angle += rot * E.ROT_SPEED;
      p.x += Math.cos(angle) * speed;
      p.y += Math.sin(angle) * speed;
      E.resolveTankWalls(p, arena.walls(p.x, p.y));
      for (let k = 0; k < paths.length; k++) {
        const pt = paths[k];
        if (t < pt.first || t > pt.last) continue;
        const d2 = (p.x - pt.xs[pt.age + t]) ** 2 + (p.y - pt.ys[pt.age + t]) ** 2;
        if (d2 < 28 ** 2) cost += ((28 - Math.sqrt(d2)) ** 2 + (d2 < 17 ** 2 ? 7000 : 0)) / (t + 2);
      }
    }
    return cost;
  };
  let best = preferred, bestCost = evalCost(best.rot, best.mov);
  if (bestCost < 1) return best;
  for (const mov of [1, -1, 0]) {
    for (const rot of [preferred.rot, 0, -1, 1]) {
      const c = evalCost(rot, mov) + (mov !== preferred.mov ? 2 : 0) + (rot !== preferred.rot ? 1 : 0);
      if (c < bestCost) { bestCost = c; best = { rot, mov }; }
    }
  }
  return best;
}

const HUMAN_ERRATIC_BOT = {
  id: "human_erratic",
  name: "Human Erratic (Train)",
  color: "#f97316",
  createBot() {
    let arena, rng, sig;
    let phase = 0, phaseLeft = 0, mode = 0, jitterRot = 0;
    return {
      onRoundStart(maze, me) {
        arena = getSparArena(maze);
        sig = mazeSignature(maze);
        rng = rng32(sig ^ ((me.idx + 1) * 2654435761));
        phase = 0; phaseLeft = 0; mode = 0; jitterRot = 0;
      },
      act(me, state) {
        const { maze, tanks, bullets } = state;
        const enemies = tanks.filter((t) => t.alive && t.idx !== me.idx);
        if (!enemies.length) return IDLE;
        let nearest = enemies[0], minDist = Infinity;
        for (const e of enemies) {
          const d = Math.hypot(e.x - me.x, e.y - me.y);
          if (d < minDist) { minDist = d; nearest = e; }
        }
        if (--phaseLeft <= 0) {
          phase = (phase + 1) % 4;
          mode = rng() < 0.22 ? -1 : (rng() < 0.25 ? 0 : 1);
          jitterRot = rng() < 0.35 ? (rng() < 0.5 ? -1 : 1) : 0;
          phaseLeft = 10 + Math.floor(rng() * 22);
        }
        const myCell = Math.floor(me.y / E.CELL) * E.COLS + Math.floor(me.x / E.CELL);
        const targetCell = Math.floor(nearest.y / E.CELL) * E.COLS + Math.floor(nearest.x / E.CELL);
        const next = E.bfsNextCell(maze, Math.floor(me.y / E.CELL), Math.floor(me.x / E.CELL), arena.distances[targetCell]);
        const wp = (minDist < 180 || !next) ? nearest : { x: (next.c + 0.5) * E.CELL, y: (next.r + 0.5) * E.CELL };
        const bearing = Math.atan2(nearest.y - me.y, nearest.x - me.x);
        const navAngle = Math.atan2(wp.y - me.y, wp.x - me.x);
        const goalAngle = minDist < 220 ? bearing : navAngle;
        let diff = E.angleDiff(goalAngle, me.angle);
        let mov = mode;
        if (minDist < 75 && Math.abs(diff) > 1.8) mov = -1;
        else if (phase === 2 && minDist > 110 && minDist < 240) mov = rng() < 0.5 ? -1 : 1;
        let rot = Math.abs(diff) > 0.08 ? Math.sign(diff) : (minDist > 160 ? jitterRot : 0);
        const mv = sparNearbyDodge(me, bullets, arena, 22, { rot, mov });
        let shoot = false;
        if (me.cooldown <= 0) {
          const look = sparCheckShot(me, me.angle + mv.rot * E.ROT_SPEED, enemies, maze, 430, 2);
          if (!look.selfRisk && (look.hit || (minDist < 190 && Math.abs(E.angleDiff(bearing, me.angle)) < 0.32 && rng() < 0.45))) {
            shoot = true;
          }
        }
        return { rot: mv.rot, mov: mv.mov, shoot };
      },
    };
  },
};

const HUMAN_RICOCHET_BOT = {
  id: "human_ricochet",
  name: "Human Ricochet (Train)",
  color: "#eab308",
  createBot() {
    let arena, rng, sweepAngle = null, sweepTTL = 0;
    return {
      onRoundStart(maze, me) {
        arena = getSparArena(maze);
        rng = rng32(mazeSignature(maze) ^ ((me.idx + 7) * 1597334677));
        sweepAngle = null; sweepTTL = 0;
      },
      act(me, state) {
        const { maze, tanks, bullets } = state;
        const enemies = tanks.filter((t) => t.alive && t.idx !== me.idx);
        if (!enemies.length) return IDLE;
        let nearest = enemies[0], minDist = Infinity;
        for (const e of enemies) {
          const d = Math.hypot(e.x - me.x, e.y - me.y);
          if (d < minDist) { minDist = d; nearest = e; }
        }
        const bearing = Math.atan2(nearest.y - me.y, nearest.x - me.x);
        if (--sweepTTL <= 0 || sweepAngle === null) {
          let bestA = bearing, bestD = Infinity;
          for (let k = -6; k <= 6; k++) {
            const a = bearing + k * 0.21;
            const res = sparCheckShot(me, a, enemies, maze, 520, 2);
            if (res.hit && !res.selfRisk) {
              const rank = res.dist + (res.bounce === 0 ? 40 : 0);
              if (rank < bestD) { bestD = rank; bestA = a; }
            }
          }
          sweepAngle = bestD < Infinity ? bestA : bearing + (rng() - 0.5) * 0.35;
          sweepTTL = 6;
        }
        const diff = E.angleDiff(sweepAngle, me.angle);
        const rot = Math.abs(diff) > 0.045 ? Math.sign(diff) : 0;
        let mov = 0;
        if (minDist > 250) mov = Math.cos(E.angleDiff(bearing, me.angle)) > 0.35 ? 1 : 0;
        else if (minDist < 120) mov = Math.cos(E.angleDiff(bearing, me.angle)) > 0 ? -1 : 1;
        else if (rng() < 0.28) mov = rng() < 0.5 ? 1 : -1;
        const mv = sparNearbyDodge(me, bullets, arena, 26, { rot, mov });
        let shoot = false;
        if (me.cooldown <= 0) {
          const res = sparCheckShot(me, me.angle + mv.rot * E.ROT_SPEED, enemies, maze, 520, 2);
          if (!res.selfRisk && res.hit) shoot = true;
        }
        return { rot: mv.rot, mov: mv.mov, shoot };
      },
    };
  },
};

const BOT_DEFS_V25 = [
  gpt62,
  ...RIVAL_DEFS,
  { id: "idle", createBot: () => ({ act: () => IDLE }) },
  HUMAN_ERRATIC_BOT,
  HUMAN_RICOCHET_BOT,
];

function enableHoldoutBots() {
  if (BOT_DEFS_V25.some((b) => b.id.startsWith("holdout_"))) return;
  require("./holdout_bridge.js");
  const base = require("./bridge_unified.js").BOT_DEFS;
  for (const def of base.slice(10)) {
    if (!BOT_DEFS_V25.some((b) => b.id === def.id)) {
      BOT_DEFS_V25.push(def);
    }
  }
}

const MAX_PLAYERS = 9;
const MAX_ENEMIES = 8;
const MAX_BULLETS = 48;
const META_DIM = 20;
const OBS_DIM = 1111;
const DIAG = Math.hypot(E.W, E.H);
const CELL_COUNT = E.ROWS * E.COLS;
const HIT_RADIUS = E.TANK_RADIUS + E.BULLET_RADIUS;
const HIT_RADIUS_SQ = HIT_RADIUS ** 2;
const ARM_DISTANCE = E.BULLET_ARM_FRAMES * E.BULLET_SPEED;
const MUZZLE_RANGE = 550;
const MUZZLE_BOUNCES = 2;
const COUNTDOWN_FRAMES = 110;
const WALL_BIN_SIZE = E.CELL / 2;
const WALL_BIN_COLS = E.W / WALL_BIN_SIZE;
const WALL_BIN_ROWS = E.H / WALL_BIN_SIZE;

function computeSeatRanks(deathFrames, winnerIdx) {
  const ranks = deathFrames.map(() => 0);
  if (winnerIdx !== null) ranks[winnerIdx] = 1;
  for (let seat = 0; seat < deathFrames.length; seat++) {
    const frame = deathFrames[seat];
    if (frame < 0) continue;
    const outlasted = deathFrames.filter((other) => other < 0 || other > frame).length;
    const tied = deathFrames.filter((other) => other === frame).length;
    ranks[seat] = outlasted + (tied + 1) / 2;
  }
  return ranks;
}

function buildWallBins(maze) {
  return Array.from({ length: WALL_BIN_COLS * WALL_BIN_ROWS }, (_, i) => {
    const x = (i % WALL_BIN_COLS) * WALL_BIN_SIZE;
    const y = Math.floor(i / WALL_BIN_COLS) * WALL_BIN_SIZE;
    return maze.wallSegs.filter(
      (w) => w.x2 >= x - 36 && w.x1 <= x + WALL_BIN_SIZE + 36 && w.y2 >= y - 36 && w.y1 <= y + WALL_BIN_SIZE + 36
    );
  });
}

function localWalls(wallBins, x, y) {
  const c = Math.max(0, Math.min(WALL_BIN_COLS - 1, Math.floor(x / WALL_BIN_SIZE)));
  const r = Math.max(0, Math.min(WALL_BIN_ROWS - 1, Math.floor(y / WALL_BIN_SIZE)));
  return wallBins[r * WALL_BIN_COLS + c];
}

function tankNavigation(me, enemy, arena) {
  const row = Math.floor(me.y / E.CELL);
  const col = Math.floor(me.x / E.CELL);
  const enemyCell = Math.floor(enemy.y / E.CELL) * E.COLS + Math.floor(enemy.x / E.CELL);
  const field = arena.bfsAll[enemyCell];
  const distance = field[row * E.COLS + col];
  const next = E.bfsNextCell(arena.match.maze, row, col, field);
  return next
    ? [distance, (next.c + 0.5) * E.CELL - me.x, (next.r + 0.5) * E.CELL - me.y]
    : [distance, enemy.x - me.x, enemy.y - me.y];
}

function hitDistance(tank, segment, armDistance = 0) {
  const start = Math.max(0, armDistance - segment.t0);
  if (start > segment.len) return Infinity;
  const dx = tank.x - segment.x1;
  const dy = tank.y - segment.y1;
  const along = dx * segment.dx + dy * segment.dy;
  const across = dx * segment.dy - dy * segment.dx;
  if (across ** 2 >= HIT_RADIUS_SQ) return Infinity;
  const halfChord = Math.sqrt(HIT_RADIUS_SQ - across ** 2);
  const hit = Math.max(start, along - halfChord);
  return hit <= segment.len && hit < along + halfChord ? segment.t0 + hit : Infinity;
}

function muzzleTrace(me, enemies, cos, sin, maze) {
  const offset = E.TANK_RADIUS + 4;
  const segments = E.traceRay(me.x + cos * offset, me.y + sin * offset, me.angle,
    MUZZLE_RANGE, MUZZLE_BOUNCES, maze);
  let enemyDistance = Infinity;
  let enemyBounces = 0;
  let hitsSelf = false;
  for (const segment of segments) {
    if (enemyDistance === Infinity) {
      for (const { enemy } of enemies) enemyDistance = Math.min(enemyDistance, hitDistance(enemy, segment));
      if (enemyDistance < Infinity) enemyBounces = segment.bounce;
    }
    hitsSelf ||= hitDistance(me, segment, ARM_DISTANCE) < Infinity;
  }
  const hitsEnemy = enemyDistance < Infinity;
  return { hitsEnemy, hitsSelf, enemyDistance: hitsEnemy ? enemyDistance : 0, enemyBounces };
}

function selfShotRiskV25(me, cos, sin, maze) {
  const offset = E.TANK_RADIUS + 4;
  const segments = E.traceRay(
    me.x + cos * offset,
    me.y + sin * offset,
    me.angle,
    260 * E.BULLET_SPEED,
    4,
    maze
  );
  let maxRisk = 0;
  for (let i = 0; i < segments.length; i++) {
    const s = segments[i];
    const startAlong = Math.max(0, ARM_DISTANCE - s.t0);
    if (startAlong > s.len) continue;
    const proj = Math.max(startAlong, Math.min(s.len, (me.x - s.x1) * s.dx + (me.y - s.y1) * s.dy));
    const d = Math.hypot(me.x - (s.x1 + s.dx * proj), me.y - (s.y1 + s.dy * proj));
    if (d < HIT_RADIUS + 18) {
      const t = (s.t0 + proj) / E.BULLET_SPEED;
      const risk = Math.max(0, 1 - (d - HIT_RADIUS) / 18) * Math.max(0.25, 1 - t / 260);
      if (risk > maxRisk) maxRisk = risk;
    }
  }
  return maxRisk;
}

function bulletThreatV25(me, bullet, maze) {
  const own = bullet.ownerIdx === me.idx;
  const life = E.BULLET_LIFETIME - bullet.age;
  const horizonFrames = Math.max(0, Math.min(75, life));
  const maxDist = horizonFrames * E.BULLET_SPEED;
  const armFrames = own ? Math.max(0, E.BULLET_ARM_FRAMES - bullet.age) : 0;
  const armDist = armFrames * E.BULLET_SPEED;
  const dx = bullet.x - me.x;
  const dy = bullet.y - me.y;
  const dist = Math.hypot(dx, dy);
  const armed = own && bullet.age < E.BULLET_ARM_FRAMES ? 0 : 1;

  if (horizonFrames <= 0 || dist > maxDist + 200) {
    return {
      bullet, dx, dy, dist, own, armed, life,
      ttc: 60, cpa: 200, score: 0,
      cx: bullet.x, cy: bullet.y, hitVx: bullet.vx, hitVy: bullet.vy,
      lethalAlarm: 0, armFrames, horizonFrames,
    };
  }

  const segs = E.traceRay(bullet.x, bullet.y, Math.atan2(bullet.vy, bullet.vx), maxDist, 3, maze);
  let bestScore = -1;
  let bestTtc = 60;
  let bestCpa = 200;
  let bestCx = bullet.x;
  let bestCy = bullet.y;
  let bestVx = bullet.vx;
  let bestVy = bullet.vy;
  let lethalAlarm = 0;
  let hitFound = false;
  let hitTtc = Infinity;
  let bestNonHitScore = -1;

  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    const startAlong = Math.max(0, armDist - s.t0);
    if (startAlong > s.len) continue;
    const proj = Math.max(startAlong, Math.min(s.len, (me.x - s.x1) * s.dx + (me.y - s.y1) * s.dy));
    const cx = s.x1 + s.dx * proj;
    const cy = s.y1 + s.dy * proj;
    const cpa = Math.hypot(me.x - cx, me.y - cy);
    const ttc = (s.t0 + proj) / E.BULLET_SPEED;
    const score = ttc <= 60 ? (1 - ttc / 60) * Math.max(0, 1 - cpa / 200) : 0;
    if (score > bestScore) bestScore = score;
    if (cpa <= HIT_RADIUS + 2.5 && ttc <= 60) {
      const alarm = 1 - ttc / 60;
      if (alarm > lethalAlarm) lethalAlarm = alarm;
    }
    const isHitSeg = cpa <= HIT_RADIUS + 6;
    if (isHitSeg) {
      if (!hitFound || ttc < hitTtc) {
        hitFound = true;
        hitTtc = ttc;
        bestTtc = ttc;
        bestCpa = cpa;
        bestCx = cx;
        bestCy = cy;
        bestVx = s.dx * E.BULLET_SPEED;
        bestVy = s.dy * E.BULLET_SPEED;
      }
    } else if (!hitFound && (score > bestNonHitScore || (score === bestNonHitScore && cpa < bestCpa))) {
      bestNonHitScore = score;
      bestTtc = ttc;
      bestCpa = cpa;
      bestCx = cx;
      bestCy = cy;
      bestVx = s.dx * E.BULLET_SPEED;
      bestVy = s.dy * E.BULLET_SPEED;
    }
  }

  if (bestScore < 0) {
    return {
      bullet, dx, dy, dist, own, armed, life,
      ttc: 60, cpa: 200, score: 0,
      cx: bullet.x, cy: bullet.y, hitVx: bullet.vx, hitVy: bullet.vy,
      lethalAlarm: 0, armFrames, horizonFrames,
    };
  }

  return {
    bullet, dx, dy, dist, own, armed, life,
    ttc: bestTtc, cpa: bestCpa, score: bestScore,
    cx: bestCx, cy: bestCy, hitVx: bestVx, hitVy: bestVy,
    lethalAlarm, armFrames, horizonFrames,
  };
}

function actionRadarV25(me, threats, wallBins) {
  const radar = new Float32Array(9);
  if (!me.alive) return radar;
  const activeTracks = [];
  for (let i = 0; i < threats.length; i++) {
    const th = threats[i];
    if (th.cpa >= 95 || th.ttc > 30 || th.horizonFrames < 1) continue;
    const tEnd = Math.min(24, th.horizonFrames);
    const xs = new Float32Array(tEnd + 1);
    const ys = new Float32Array(tEnd + 1);
    let px = th.bullet.x;
    let py = th.bullet.y;
    let pvx = th.bullet.vx;
    let pvy = th.bullet.vy;
    for (let t = 1; t <= tEnd; t++) {
      const step = E.stepBulletPoint(px, py, pvx, pvy, localWalls(wallBins, px, py));
      px = step.x;
      py = step.y;
      pvx = step.vx;
      pvy = step.vy;
      xs[t] = px;
      ys[t] = py;
    }
    activeTracks.push({ xs, ys, armStart: Math.max(1, th.armFrames), tEnd });
  }
  if (!activeTracks.length) return radar;

  let idx = 0;
  for (let rot = -1; rot <= 1; rot++) {
    for (let mov = -1; mov <= 1; mov++) {
      const p = { x: me.x, y: me.y, angle: me.angle };
      const spd = mov > 0 ? E.TANK_SPEED : (mov < 0 ? -E.TANK_BACK_SPEED : 0);
      let maxDanger = 0;
      for (let t = 1; t <= 24; t++) {
        p.angle += rot * E.ROT_SPEED;
        if (spd !== 0) {
          p.x += Math.cos(p.angle) * spd;
          p.y += Math.sin(p.angle) * spd;
          E.resolveTankWalls(p, localWalls(wallBins, p.x, p.y));
        }
        for (let k = 0; k < activeTracks.length; k++) {
          const tr = activeTracks[k];
          if (t < tr.armStart || t > tr.tEnd) continue;
          const d = Math.hypot(p.x - tr.xs[t], p.y - tr.ys[t]);
          if (d < HIT_RADIUS + 24) {
            const closeness = Math.max(0, Math.min(1, 1 - (d - HIT_RADIUS) / 24));
            const urgency = 1 - (t - 1) / 30;
            const danger = closeness * urgency;
            if (danger > maxDanger) maxDanger = danger;
          }
        }
        if (maxDanger >= 0.99) break;
      }
      radar[idx++] = maxDanger;
    }
  }
  return radar;
}

function writeValues(buffer, offset, values, clamp = false) {
  for (const value of values) {
    const number = Number(value);
    const finite = Number.isFinite(number) ? number : 0;
    offset = buffer.writeFloatLE(clamp ? Math.max(-2, Math.min(2, finite)) : finite, offset);
  }
  return offset;
}

class UnifiedMatchV25 {
  reset(seed, roles, maxRoundFrames, modeFlags) {
    const fastForward = modeFlags & 3;
    const assistMode = modeFlags >> 2;
    if (roles.length < 2 || roles.length > MAX_PLAYERS || maxRoundFrames < 1 || fastForward > 2 || assistMode !== 0) {
      throw new Error("Invalid V2.5 RESET arguments (action_assist must be 0)");
    }
    this.nextActions = roles.map(() => IDLE);
    this.externalSeats = [];
    const roster = roles.map((role, seat) => {
      if (role === -1) {
        this.externalSeats.push(seat);
        return {
          id: `ext_${seat}`, isHuman: false,
          createBot: () => ({ act: () => this.nextActions[seat] }),
        };
      }
      if (!BOT_DEFS_V25[role]) throw new Error(`Invalid role ${role} for seat ${seat}`);
      return BOT_DEFS_V25[role];
    });
    this.fastForward = this.externalSeats.length === 1 ? fastForward : 0;
    this.match = new E.TT2Match(roster, { maxGames: 1, baseSeed: seed, maxRoundFrames });
    this.match.gameNum = 1;
    this.match.baseSeed = seed;
    for (const fighter of this.match.fighters) {
      Object.assign(fighter, { wins: 0, kills: 0, selfKills: 0, survivalSum: 0, decisionsMs: 0, decisionsCount: 0 });
    }
    this.match.startRound(seed);
    this.deathFrames = roles.map(() => -1);
    const { maze } = this.match;
    this.wallBins = buildWallBins(maze);
    this.bfsAll = maze.adj.map((_, i) => E.computeBFSFrom(maze, Math.floor(i / E.COLS), i % E.COLS));
    this.innerWalls = [
      ...maze.hWalls.slice(1, E.ROWS).flat(), ...maze.vWalls.flatMap((row) => row.slice(1, E.COLS)),
    ];
    this.clearEvents();
  }

  clearEvents() {
    this.events = this.match.tanks.map(() => ({ kills: 0, selfKill: false, enemyKill: false, died: false, shots: 0 }));
  }

  tick() {
    const { match } = this;
    const shots = match.tanks.map((tank) => tank.shotsFired);
    const result = match.step();
    for (const tank of match.tanks) {
      const seat = tank.idx;
      this.events[seat].shots += tank.shotsFired - shots[seat];
      if (!tank.alive && this.deathFrames[seat] < 0) {
        this.deathFrames[seat] = match.roundFrames;
        this.events[seat].died = true;
      }
    }
    for (const event of result.events) {
      if (event.type !== "kill") continue;
      const { killerIdx, victimIdx } = event;
      if (killerIdx === victimIdx) this.events[victimIdx].selfKill = true;
      else {
        this.events[killerIdx].kills++;
        this.events[victimIdx].enemyKill = true;
      }
    }
  }

  step(substeps) {
    if (!this.match) throw new Error("STEP requires RESET first");
    if (substeps < 1) throw new Error("STEP requires at least one substep");
    this.clearEvents();
    const { match } = this;
    const learner = this.externalSeats[0];
    for (let i = 0; i < substeps && !match.roundEnded; i++) {
      if (this.fastForward && !match.tanks[learner].alive) break;
      this.tick();
    }
    if (this.fastForward && !match.tanks[learner].alive &&
      (this.fastForward === 2 || match.finishCountdown >= 0)) {
      while (!match.roundEnded) this.tick();
    }
  }

  packet() {
    const { match, externalSeats } = this;
    const { tanks, bullets, roundEnded, winnerIdx, roundFrames } = match;
    const buffer = Buffer.alloc((4 + externalSeats.length * (META_DIM + OBS_DIM)) * 4);
    let offset = writeValues(buffer, 0, [externalSeats.length, roundEnded, tanks.length, roundFrames]);
    if (!externalSeats.length) return buffer;
    const alive = tanks.filter((tank) => tank.alive);
    const clips = tanks.map(() => 0);
    for (const bullet of bullets) clips[bullet.ownerIdx]++;
    const ranks = computeSeatRanks(this.deathFrames, winnerIdx);
    for (const seat of externalSeats) {
      offset = this.writeSeat(buffer, offset, tanks[seat], alive, clips, ranks[seat]);
    }
    return buffer;
  }

  writeSeat(buffer, offset, me, alive, clips, rank) {
    const { maze, tanks, bullets, roundFrames, maxRoundFrames, roundEnded, winnerIdx, finishCountdown } = this.match;
    const cos = Math.cos(me.angle);
    const sin = Math.sin(me.angle);
    const fwd = (x, y) => x * cos + y * sin;
    const right = (x, y) => -x * sin + y * cos;
    const enemies = [];
    let minBfs = Infinity;
    for (const enemy of alive) {
      if (enemy === me) continue;
      const dx = enemy.x - me.x;
      const dy = enemy.y - me.y;
      const [bfs, wx, wy] = tankNavigation(me, enemy, this);
      minBfs = Math.min(minBfs, bfs);
      enemies.push({ enemy, dx, dy, dist: Math.hypot(dx, dy), bfs, wx, wy });
    }
    enemies.sort((a, b) => a.dist - b.dist);
    if (!enemies.length) minBfs = -1;
    const muzzle = muzzleTrace(me, enemies, cos, sin, maze);
    const selfRisk4B = selfShotRiskV25(me, cos, sin, maze);
    const threats = bullets.map((bullet) => bulletThreatV25(me, bullet, maze));
    const radar = actionRadarV25(me, threats, this.wallBins);
    const truncatedBullets = Math.max(0, bullets.length - MAX_BULLETS);
    const deathFrame = this.deathFrames[me.idx];
    const event = this.events[me.idx];
    offset = writeValues(buffer, offset, [
      roundEnded, roundEnded && winnerIdx === null && alive.length >= 2, roundEnded && alive.length === 0,
      roundEnded && winnerIdx === me.idx, me.alive, event.died, event.selfKill, event.enemyKill,
      event.kills, event.shots, rank, minBfs, enemies[0]?.dist ?? -1, roundFrames, alive.length,
      muzzle.hitsEnemy, muzzle.hitsSelf, truncatedBullets, Math.max(0, enemies.length - MAX_ENEMIES),
      deathFrame < 0 ? 0 : this.deathFrames.filter((frame) => frame === deathFrame).length,
    ]);
    offset = writeValues(buffer, offset, [
      me.x / E.W, me.y / E.H, cos, sin, me.vx / E.TANK_SPEED, me.vy / E.TANK_SPEED,
      fwd(me.vx, me.vy) / E.TANK_SPEED, right(me.vx, me.vy) / E.TANK_SPEED, me.cooldown / E.FIRE_COOLDOWN,
      clips[me.idx] / E.MAX_CLIP, me.alive, muzzle.hitsEnemy, muzzle.hitsSelf,
      muzzle.enemyDistance / MUZZLE_RANGE, muzzle.enemyBounces / MUZZLE_BOUNCES, minBfs / CELL_COUNT,
      radar[0], radar[1], radar[2], radar[3], radar[4], radar[5], radar[6], radar[7], radar[8], selfRisk4B,
      tanks.length > 2, tanks.length / MAX_PLAYERS, alive.length / tanks.length, enemies.length / MAX_ENEMIES,
      roundFrames / maxRoundFrames, finishCountdown >= 0, Math.max(0, finishCountdown) / COUNTDOWN_FRAMES,
      Math.min(1, truncatedBullets / 10),
    ], true);

    const lidar = Array.from({ length: 16 }, (_, i) => {
      const [segment] = E.traceRay(me.x, me.y, me.angle + i * Math.PI / 8, 450, 0, maze);
      return segment.len / 450;
    });
    offset = writeValues(buffer, offset, [...lidar, ...this.innerWalls], true);

    for (const { enemy, dx, dy, dist, bfs, wx, wy } of enemies.slice(0, MAX_ENEMIES)) {
      const bearing = Math.atan2(dy, dx);
      const relativeBearing = bearing - me.angle;
      const angleDelta = enemy.angle - me.angle;
      const waypointLength = Math.hypot(wx, wy) || 1;
      const [ray] = E.traceRay(me.x, me.y, bearing, dist, 0, maze);
      offset = writeValues(buffer, offset, [
        dx / E.W, dy / E.H, fwd(dx, dy) / DIAG, right(dx, dy) / DIAG, dist / DIAG,
        Math.cos(relativeBearing), Math.sin(relativeBearing), Math.cos(angleDelta), Math.sin(angleDelta),
        enemy.vx / E.TANK_SPEED, enemy.vy / E.TANK_SPEED, enemy.cooldown / E.FIRE_COOLDOWN,
        clips[enemy.idx] / E.MAX_CLIP, bfs / CELL_COUNT, fwd(wx, wy) / waypointLength,
        right(wx, wy) / waypointLength, !ray || ray.len >= dist, Math.cos(bearing + Math.PI - enemy.angle),
      ], true);
    }
    const enemyCount = Math.min(enemies.length, MAX_ENEMIES);
    offset += (MAX_ENEMIES - enemyCount) * 18 * 4;
    for (let i = 0; i < MAX_ENEMIES; i++) offset = buffer.writeFloatLE(Number(i < enemyCount), offset);

    threats.sort((a, b) => b.score - a.score || a.dist - b.dist);
    for (const { bullet, dx, dy, dist, own, armed, life, ttc, cpa, score, cx, cy, hitVx, hitVy, lethalAlarm } of threats.slice(0, MAX_BULLETS)) {
      offset = writeValues(buffer, offset, [
        fwd(dx, dy) / DIAG, right(dx, dy) / DIAG, fwd(bullet.vx, bullet.vy) / E.BULLET_SPEED,
        right(bullet.vx, bullet.vy) / E.BULLET_SPEED, dist / DIAG, own ? 1 : -1, armed,
        life / E.BULLET_LIFETIME, Math.min(1, ttc / 60), Math.min(1, cpa / 200), score,
        fwd(cx - me.x, cy - me.y) / 200, right(cx - me.x, cy - me.y) / 200,
        fwd(hitVx, hitVy) / E.BULLET_SPEED, right(hitVx, hitVy) / E.BULLET_SPEED, lethalAlarm,
      ], true);
    }
    const bulletCount = Math.min(threats.length, MAX_BULLETS);
    offset += (MAX_BULLETS - bulletCount) * 16 * 4;
    for (let i = 0; i < MAX_BULLETS; i++) offset = buffer.writeFloatLE(Number(i < bulletCount), offset);
    return offset;
  }
}

function runWorker(Match = UnifiedMatchV25) {
  if (process.argv.includes("--holdout")) enableHoldoutBots();
  const arena = new Match();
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

module.exports = { UnifiedMatchV25, BOT_DEFS_V25, enableHoldoutBots, computeSeatRanks, runWorker };
