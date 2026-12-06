"use strict";

const E = require("../web_arena/tt2_engine.js");
const gpt62 = require("../web_arena/bots/gpt_god.js");
const { RIVAL_DEFS, makeActionAssist } = require("../web_arena/bots/rivals.js");

const IDLE = { rot: 0, mov: 0, shoot: false };
const BOT_DEFS = [gpt62, ...RIVAL_DEFS, { id: "idle", createBot: () => ({ act: () => IDLE }) }];
const MAX_PLAYERS = 9;
const MAX_ENEMIES = 8;
const MAX_BULLETS = 48;
const META_DIM = 20;
const OBS_DIM = 861;
const DIAG = Math.hypot(E.W, E.H);
const CELL_COUNT = E.ROWS * E.COLS;
const HIT_RADIUS_SQ = (E.TANK_RADIUS + E.BULLET_RADIUS) ** 2;
const ARM_DISTANCE = E.BULLET_ARM_FRAMES * E.BULLET_SPEED;
const MUZZLE_RANGE = 550;
const MUZZLE_BOUNCES = 2;
const COUNTDOWN_FRAMES = 110;

function computeSeatRanks(deathFrames, winnerIdx) {
  const ranks = deathFrames.map(() => 0);
  if (winnerIdx !== null) ranks[winnerIdx] = 1;
  for (let seat = 0; seat < deathFrames.length; seat++) {
    const frame = deathFrames[seat];
    if (frame < 0) continue;
    // Still-living tanks and tanks that died later both outlasted this group.
    const outlasted = deathFrames.filter((other) => other < 0 || other > frame).length;
    const tied = deathFrames.filter((other) => other === frame).length;
    ranks[seat] = outlasted + (tied + 1) / 2;
  }
  return ranks;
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

function bulletThreat(me, bullet) {
  const dx = bullet.x - me.x;
  const dy = bullet.y - me.y;
  const vx = bullet.vx - me.vx;
  const vy = bullet.vy - me.vy;
  const speedSq = vx * vx + vy * vy;
  const ttc = speedSq > 1e-9 ? Math.max(0, -(dx * vx + dy * vy) / speedSq) : 0;
  const cpa = Math.hypot(dx + vx * ttc, dy + vy * ttc);
  const own = bullet.ownerIdx === me.idx;
  const armed = !own || bullet.age >= E.BULLET_ARM_FRAMES;
  const life = E.BULLET_LIFETIME - bullet.age;
  const score = armed && ttc <= Math.min(60, life) ? (1 - ttc / 60) * Math.max(0, 1 - cpa / 200) : 0;
  return { bullet, dx, dy, dist: Math.hypot(dx, dy), own, armed, life, ttc, cpa, score };
}

function writeValues(buffer, offset, values, clamp = false) {
  for (const value of values) {
    const number = Number(value);
    const finite = Number.isFinite(number) ? number : 0;
    offset = buffer.writeFloatLE(clamp ? Math.max(-2, Math.min(2, finite)) : finite, offset);
  }
  return offset;
}

class UnifiedMatch {
  reset(seed, roles, maxRoundFrames, modeFlags) {
    // The low two bits retain the original fast-forward values.
    const fastForward = modeFlags & 3;
    const assistMode = modeFlags >> 2;
    if (roles.length < 2 || roles.length > MAX_PLAYERS || maxRoundFrames < 1 || fastForward > 2 || assistMode > 6) {
      throw new Error("Invalid RESET player count, round frame limit or fast-forward mode");
    }
    this.nextActions = roles.map(() => IDLE);
    this.externalSeats = [];
    this.actionAssist = null;
    const roster = roles.map((role, seat) => {
      if (role === -1) {
        this.externalSeats.push(seat);
        return {
          id: `ext_${seat}`, isHuman: false,
          createBot: () => ({
            act: (me, state) => {
              const preferred = this.nextActions[seat];
              return this.actionAssist === null ? preferred : this.actionAssist(me, state, preferred);
            },
          }),
        };
      }
      if (!BOT_DEFS[role]) throw new Error(`Invalid role ${role} for seat ${seat}`);
      return BOT_DEFS[role];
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
    if (assistMode) this.actionAssist = makeActionAssist(maze, assistMode);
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

    const threats = bullets.map((bullet) => bulletThreat(me, bullet));
    threats.sort((a, b) => b.score - a.score || a.dist - b.dist);
    for (const { bullet, dx, dy, dist, own, armed, life, ttc, cpa, score } of threats.slice(0, MAX_BULLETS)) {
      offset = writeValues(buffer, offset, [
        fwd(dx, dy) / DIAG, right(dx, dy) / DIAG, fwd(bullet.vx, bullet.vy) / E.BULLET_SPEED,
        right(bullet.vx, bullet.vy) / E.BULLET_SPEED, dist / DIAG, own ? 1 : -1, armed,
        life / E.BULLET_LIFETIME, Math.min(1, ttc / 60), Math.min(1, cpa / 200), score,
      ], true);
    }
    const bulletCount = Math.min(threats.length, MAX_BULLETS);
    offset += (MAX_BULLETS - bulletCount) * 11 * 4;
    for (let i = 0; i < MAX_BULLETS; i++) offset = buffer.writeFloatLE(Number(i < bulletCount), offset);
    return offset;
  }
}

function runWorker(Match = UnifiedMatch) {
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

module.exports = { UnifiedMatch, BOT_DEFS, computeSeatRanks, runWorker };
