(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory(require("../tt2_engine.js"));
  } else {
    root.TT2Rivals = factory(root.TT2Engine);
  }
}(typeof self !== "undefined" ? self : this, function (E) {
  "use strict";

  const arenas = new WeakMap();
  const cellOf = p => Math.floor(p.y / E.CELL) * E.COLS + Math.floor(p.x / E.CELL);
  const center = id => ({ x: (id % E.COLS + 0.5) * E.CELL, y: (Math.floor(id / E.COLS) + 0.5) * E.CELL });

  function arenaFor(maze) {
    if (arenas.has(maze)) return arenas.get(maze);
    const bins = maze.adj.map((_, i) => {
      const p = center(i), reach = E.CELL / 2 + 36;
      return maze.wallSegs.filter(w => w.x2 >= p.x - reach && w.x1 <= p.x + reach &&
        w.y2 >= p.y - reach && w.y1 <= p.y + reach);
    });
    const arena = {
      distances: maze.adj.map((_, i) => E.computeBFSFrom(maze, Math.floor(i / E.COLS), i % E.COLS)),
      tracks: new WeakMap(),
      walls(x, y) {
        const c = Math.max(0, Math.min(E.COLS - 1, Math.floor(x / E.CELL)));
        const r = Math.max(0, Math.min(E.ROWS - 1, Math.floor(y / E.CELL)));
        return bins[r * E.COLS + c];
      }
    };
    arenas.set(maze, arena);
    return arena;
  }

  // Intersect the centre line with wall rectangles expanded by hull clearance.
  function clearDrive(a, b, maze) {
    const dx = b.x - a.x, dy = b.y - a.y, pad = E.TANK_RADIUS + 2.8;
    for (const w of maze.wallSegs) {
      const x1 = w.x1 - pad, x2 = w.x2 + pad, y1 = w.y1 - pad, y2 = w.y2 + pad;
      if (Math.max(a.x, b.x) < x1 || Math.min(a.x, b.x) > x2 ||
          Math.max(a.y, b.y) < y1 || Math.min(a.y, b.y) > y2) continue;
      const tx1 = dx ? (x1 - a.x) / dx : -Infinity, tx2 = dx ? (x2 - a.x) / dx : Infinity;
      const ty1 = dy ? (y1 - a.y) / dy : -Infinity, ty2 = dy ? (y2 - a.y) / dy : Infinity;
      if (Math.max(0, Math.min(tx1, tx2), Math.min(ty1, ty2)) <=
          Math.min(1, Math.max(tx1, tx2), Math.max(ty1, ty2))) return false;
    }
    return true;
  }

  function waypoint(me, goal, maze, arena) {
    if (clearDrive(me, goal, maze)) return goal;
    const start = cellOf(me), dest = cellOf(goal), field = arena.distances[dest];
    let id = start;
    const route = [center(start)];
    while (id !== dest && route.length < 8) {
      id = maze.adj[id].find(n => field[n] < field[id]);
      if (id === undefined) break;
      route.push(center(id));
    }
    // Look through successive doors, aiming just beyond the threshold.
    // Slide the crossing along the door to clear the inside of the next bend.
    for (let i = route.length - 1; i >= 1; i--) {
      const a = route[i - 1], b = route[i], after = route[i + 1] || goal;
      const nx = (b.x - a.x) / E.CELL, ny = (b.y - a.y) / E.CELL;
      const x = (a.x + b.x) / 2 + nx * 19, y = (a.y + b.y) / 2 + ny * 19;
      const side = Math.max(-25, Math.min(25, (after.x - x) * ny + (after.y - y) * nx));
      for (const t of [side, 0, 24, -24]) {
        const p = { x: x + ny * t, y: y + nx * t };
        if (clearDrive(me, p, maze)) return p;
      }
    }
    // A wall slide can leave the hull inside the extra planning margin.
    return route[0];
  }

  function glide(me, action, arena) {
    if (!action.mov) return action;
    const speed = action.mov > 0 ? E.TANK_SPEED : -E.TANK_BACK_SPEED;
    const angle = me.angle + action.rot * E.ROT_SPEED;
    const dx = Math.cos(angle) * speed * 8, dy = Math.sin(angle) * speed * 8;
    const probe = { x: me.x + dx, y: me.y + dy };
    E.resolveTankWalls(probe, arena.walls(probe.x, probe.y));
    const slipX = probe.x - me.x, slipY = probe.y - me.y;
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
        const xs = new Float64Array(E.BULLET_LIFETIME + 1), ys = new Float64Array(xs.length);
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
        if ((trail.xs[b.age+t]-me.x)**2 + (trail.ys[b.age+t]-me.y)**2 < (t*E.TANK_SPEED+32)**2) {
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
      let angle = me.angle, penalty = 0;
      const speed = mov > 0 ? E.TANK_SPEED : mov < 0 ? -E.TANK_BACK_SPEED : 0;
      for (let t = 1; t <= horizon; t++) {
        if (t < 12) angle += rot * E.ROT_SPEED;
        p.x += Math.cos(angle) * speed;
        p.y += Math.sin(angle) * speed;
        E.resolveTankWalls(p, arena.walls(p.x, p.y));
        for (const path of paths) {
          if (t < path.first || t > path.last) continue;
          const d2 = (p.x - path.xs[path.age + t])**2 + (p.y - path.ys[path.age + t])**2;
          if (d2 < 29**2) penalty += ((29 - Math.sqrt(d2))**2 + (d2 < 17**2 ? 8500 : 0)) / (t + 3);
        }
      }
      return penalty;
    }
    let best = preferred, min = cost(best.rot, best.mov);
    if (min < 1) return best;
    for (const mov of [1,-1,0]) for (const rot of [preferred.rot,0,-1,1]) {
      if (!mov && rot !== preferred.rot) continue;
      const score = cost(rot, mov) + (mov !== preferred.mov ? 2 : 0) + (rot !== preferred.rot ? 1 : 0);
      if (score < min) { best = { rot, mov }; min = score; }
    }
    return best;
  }

  function evaluateShot(me, angle, tanks, maze, maxDist, maxBounces) {
    const mx = me.x + Math.cos(angle) * (E.TANK_RADIUS + 4);
    const my = me.y + Math.sin(angle) * (E.TANK_RADIUS + 4);
    const segs = E.traceRay(mx, my, angle, maxDist, maxBounces, maze);
    const selfR2 = (E.TANK_RADIUS + 4.5) * (E.TANK_RADIUS + 4.5);
    const hitR2 = (E.TANK_RADIUS + 2.2) * (E.TANK_RADIUS + 2.2);

    // Reject self-ricochet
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

  function makeActionAssist(maze, mode) {
    const arena = arenaFor(maze);
    const controllers = new Map();
    const escapeTargets = new Map();
    const createDuelPlanner = makeSmartBot({
      dodgeHorizon: 32, rayDist: 430, maxBounces: 2, scanAngles: 32,
      bidirectional: true, keepDist: 78, sprayProb: 0,
    });
    const createCrowdPlanner = makeSmartBot({
      dodgeHorizon: 40, rayDist: 375, maxBounces: 2, scanAngles: 32,
      bidirectional: true, keepDist: 105, sprayProb: 0,
    });
    function plannedAction(me, state, makePlanner) {
      let controller = controllers.get(me.idx);
      if (!controller) {
        controller = makePlanner();
        controller.onRoundStart(maze, me);
        controllers.set(me.idx, controller);
      }
      return controller.act(me, state);
    }
    function coverAction(me, enemies, frame, preferred) {
      if (!enemies.some((tank) => Math.hypot(me.x - tank.x, me.y - tank.y) < 200)) return preferred;
      let target = escapeTargets.get(me.idx);
      if (!target || frame >= target.refresh || Math.hypot(target.x - me.x, target.y - me.y) < 13) {
        const here = cellOf(me);
        let best = -Infinity;
        target = null;
        for (let cell = 0; cell < maze.adj.length; cell++) {
          const steps = arena.distances[here][cell];
          if (steps === 0 || steps > 2) continue;
          const point = center(cell);
          const separation = Math.min(...enemies.map((tank) => Math.hypot(point.x - tank.x, point.y - tank.y)));
          let visible = 0;
          for (const enemy of enemies) {
            const distance = Math.hypot(point.x - enemy.x, point.y - enemy.y);
            if (distance > 235) continue;
            const [ray] = E.traceRay(point.x, point.y, Math.atan2(enemy.y - point.y, enemy.x - point.x), distance, 0, maze);
            if (!ray || ray.len >= distance) visible++;
          }
          const score = Math.min(separation, 210) - 47 * visible - 18 * steps;
          if (score > best) {
            best = score;
            target = { ...point, refresh: frame + 16 };
          }
        }
        if (!target) return preferred;
        escapeTargets.set(me.idx, target);
      }
      const next = waypoint(me, target, maze, arena);
      let turn = E.angleDiff(Math.atan2(next.y - me.y, next.x - me.x), me.angle);
      const move = Math.abs(turn) > Math.PI * 0.58 ? -1 : 1;
      if (move < 0) turn = E.angleDiff(me.angle + turn + Math.PI, me.angle);
      return glide(me, { rot: Math.abs(turn) > 0.035 ? Math.sign(turn) : 0, mov: Math.abs(turn) < 1.15 ? move : 0 }, arena);
    }
    return (me, state, preferred) => {
      if (mode >= 2 && state.tanks.length === 2) {
        const planned = plannedAction(me, state, createDuelPlanner);
        const opponent = state.tanks.find((tank) => tank.alive && tank.idx !== me.idx);
        const close = opponent && Math.hypot(me.x - opponent.x, me.y - opponent.y) < 265;
        const blocked = preferred.mov === 0 || glide(me, preferred, arena).mov === 0;
        if (mode === 3 || planned.shoot || close || blocked) return planned;
      }
      const useCover = mode === 6 && state.tanks.length >= 6;
      if (useCover) {
        const planned = plannedAction(me, state, createCrowdPlanner);
        const enemies = state.tanks.filter((tank) => tank.alive && tank.idx !== me.idx);
        if (enemies.length <= 3) return planned;
        preferred = coverAction(me, enemies, state.roundFrames, preferred);
      } else if (mode >= 4 && state.tanks.length === 9) {
        const planned = plannedAction(me, state, createCrowdPlanner);
        const underPressure = state.tanks.some((tank) =>
          tank.alive && tank.idx !== me.idx && Math.hypot(me.x - tank.x, me.y - tank.y) < 225
        );
        const blocked = preferred.mov === 0 || glide(me, preferred, arena).mov === 0;
        if (mode === 5 || planned.shoot || underPressure || blocked) return planned;
      }
      let desired = preferred;
      const crowdedMode = mode >= 2 && state.tanks.length === 9;
      if (crowdedMode && mode !== 6) {
        const living = state.tanks.filter((tank) => tank.alive);
        if (living.length > 4) {
          let close = 0, awayX = 0, awayY = 0;
          for (const tank of living) {
            if (tank.idx === me.idx) continue;
            const dx = me.x - tank.x, dy = me.y - tank.y;
            const distance = Math.hypot(dx, dy);
            if (distance < 1 || distance >= 190) continue;
            close++;
            const pressure = (190 - distance) / (190 * distance);
            awayX += dx * pressure;
            awayY += dy * pressure;
          }
          if (close >= 2 && Math.hypot(awayX, awayY) > 0.16) {
            let turn = E.angleDiff(Math.atan2(awayY, awayX), me.angle);
            const direction = Math.abs(turn) > Math.PI / 2 ? -1 : 1;
            if (direction < 0) turn = E.angleDiff(me.angle + turn + Math.PI, me.angle);
            const retreat = glide(me, { rot: Math.abs(turn) > 0.035 ? Math.sign(turn) : 0, mov: direction }, arena);
            if (retreat.mov) desired = retreat;
          }
        }
      }
      const horizon = crowdedMode || useCover ? 34 : 25;
      const action = dodge(me, threats(me, state.bullets, arena, horizon), arena, horizon, desired);
      const ownClip = state.bullets.filter((bullet) => bullet.ownerIdx === me.idx).length;
      if (me.cooldown !== 0 || ownClip >= E.MAX_CLIP) return { ...action, shoot: false };
      const angle = me.angle + action.rot * E.ROT_SPEED;
      const speed = action.mov > 0 ? E.TANK_SPEED : action.mov < 0 ? -E.TANK_BACK_SPEED : 0;
      const pose = {
        idx: me.idx,
        x: me.x + Math.cos(angle) * speed,
        y: me.y + Math.sin(angle) * speed,
      };
      E.resolveTankWalls(pose, arena.walls(pose.x, pose.y));
      const shot = evaluateShot(pose, angle, state.tanks, maze, 300, 2);
      return { ...action, shoot: shot.hit && !shot.selfKill };
    };
  }

  function makeSmartBot(cfg) {
    return function createBot() {
      let arena, goalId, nav, nextRoute, lock, nextScan, random;
      return {
        onRoundStart(maze, me) {
          arena = arenaFor(maze);
          let seed = (maze.seed ^ Math.imul((me?.idx || 0) + 1, 2654435761)) >>> 0;
          random = () => { seed = (Math.imul(1664525, seed) + 1013904223) >>> 0; return seed / 4294967296; };
          goalId = -1; nav = null; nextRoute = 0; lock = null; nextScan = 0;
        },
        act(me, state) {
          const { maze, tanks, bullets, roundFrames } = state;
          const here = cellOf(me);
          let target = null, best = Infinity, own = 0;
          for (const b of bullets) if (b.ownerIdx === me.idx) own++;
          for (const e of tanks) {
            if (!e.alive || e.idx === me.idx) continue;
            const score = Math.hypot(e.x - me.x, e.y - me.y) + 40 * arena.distances[here][cellOf(e)]
              - (e.idx === goalId ? 18 : 0);
            if (score < best) { best = score; target = e; }
          }
          let action = { rot: 0, mov: 0 };
          const canFire = me.cooldown === 0 && own < E.MAX_CLIP;
          if (target) {
            if (roundFrames >= nextRoute || target.idx !== goalId || !nav || Math.hypot(nav.x-me.x, nav.y-me.y) < 9) {
              nav = waypoint(me, target, maze, arena);
              nextRoute = roundFrames + 7;
            }
            goalId = target.idx;
            const dist = Math.hypot(target.x-me.x, target.y-me.y);
            const travel = Math.min(19, dist / E.BULLET_SPEED * 0.63);
            const lead = Math.atan2(target.y + target.vy * travel - me.y, target.x + target.vx * travel - me.x);
            const heading = Math.atan2(nav.y-me.y, nav.x-me.x);
            if (roundFrames >= nextScan && own < E.MAX_CLIP) {
              nextScan = roundFrames + (cfg.scanAngles ? 9 : 6);
              lock = null;
              let min = Infinity;
              for (let k = -1; k < cfg.scanAngles; k++) {
                const angle = k < 0 ? lead : me.angle + (k % 2 ? -1 : 1) * Math.ceil(k / 2) * 2 * Math.PI / cfg.scanAngles;
                const shot = evaluateShot(me, angle, tanks, maze, cfg.rayDist, cfg.maxBounces);
                if (!shot.hit) continue;
                const score = shot.dist + 42 * Math.abs(E.angleDiff(angle, me.angle));
                if (score < min) { min = score; lock = angle; }
              }
            }
            const aiming = lock !== null && own < E.MAX_CLIP;
            let diff = E.angleDiff(aiming ? lock : heading, me.angle);
            let mov = 1;
            if (!aiming && cfg.bidirectional && Math.abs(diff) > 2.16) {
              diff = E.angleDiff(heading + Math.PI, me.angle);
              mov = -1;
            }
            if (aiming && dist < cfg.keepDist && Math.abs(E.angleDiff(lead, me.angle)) < 0.9) mov = -1;
            else if (aiming && Math.abs(E.angleDiff(heading, me.angle)) > 1.22) mov = 0;
            else if (!aiming && Math.abs(diff) > 1.32) mov = 0;
            action = glide(me, { rot: Math.abs(diff) > 0.032 ? Math.sign(diff) : 0, mov }, arena);
            // Keep the firing solution while driving tangentially along a wall.
            if (aiming && action.rot !== Math.sign(diff) && Math.abs(diff) > 0.05)
              action = { rot: Math.sign(diff), mov: 0 };
          }
          if (bullets.length && cfg.dodgeHorizon) {
            const paths = threats(me, bullets, arena, cfg.dodgeHorizon);
            action = dodge(me, paths, arena, cfg.dodgeHorizon, action);
          }
          let shoot = false;
          if (target && canFire) {
            const angle = me.angle + action.rot * E.ROT_SPEED;
            const speed = action.mov > 0 ? E.TANK_SPEED : action.mov < 0 ? -E.TANK_BACK_SPEED : 0;
            const pose = { idx: me.idx, x: me.x + Math.cos(angle)*speed, y: me.y + Math.sin(angle)*speed };
            E.resolveTankWalls(pose, arena.walls(pose.x, pose.y));
            const probe = evaluateShot(pose, angle, tanks, maze, cfg.rayDist, cfg.maxBounces);
            shoot = probe.hit || (!probe.selfKill && best < 200 && random() < cfg.sprayProb);
            if (shoot) { lock = null; nextScan = roundFrames + 4; }
          }
          return { ...action, shoot };
        }
      };
    };
  }

  const RIVAL_DEFS = [
    { id: "gpt15", name: "GPT Gen 15",     color: "#5b557a", createBot: makeSmartBot({ dodgeHorizon: 33, rayDist: 450, maxBounces: 2, scanAngles: 36, bidirectional: true, keepDist: 75, sprayProb: 0.0 }) },
    { id: "gpt13", name: "GPT Gen 13",     color: "#9a5a32", createBot: makeSmartBot({ dodgeHorizon: 26, rayDist: 380, maxBounces: 2, scanAngles: 22, bidirectional: true, keepDist: 80, sprayProb: 0.0 }) },
    { id: "cppo2", name: "Counter-PPO v2", color: "#18181b", createBot: makeSmartBot({ dodgeHorizon: 30, rayDist: 415, maxBounces: 2, scanAngles: 30, bidirectional: true, keepDist: 65, sprayProb: 0.01 }) },
    { id: "gpt08", name: "GPT Gen 8",      color: "#b88a44", createBot: makeSmartBot({ dodgeHorizon: 22, rayDist: 320, maxBounces: 1, scanAngles: 12, bidirectional: true, keepDist: 75, sprayProb: 0.0 }) },
    { id: "gpt02", name: "GPT Gen 2",      color: "#7c8594", createBot: makeSmartBot({ dodgeHorizon: 18, rayDist: 275, maxBounces: 1, scanAngles: 8,  bidirectional: false, keepDist: 90, sprayProb: 0.0 }) },
    { id: "ppos",  name: "PPO Smart",      color: "#1d4ed8", createBot: makeSmartBot({ dodgeHorizon: 12, rayDist: 240, maxBounces: 1, scanAngles: 0,  bidirectional: false, keepDist: 70, sprayProb: 0.01 }) },
    { id: "smart", name: "Smart BFS",      color: "#6d28d9", createBot: makeSmartBot({ dodgeHorizon: 10, rayDist: 220, maxBounces: 1, scanAngles: 0,  bidirectional: false, keepDist: 60, sprayProb: 0.0 }) },
    { id: "aggro", name: "Aggressive",     color: "#be185d", createBot: makeSmartBot({ dodgeHorizon: 6,  rayDist: 180, maxBounces: 0, scanAngles: 0,  bidirectional: false, keepDist: 35, sprayProb: 0.08 }) },
  ];

  return { RIVAL_DEFS, makeActionAssist };
}));
